from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests._helpers import HAS_ME, HAS_TORCH, load_module_with_stubs, make_torch_stub


def _load_train_module():
    if HAS_TORCH and HAS_ME:
        import train as real_train

        return real_train
    stubs = {}
    if not HAS_TORCH:
        torch_mod = make_torch_stub()
        stubs["torch"] = torch_mod
        stubs["torch.nn"] = torch_mod.nn
    if not HAS_ME:
        me_mod = types.ModuleType("MinkowskiEngine")
        me_mod.SparseTensor = object
        stubs["MinkowskiEngine"] = me_mod
    if not (HAS_TORCH and HAS_ME):
        ds_mod = types.ModuleType("dataset")
        ds_mod.BalancedBatchSampler = object
        ds_mod.ShardDataset = object
        ds_mod.collate_sparse_planes = lambda batch: batch
        stubs["dataset"] = ds_mod

        model_mod = types.ModuleType("model")
        model_mod.MultiPlaneSparseEvidenceUResNet = object
        stubs["model"] = model_mod
    return load_module_with_stubs("_train_unit_test", "train.py", stubs)


train_mod = _load_train_module()


class TestTrainUnits(unittest.TestCase):
    def test_poly_lr(self):
        self.assertAlmostEqual(train_mod.poly_lr(0, 100, 0.02, 0.9), 0.02)
        self.assertAlmostEqual(train_mod.poly_lr(100, 100, 0.02, 0.9), 0.0)
        self.assertAlmostEqual(train_mod.poly_lr(150, 100, 0.02, 0.9), 0.0)
        self.assertAlmostEqual(train_mod.poly_lr(10, 0, 0.02, 0.9), 0.02)
        self.assertAlmostEqual(train_mod.poly_lr(50, 100, 0.02, 1.0), 0.01)
        self.assertAlmostEqual(train_mod.poly_lr(25, 100, 0.04, 0.9), 0.04 * (0.75**0.9))

    def test_checkpoint_path_for_step(self):
        self.assertEqual(
            train_mod._checkpoint_path_for_step(Path("checkpoints/checkpoint.pt"), 0),
            Path("checkpoints/checkpoint_step0000000.pt"),
        )
        self.assertEqual(
            train_mod._checkpoint_path_for_step(Path("out/run.pth"), 1234),
            Path("out/run_step0001234.pth"),
        )

    def test_split_indices_determinism_filtering_and_class_guard(self):
        labels = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.uint8)
        keep = np.array([True, True, False, True, True, True, True, True], dtype=bool)
        tr1, va1 = train_mod._split_indices(labels, keep, val_fraction=0.3, seed=42)
        tr2, va2 = train_mod._split_indices(labels, keep, val_fraction=0.3, seed=42)
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)
        self.assertEqual(set(tr1.tolist()) & set(va1.tolist()), set())
        self.assertEqual(set(tr1.tolist()) | set(va1.tolist()), {0, 1, 3, 4, 5, 6, 7})
        self.assertIn(0, labels[tr1].tolist())
        self.assertIn(1, labels[tr1].tolist())

        tr_all, va_none = train_mod._split_indices(labels, keep, val_fraction=0.0, seed=42)
        self.assertEqual(tr_all.size, 7)
        self.assertEqual(va_none.size, 0)

        # Single signal event must always be retained in train_idx even if initially placed in val_idx.
        rare_labels = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        rare_keep = np.ones(6, dtype=bool)
        for seed in range(20):
            tr, va = train_mod._split_indices(rare_labels, rare_keep, val_fraction=0.5, seed=seed)
            self.assertIn(0, tr.tolist())
            self.assertNotIn(0, va.tolist())

        with self.assertRaisesRegex(ValueError, "at least two valid events"):
            train_mod._split_indices(labels[:2], np.array([True, False]), val_fraction=0.5, seed=0)
        with self.assertRaisesRegex(ValueError, "at least one event from each class"):
            train_mod._split_indices(np.zeros(5, dtype=np.uint8), np.ones(5, dtype=bool), val_fraction=0.2, seed=0)


def _write_train_shards(out_dir: Path, *, include_empty: bool = True, include_nnz: bool = True):
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    events = [
        (1, 1.0, [[0, 1, 1], [1, 2, 2], [2, 3, 3]]),
        (0, 1.0, [[0, 0, 1], [1, 1, 2], [2, 2, 3]]),
        (1, 2.0, [[0, 2, 0], [1, 0, 2], [2, 1, 1]]),
        (0, 1.5, [[0, 3, 2], [1, 3, 1], [2, 0, 3]]),
        (1, 1.0, [[0, 1, 3], [1, 2, 0], [2, 2, 2]]),
        (0, 1.0, [[0, 2, 2], [1, 1, 0], [2, 3, 0]]),
    ]
    if include_empty:
        events.append((0, 5.0, []))

    coords_list = []
    feats_list = []
    starts = [0]
    labels = []
    weights = []
    nnz = []
    for y, wgt, pts in events:
        if pts:
            c = torch.tensor(pts, dtype=torch.int32)
            f = torch.tensor([[1.0, 0.8]] * len(pts), dtype=torch.float16)
            nnz.append(len(pts))
        else:
            c = torch.tensor([[0, 0, 0]], dtype=torch.int32)
            f = torch.tensor([[0.0, 0.0]], dtype=torch.float16)
            nnz.append(0)
        coords_list.append(c)
        feats_list.append(f)
        starts.append(starts[-1] + c.shape[0])
        labels.append(y)
        weights.append(wgt)

    torch.save(
        {
            "start_event": 0,
            "n_events": len(events),
            "coords": torch.cat(coords_list, dim=0),
            "feats": torch.cat(feats_list, dim=0),
            "starts": torch.tensor(starts, dtype=torch.int64),
        },
        out_dir / "shard_00000.pt",
    )
    meta = {
        "H": 8,
        "W": 8,
        "thresh": 0.0,
        "n_events": len(events),
        "shard_events": len(events),
        "labels": np.asarray(labels, dtype=np.uint8),
        "weights": np.asarray(weights, dtype=np.float32),
        "bad_events": np.asarray([], dtype=np.int64),
    }
    if include_nnz:
        meta["nnz"] = np.asarray(nnz, dtype=np.int32)
    torch.save(meta, out_dir / "index.pt")


@unittest.skipUnless(HAS_TORCH and HAS_ME, "requires torch and MinkowskiEngine")
class TestTrainIntegration(unittest.TestCase):
    def test_train_llr_end_to_end_outputs_and_cached_val(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            shards_dir = Path(tmp) / "shards"
            ckpt_path = Path(tmp) / "ckpts" / "checkpoint.pt"
            loss_path = Path(tmp) / "logs" / "loss.tsv"
            _write_train_shards(shards_dir, include_empty=True, include_nnz=True)

            with mock.patch.multiple(
                train_mod.cfg,
                SHARDS_DIR=str(shards_dir),
                BACKBONE="tiny",
                EMBED_DIM=8,
                SEED=7,
                BATCH_SIZE=2,
                NUM_WORKERS=0,
                MAX_STEPS=4,
                LR0=0.01,
                WEIGHT_DECAY=0.0,
                MOMENTUM=0.0,
                POLY_POWER=0.9,
                VAL_FRACTION=0.34,
                VAL_EVERY=2,
                VAL_BATCHES=1,
                VAL_CACHE_BATCHES=1,
                CHECKPOINT_EVERY=2,
                CHECKPOINT_PATH=str(ckpt_path),
                LOSS_LOG_PATH=str(loss_path),
                LOG_FLUSH_EVERY=1,
                TRAIN_DIAGNOSTICS_EVERY=2,
            ):
                train_mod.train_llr()

            lines = loss_path.read_text().strip().splitlines()
            self.assertEqual(lines[0], "#step\tis_val\tloss")
            rows = [line.split("\t") for line in lines[1:]]
            train_rows = [r for r in rows if r[1] == "0"]
            val_rows = [r for r in rows if r[1] == "1"]
            self.assertEqual([int(r[0]) for r in train_rows], [1, 2, 3, 4])
            self.assertEqual([int(r[0]) for r in val_rows], [2, 4])
            for _, _, val in rows:
                self.assertTrue(np.isfinite(float(val)))

            for step in (0, 2, 4):
                p = ckpt_path.with_name(f"checkpoint_step{step:07d}.pt")
                self.assertTrue(p.exists(), f"missing checkpoint {p}")
                ckpt = torch.load(p, map_location="cpu", weights_only=False)
                self.assertEqual(ckpt["step"], step)
                self.assertEqual(
                    set(ckpt.keys()),
                    {"step", "model", "optimizer", "initial_random_state", "random_state"},
                )

    def test_train_llr_without_nnz_and_config_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            shards_dir = Path(tmp) / "shards"
            _write_train_shards(shards_dir, include_empty=False, include_nnz=False)

            with mock.patch.multiple(
                train_mod.cfg,
                SHARDS_DIR=str(shards_dir),
                BACKBONE="tiny",
                EMBED_DIM=8,
                SEED=1,
                BATCH_SIZE=2,
                NUM_WORKERS=0,
                MAX_STEPS=1,
                VAL_FRACTION=0.34,
                VAL_EVERY=0,
                VAL_BATCHES=1,
                VAL_CACHE_BATCHES=0,
                CHECKPOINT_EVERY=0,
                CHECKPOINT_PATH=str(Path(tmp) / "ckpt.pt"),
                LOSS_LOG_PATH=str(Path(tmp) / "loss.tsv"),
                LOG_FLUSH_EVERY=0,
                TRAIN_DIAGNOSTICS_EVERY=0,
            ):
                train_mod.train_llr()

            self.assertTrue((Path(tmp) / "loss.tsv").exists())

            with mock.patch.multiple(train_mod.cfg, MAX_STEPS=0):
                with self.assertRaisesRegex(ValueError, "MAX_STEPS"):
                    train_mod.train_llr()
            with mock.patch.multiple(train_mod.cfg, MAX_STEPS=1, VAL_FRACTION=1.0):
                with self.assertRaisesRegex(ValueError, "VAL_FRACTION"):
                    train_mod.train_llr()
            with mock.patch.multiple(
                train_mod.cfg,
                SHARDS_DIR=str(shards_dir),
                MAX_STEPS=1,
                VAL_FRACTION=0.34,
                VAL_EVERY=-1,
            ):
                with self.assertRaisesRegex(ValueError, "VAL_EVERY"):
                    train_mod.train_llr()
            with mock.patch.multiple(
                train_mod.cfg,
                SHARDS_DIR=str(shards_dir),
                MAX_STEPS=1,
                VAL_FRACTION=0.34,
                VAL_EVERY=1,
                VAL_BATCHES=0,
            ):
                with self.assertRaisesRegex(ValueError, "VAL_BATCHES"):
                    train_mod.train_llr()


if __name__ == "__main__":
    unittest.main()
