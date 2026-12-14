from __future__ import annotations

import tempfile
import types
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from tests._helpers import HAS_TORCH, HAS_UPROOT, load_module_with_stubs, make_torch_stub


def _load_process_module():
    if HAS_TORCH and HAS_UPROOT:
        import process as real_process

        return real_process
    stubs = {}
    if not HAS_TORCH:
        stubs["torch"] = make_torch_stub()
    if not HAS_UPROOT:
        stubs["uproot"] = types.ModuleType("uproot")
    return load_module_with_stubs("_process_unit_test", "process.py", stubs)


proc = _load_process_module()


class TestProcessUnits(unittest.TestCase):
    def test_event_to_sparse_empty_returns_dummy(self):
        zeros = np.zeros(16, dtype=np.float32)
        coords, feats, nnz = proc.event_to_sparse(zeros, zeros, zeros, width=4, thresh=0.0)
        self.assertEqual(nnz, 0)
        self.assertEqual(coords.dtype, np.int32)
        self.assertEqual(feats.dtype, np.float16)
        np.testing.assert_array_equal(coords, np.array([[0, 0, 0]], dtype=np.int32))
        np.testing.assert_array_equal(feats, np.array([[0.0, 0.0]], dtype=np.float16))

    def test_event_to_sparse_strict_threshold_coords_and_features(self):
        u = np.zeros((3, 4), dtype=np.float32)
        v = np.zeros((3, 4), dtype=np.float32)
        w = np.zeros((3, 4), dtype=np.float32)
        u[0, 0] = 0.0  # excluded by strict '>'
        u[1, 2] = 3.0
        w[2, 3] = 7.5
        coords, feats, nnz = proc.event_to_sparse(
            u.reshape(-1),
            v.reshape(-1),
            w.reshape(-1),
            width=4,
            thresh=0.0,
        )
        self.assertEqual(nnz, 2)
        self.assertEqual(coords.dtype, np.int32)
        self.assertEqual(feats.dtype, np.float16)
        np.testing.assert_array_equal(coords, np.array([[0, 1, 2], [2, 2, 3]], dtype=np.int32))
        expected_feats = np.array(
            [
                [1.0, np.log1p(np.float16(3.0))],
                [1.0, np.log1p(np.float16(7.5))],
            ],
            dtype=np.float16,
        )
        np.testing.assert_allclose(feats, expected_feats, rtol=1e-3, atol=1e-3)

    def test_event_to_sparse_negative_values_clamped_before_log1p(self):
        u = np.array([-2.0, -0.5, 1.0, 0.0], dtype=np.float32)
        inactive = np.full_like(u, -2.0)
        coords, feats, nnz = proc.event_to_sparse(u, inactive, inactive, width=2, thresh=-1.0)
        self.assertEqual(nnz, 3)
        np.testing.assert_array_equal(coords, np.array([[0, 0, 1], [0, 1, 0], [0, 1, 1]], dtype=np.int32))
        np.testing.assert_array_equal(feats[:, 0], np.ones(3, dtype=np.float16))
        self.assertEqual(float(feats[0, 1]), 0.0)
        self.assertAlmostEqual(float(feats[1, 1]), float(np.log1p(np.float16(1.0))), places=3)
        self.assertEqual(float(feats[2, 1]), 0.0)

    def test_pack_events_offsets_and_concatenation(self):
        c1 = np.array([[0, 1, 2], [2, 0, 1]], dtype=np.int32)
        f1 = np.array([[1.0, 0.5], [1.0, 1.5]], dtype=np.float16)
        c2 = np.array([[0, 0, 0]], dtype=np.int32)
        f2 = np.array([[0.0, 0.0]], dtype=np.float16)
        coords, feats, starts = proc.pack_events([c1, c2], [f1, f2])
        if HAS_TORCH and HAS_UPROOT:
            coords = coords.numpy()
            feats = feats.numpy()
            starts = starts.numpy()
        np.testing.assert_array_equal(starts, np.array([0, 2, 3], dtype=np.int64))
        np.testing.assert_array_equal(coords, np.concatenate([c1, c2], axis=0))
        np.testing.assert_array_equal(feats, np.concatenate([f1, f2], axis=0))
        self.assertEqual(coords.dtype, np.int32)
        self.assertEqual(feats.dtype, np.float16)
        self.assertEqual(starts.dtype, np.int64)

    def test_infer_hw_from_any_variants(self):
        self.assertEqual(proc._infer_hw_from_any(np.zeros((2, 6, 8)), fallback_h=512, fallback_w=512), (6, 8))
        self.assertEqual(proc._infer_hw_from_any(np.zeros((4, 5)), fallback_h=4, fallback_w=5), (4, 5))
        self.assertEqual(proc._infer_hw_from_any(np.zeros((3, 16)), fallback_h=512, fallback_w=512), (4, 4))
        self.assertEqual(proc._infer_hw_from_any(np.zeros((3, 15)), fallback_h=7, fallback_w=9), (7, 9))
        self.assertEqual(proc._infer_hw_from_any(np.zeros(20), fallback_h=4, fallback_w=5), (4, 5))
        self.assertEqual(proc._infer_hw_from_any(np.zeros(25), fallback_h=512, fallback_w=512), (5, 5))
        self.assertEqual(proc._infer_hw_from_any(np.zeros(17), fallback_h=3, fallback_w=4), (3, 4))

        obj = np.empty(3, dtype=object)
        obj[0] = None
        obj[1] = np.zeros((5, 7), dtype=np.float32)
        obj[2] = np.zeros((5, 7), dtype=np.float32)
        self.assertEqual(proc._infer_hw_from_any(obj, fallback_h=512, fallback_w=512), (5, 7))

        obj_flat = np.empty(1, dtype=object)
        obj_flat[0] = np.zeros(9, dtype=np.float32)
        self.assertEqual(proc._infer_hw_from_any(obj_flat, fallback_h=512, fallback_w=512), (3, 3))

        obj_fallback = np.empty(1, dtype=object)
        obj_fallback[0] = np.zeros(10, dtype=np.float32)
        self.assertEqual(proc._infer_hw_from_any(obj_fallback, fallback_h=2, fallback_w=3), (2, 3))

    def test_flatten_one_valid_and_mismatch(self):
        arr = proc._flatten_one(np.arange(12).reshape(3, 4), 12, "detector_image_u", 7)
        self.assertEqual(arr.shape, (12,))
        with self.assertRaisesRegex(ValueError, r"detector_image_u\[7\] size 12 != 16"):
            proc._flatten_one(np.arange(12), 16, "detector_image_u", 7)


@unittest.skipUnless(HAS_TORCH and HAS_UPROOT, "requires torch and uproot")
class TestProcessIntegration(unittest.TestCase):
    def _write_root(self, path: Path, u, v, w, y, wgt, tree_name: str = "events"):
        import uproot

        with uproot.recreate(path) as f:
            f[tree_name] = {
                "detector_image_u": u,
                "detector_image_v": v,
                "detector_image_w": w,
                "is_signal": y,
                "w_nominal": wgt,
            }

    def test_write_shards_end_to_end_and_cleanup(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "events.root"
            out_dir = Path(tmp) / "shards"
            out_dir.mkdir()
            stale_shard = out_dir / "shard_00099.pt"
            stale_tmp = out_dir / ".shard_00001.pt.tmp.abc"
            stale_index = out_dir / "index.pt"
            for p in (stale_shard, stale_tmp, stale_index):
                p.write_bytes(b"stale")

            # 5 events of 4x4 images; event 2 is completely empty.
            u = np.zeros((5, 4, 4), dtype=np.float32)
            v = np.zeros((5, 4, 4), dtype=np.float32)
            w = np.zeros((5, 4, 4), dtype=np.float32)
            u[0, 1, 1] = 2.0
            v[1, 0, 3] = 4.0
            w[3, 2, 1] = 1.0
            u[4, 3, 2] = 5.0
            y = np.array([1, 0, 0, 1, 0], dtype=np.uint8)
            wgt = np.array([1.0, 2.0, 0.5, 1.5, 3.0], dtype=np.float32)
            self._write_root(root, u, v, w, y, wgt)

            with mock.patch.multiple(
                proc.cfg,
                ROOT_FILE=str(root),
                TREE="events",
                SHARDS_DIR=str(out_dir),
                H=512,
                W=512,
                THRESH=0.0,
                SHARD_EVENTS=2,
                CHUNK_EVENTS=2,
                STRICT_SHAPES=False,
                UPROOT_DECOMP_WORKERS=0,
            ), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                proc.write_shards_from_root()

            self.assertFalse(stale_shard.exists())
            self.assertFalse(stale_tmp.exists())
            self.assertTrue(any("inferred H/W" in str(item.message) for item in caught))
            self.assertEqual(sorted(p.name for p in out_dir.glob("shard_*.pt")), ["shard_00000.pt", "shard_00001.pt", "shard_00002.pt"])

            meta = torch.load(out_dir / "index.pt", map_location="cpu", weights_only=False)
            self.assertEqual((meta["H"], meta["W"]), (4, 4))
            self.assertEqual(meta["n_events"], 5)
            self.assertEqual(meta["shard_events"], 2)
            self.assertEqual(meta["bad_events"].tolist(), [])
            np.testing.assert_array_equal(meta["labels"], y)
            np.testing.assert_allclose(meta["weights"], wgt)
            np.testing.assert_array_equal(meta["nnz"], np.array([1, 1, 0, 1, 1], dtype=np.int32))
            self.assertEqual(
                meta["branches"],
                {
                    "u": "detector_image_u",
                    "v": "detector_image_v",
                    "w": "detector_image_w",
                    "y": "is_signal",
                    "wgt": "w_nominal",
                },
            )

            s2 = torch.load(out_dir / "shard_00002.pt", map_location="cpu", weights_only=False)
            self.assertEqual(s2["start_event"], 4)
            self.assertEqual(s2["n_events"], 1)
            self.assertEqual(s2["starts"].tolist(), [0, 1])

    def test_malformed_events_zero_fill_or_raise(self):
        import awkward as ak
        import torch
        import uproot

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "malformed.root"
            out_dir = Path(tmp) / "shards"
            good = np.ones(4, dtype=np.float32)
            bad = np.ones(1, dtype=np.float32)
            with uproot.recreate(root) as f:
                f["events"] = {
                    "detector_image_u": ak.Array([good, bad]),
                    "detector_image_v": ak.Array([good, good]),
                    "detector_image_w": ak.Array([good, good]),
                    "is_signal": np.array([1, 0], dtype=np.uint8),
                    "w_nominal": np.array([1.0, 1.0], dtype=np.float32),
                }

            with mock.patch.multiple(
                proc.cfg,
                ROOT_FILE=str(root),
                TREE="events",
                SHARDS_DIR=str(out_dir),
                H=2,
                W=2,
                THRESH=0.0,
                SHARD_EVENTS=10,
                CHUNK_EVENTS=10,
                STRICT_SHAPES=False,
                MAX_BAD_EVENT_LOG=1,
                UPROOT_DECOMP_WORKERS=0,
            ), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                proc.write_shards_from_root()

            meta = torch.load(out_dir / "index.pt", map_location="cpu", weights_only=False)
            self.assertEqual(meta["bad_events"].tolist(), [1])
            self.assertEqual(meta["nnz"].tolist(), [12, 0])
            self.assertTrue(any("malformed" in str(item.message) for item in caught))

            with mock.patch.multiple(
                proc.cfg,
                ROOT_FILE=str(root),
                TREE="events",
                SHARDS_DIR=str(out_dir),
                H=2,
                W=2,
                THRESH=0.0,
                SHARD_EVENTS=10,
                CHUNK_EVENTS=10,
                STRICT_SHAPES=True,
                UPROOT_DECOMP_WORKERS=0,
            ):
                with self.assertRaises(ValueError):
                    proc.write_shards_from_root()

    def test_invalid_shard_or_chunk_events(self):
        with mock.patch.multiple(proc.cfg, SHARD_EVENTS=0, CHUNK_EVENTS=1):
            with self.assertRaisesRegex(ValueError, "SHARD_EVENTS"):
                proc.write_shards_from_root()
        with mock.patch.multiple(proc.cfg, SHARD_EVENTS=1, CHUNK_EVENTS=0):
            with self.assertRaisesRegex(ValueError, "CHUNK_EVENTS"):
                proc.write_shards_from_root()


if __name__ == "__main__":
    unittest.main()
