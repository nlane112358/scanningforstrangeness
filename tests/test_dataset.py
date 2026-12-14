from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests._helpers import HAS_TORCH


def _write_synthetic_shards(
    out_dir: Path,
    *,
    events_per_shard: int = 2,
    labels=(1, 0, 1, 0, 1),
    weights=(1.0, 1.0, 2.0, 3.0, 0.5),
):
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    n_events = len(labels)
    nnz = np.zeros(n_events, dtype=np.int32)
    for shard_id, start in enumerate(range(0, n_events, events_per_shard)):
        stop = min(start + events_per_shard, n_events)
        coords_list = []
        feats_list = []
        starts = [0]
        for idx in range(start, stop):
            c = torch.tensor([[idx % 3, idx, idx + 1]], dtype=torch.int32)
            f = torch.tensor([[1.0, float(idx + 1)]], dtype=torch.float16)
            coords_list.append(c)
            feats_list.append(f)
            starts.append(starts[-1] + c.shape[0])
            nnz[idx] = c.shape[0]
        torch.save(
            {
                "start_event": int(start),
                "n_events": int(stop - start),
                "coords": torch.cat(coords_list, dim=0),
                "feats": torch.cat(feats_list, dim=0),
                "starts": torch.tensor(starts, dtype=torch.int64),
            },
            out_dir / f"shard_{shard_id:05d}.pt",
        )
    torch.save(
        {
            "H": 8,
            "W": 8,
            "thresh": 0.0,
            "n_events": n_events,
            "shard_events": events_per_shard,
            "labels": np.asarray(labels, dtype=np.uint8),
            "weights": np.asarray(weights, dtype=np.float32),
            "nnz": nnz,
            "bad_events": np.asarray([], dtype=np.int64),
        },
        out_dir / "index.pt",
    )


@unittest.skipUnless(HAS_TORCH, "requires torch")
class TestDataset(unittest.TestCase):
    def test_shard_dataset_indexing_dtypes_and_lru_cache(self):
        import torch
        from dataset import ShardDataset

        with tempfile.TemporaryDirectory() as tmp:
            shards_dir = Path(tmp) / "shards"
            _write_synthetic_shards(shards_dir, events_per_shard=2, labels=(1, 0, 1, 0, 1))
            ds = ShardDataset(str(shards_dir), np.array([4, 0, 2, 1], dtype=np.int64), cache_size=2)
            self.assertEqual(len(ds), 4)

            coords, feats, label = ds[0]  # event 4 -> shard 2
            self.assertEqual(coords.dtype, torch.int32)
            self.assertEqual(feats.dtype, torch.float32)
            self.assertIsInstance(label, float)
            self.assertEqual(label, 1.0)
            self.assertEqual(coords.tolist(), [[1, 4, 5]])
            self.assertEqual(list(ds._cache.keys()), [2])

            _ = ds[1]  # event 0 -> shard 0
            self.assertEqual(list(ds._cache.keys()), [2, 0])

            _ = ds[0]  # touch shard 2 -> moves to MRU
            self.assertEqual(list(ds._cache.keys()), [0, 2])

            _ = ds[2]  # event 2 -> shard 1; evicts LRU shard 0
            self.assertEqual(list(ds._cache.keys()), [2, 1])

            ds_min = ShardDataset(str(shards_dir), np.array([0], dtype=np.int64), cache_size=0)
            self.assertEqual(ds_min.cache_size, 1)

    def test_balanced_batch_sampler_validation(self):
        from dataset import BalancedBatchSampler, ShardDataset

        with tempfile.TemporaryDirectory() as tmp:
            shards_dir = Path(tmp) / "shards"
            _write_synthetic_shards(shards_dir, events_per_shard=2, labels=(1, 0, 1, 0))
            ds = ShardDataset(str(shards_dir), np.arange(4, dtype=np.int64))
            with self.assertRaisesRegex(ValueError, "even"):
                BalancedBatchSampler(ds, batch_size=3)

            only_sig = ShardDataset(str(shards_dir), np.array([0, 2], dtype=np.int64))
            with self.assertRaisesRegex(ValueError, "both signal and background"):
                BalancedBatchSampler(only_sig, batch_size=2)

            zero_dir = Path(tmp) / "zero_weights"
            _write_synthetic_shards(
                zero_dir,
                events_per_shard=2,
                labels=(1, 0, 1, 0),
                weights=(0.0, 1.0, -2.0, 1.0),
            )
            ds_zero = ShardDataset(str(zero_dir), np.arange(4, dtype=np.int64))
            with self.assertRaisesRegex(ValueError, "weights must sum to >0"):
                BalancedBatchSampler(ds_zero, batch_size=2)

    def test_balanced_batch_sampler_balance_weights_order_and_seed(self):
        from dataset import BalancedBatchSampler, ShardDataset

        with tempfile.TemporaryDirectory() as tmp:
            shards_dir = Path(tmp) / "shards"
            # Event 4 (signal) has weight 0.0 and must never be sampled.
            _write_synthetic_shards(
                shards_dir,
                events_per_shard=2,
                labels=(1, 0, 1, 0, 1),
                weights=(2.0, 1.0, 1.0, 1.0, 0.0),
            )
            ds = ShardDataset(str(shards_dir), np.array([4, 3, 2, 1, 0], dtype=np.int64))
            it1 = iter(BalancedBatchSampler(ds, batch_size=4, seed=7))
            it2 = iter(BalancedBatchSampler(ds, batch_size=4, seed=7))

            for _ in range(10):
                b1 = next(it1)
                b2 = next(it2)
                self.assertEqual(b1, b2)
                self.assertEqual(len(b1), 4)
                labels = ds.labels[b1]
                self.assertEqual(int((labels == 1).sum()), 2)
                self.assertEqual(int((labels == 0).sum()), 2)
                self.assertNotIn(0, b1)  # index 0 corresponds to event 4 (weight 0.0)
                keys = list(zip(ds.shard_ids[b1].tolist(), ds.local_ids[b1].tolist()))
                self.assertEqual(keys, sorted(keys))

    def test_collate_sparse_planes_and_alias(self):
        import torch
        from dataset import collate_me_fusion, collate_sparse_planes

        self.assertIs(collate_me_fusion, collate_sparse_planes)

        # Event 0 has active U and W, dummy V (feat[:, 0] == 0).
        c0 = torch.tensor([[0, 1, 2], [1, 0, 0], [2, 3, 4]], dtype=torch.int32)
        f0 = torch.tensor([[1.0, 0.5], [0.0, 0.0], [1.0, 1.2]], dtype=torch.float32)
        # Event 1 has active V only (U and W missing).
        c1 = torch.tensor([[1, 2, 1], [1, 2, 2]], dtype=torch.int32)
        f1 = torch.tensor([[1.0, 0.7], [1.0, 0.9]], dtype=torch.float32)

        coords, feats, labels, avail = collate_sparse_planes([(c0, f0, 1.0), (c1, f1, 0.0)])
        self.assertEqual(labels.dtype, torch.float32)
        self.assertEqual(labels.tolist(), [1.0, 0.0])
        self.assertEqual(avail.dtype, torch.float32)
        self.assertEqual(avail.tolist(), [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

        self.assertEqual(coords["u"].tolist(), [[0, 1, 2], [1, 0, 0]])
        self.assertEqual(feats["u"].tolist(), [[1.0, 0.5], [0.0, 0.0]])
        self.assertEqual(coords["v"].tolist(), [[0, 0, 0], [1, 2, 1], [1, 2, 2]])
        self.assertEqual(feats["v"].tolist(), [[0.0, 0.0], [1.0, 0.7], [1.0, 0.9]])
        self.assertEqual(coords["w"].tolist(), [[0, 3, 4], [1, 0, 0]])
        self.assertEqual(feats["w"].tolist(), [[1.0, 1.2], [0.0, 0.0]])
        for name in ("u", "v", "w"):
            self.assertEqual(coords[name].dtype, torch.int32)
            self.assertEqual(feats[name].dtype, torch.float32)
            self.assertTrue(coords[name].is_contiguous())
            self.assertTrue(feats[name].is_contiguous())


if __name__ == "__main__":
    unittest.main()
