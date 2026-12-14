from __future__ import annotations

import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import config as cfg


def _reload_config(env: dict[str, str]):
    with mock.patch.dict(os.environ, env, clear=True):
        return importlib.reload(cfg)


class TestConfig(unittest.TestCase):
    def tearDown(self):
        importlib.reload(cfg)

    def test_defaults(self):
        loaded = _reload_config({})
        self.assertEqual(loaded.ROOT_FILE, "events.root")
        self.assertEqual(loaded.TREE, "events")
        self.assertEqual(loaded.BR_U, "detector_image_u")
        self.assertEqual(loaded.BR_V, "detector_image_v")
        self.assertEqual(loaded.BR_W, "detector_image_w")
        self.assertEqual(loaded.BR_Y, "is_signal")
        self.assertEqual(loaded.BR_WGT, "w_nominal")
        self.assertIs(loaded.STRICT_SHAPES, False)
        self.assertEqual(loaded.H, 512)
        self.assertEqual(loaded.W, 512)
        self.assertEqual(loaded.THRESH, 0.0)
        self.assertEqual(loaded.BACKBONE, "small")
        self.assertEqual(loaded.EMBED_DIM, 256)
        self.assertEqual(loaded.SHARD_EVENTS, 2048)
        self.assertEqual(loaded.CHUNK_EVENTS, 256)
        self.assertEqual(loaded.MAX_BAD_EVENT_LOG, 25)
        self.assertEqual(loaded.UPROOT_DECOMP_WORKERS, 2)
        self.assertEqual(loaded.FAULTHANDLER_TIMEOUT, 120)
        self.assertEqual(loaded.SHARDS_DIR, "shards")
        self.assertEqual(loaded.PROCESS_OUT_DIR, "shards")
        self.assertEqual(loaded.SEED, 123)
        self.assertEqual(loaded.BATCH_SIZE, 32)
        self.assertEqual(loaded.NUM_WORKERS, 4)
        self.assertEqual(loaded.MAX_STEPS, 10000)
        self.assertEqual(loaded.LR0, 0.01)
        self.assertEqual(loaded.WEIGHT_DECAY, 1e-4)
        self.assertEqual(loaded.MOMENTUM, 0.9)
        self.assertEqual(loaded.POLY_POWER, 0.9)
        self.assertEqual(loaded.VAL_FRACTION, 0.1)
        self.assertEqual(loaded.VAL_EVERY, 2000)
        self.assertEqual(loaded.VAL_BATCHES, 50)
        self.assertEqual(loaded.VAL_CACHE_BATCHES, 0)
        self.assertEqual(loaded.CHECKPOINT_EVERY, 1000)
        self.assertEqual(loaded.CHECKPOINT_PATH, "checkpoints/checkpoint.pt")
        self.assertEqual(loaded.LOSS_LOG_PATH, "loss.tsv")
        self.assertEqual(loaded.LOG_FLUSH_EVERY, 50)
        self.assertEqual(loaded.TRAIN_DIAGNOSTICS_EVERY, 0)

    def test_alias_precedence(self):
        loaded = _reload_config(
            {
                "SHARDS_OUT": "out_3",
                "PROCESS_OUT_DIR": "out_2",
            }
        )
        self.assertEqual(loaded.SHARDS_DIR, "out_2")
        self.assertEqual(loaded.PROCESS_OUT_DIR, "out_2")

        loaded = _reload_config(
            {
                "SHARDS_OUT": "out_3",
                "PROCESS_OUT_DIR": "out_2",
                "SHARDS_DIR": "out_1",
            }
        )
        self.assertEqual(loaded.SHARDS_DIR, "out_1")
        self.assertEqual(loaded.PROCESS_OUT_DIR, "out_1")

        loaded = _reload_config({"SHARDS_OUT": "out_3"})
        self.assertEqual(loaded.SHARDS_DIR, "out_3")

        loaded = _reload_config({"BATCH": "16"})
        self.assertEqual(loaded.BATCH_SIZE, 16)
        loaded = _reload_config({"BATCH": "16", "BATCH_SIZE": "64"})
        self.assertEqual(loaded.BATCH_SIZE, 64)

        loaded = _reload_config({"LR": "0.005"})
        self.assertAlmostEqual(loaded.LR0, 0.005)
        loaded = _reload_config({"LR": "0.005", "LR0": "0.02"})
        self.assertAlmostEqual(loaded.LR0, 0.02)

        loaded = _reload_config({"VAL_FRAC": "0.25"})
        self.assertAlmostEqual(loaded.VAL_FRACTION, 0.25)
        loaded = _reload_config({"VAL_FRAC": "0.25", "VAL_FRACTION": "0.05"})
        self.assertAlmostEqual(loaded.VAL_FRACTION, 0.05)

        loaded = _reload_config({"OUT": "alt/ckpt.pt"})
        self.assertEqual(loaded.CHECKPOINT_PATH, "alt/ckpt.pt")
        loaded = _reload_config({"OUT": "alt/ckpt.pt", "CHECKPOINT_PATH": "main/ckpt.pt"})
        self.assertEqual(loaded.CHECKPOINT_PATH, "main/ckpt.pt")

    def test_type_casting_and_empty_string_semantics(self):
        loaded = _reload_config(
            {
                "STRICT_SHAPES": "1",
                "H": "128",
                "W": "256",
                "THRESH": "1.5",
                "ROOT_FILE": "",
            }
        )
        self.assertIs(loaded.STRICT_SHAPES, True)
        self.assertEqual(loaded.H, 128)
        self.assertEqual(loaded.W, 256)
        self.assertAlmostEqual(loaded.THRESH, 1.5)
        self.assertEqual(loaded.ROOT_FILE, "events.root")

        with self.assertRaises(ValueError):
            _reload_config({"H": ""})


if __name__ == "__main__":
    unittest.main()
