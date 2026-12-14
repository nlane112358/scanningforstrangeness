from __future__ import annotations

import unittest

from tests._helpers import HAS_ME, HAS_TORCH


def _make_sparse_inputs(batch_size: int = 2):
    import MinkowskiEngine as ME
    import torch

    inputs = {}
    for offset, name in enumerate(("u", "v", "w")):
        coords_rows = []
        feats_rows = []
        for b in range(batch_size):
            coords_rows.append([b, (2 * b + offset) % 16, (3 * b + 1) % 16])
            coords_rows.append([b, (2 * b + offset + 2) % 16, (3 * b + 3) % 16])
            feats_rows.append([1.0, 0.5 + 0.1 * b])
            feats_rows.append([1.0, 1.0 + 0.1 * offset])
        coords = torch.tensor(coords_rows, dtype=torch.int32)
        feats = torch.tensor(feats_rows, dtype=torch.float32)
        inputs[name] = ME.SparseTensor(features=feats, coordinates=coords)
    return inputs


@unittest.skipUnless(HAS_TORCH and HAS_ME, "requires torch and MinkowskiEngine")
class TestModel(unittest.TestCase):
    def test_validation_errors(self):
        import torch
        from model import MultiPlaneSparseEvidenceUResNet

        with self.assertRaisesRegex(ValueError, "unknown preset"):
            MultiPlaneSparseEvidenceUResNet(in_ch=2, preset="huge")
        with self.assertRaisesRegex(ValueError, "provide either a preset"):
            MultiPlaneSparseEvidenceUResNet(in_ch=2, preset=None)
        with self.assertRaisesRegex(ValueError, "at least two resolution levels"):
            MultiPlaneSparseEvidenceUResNet(in_ch=2, preset=None, base=8, blocks=(1,))

        model = MultiPlaneSparseEvidenceUResNet(in_ch=2, preset="tiny", embed_dim=16)
        inputs = _make_sparse_inputs(batch_size=2)
        with self.assertRaises(KeyError):
            model({"u": inputs["u"], "v": inputs["v"]})
        with self.assertRaisesRegex(ValueError, "available_mask"):
            model(inputs, available_mask=torch.ones((2, 2)))

        empty_planes = MultiPlaneSparseEvidenceUResNet(in_ch=2, plane_names=(), preset="tiny")
        with self.assertRaisesRegex(ValueError, "plane_names must be non-empty"):
            empty_planes(inputs)

    def test_all_presets_forward_shape(self):
        import torch
        from model import MultiPlaneSparseEvidenceUResNet

        inputs = _make_sparse_inputs(batch_size=2)
        mask = torch.ones((2, 3), dtype=torch.float32)
        for preset in ("tiny", "small", "base", "wide"):
            with self.subTest(preset=preset):
                model = MultiPlaneSparseEvidenceUResNet(in_ch=2, preset=preset, embed_dim=32)
                out = model(inputs, available_mask=mask)
                self.assertEqual(tuple(out.shape), (2, 1))
                self.assertTrue(torch.isfinite(out).all())

    def test_return_parts_maps_masking_and_separate_heads(self):
        import torch
        from model import MultiPlaneSparseEvidenceUResNet

        torch.manual_seed(0)
        model = MultiPlaneSparseEvidenceUResNet(
            in_ch=2,
            preset=None,
            base=8,
            blocks=(1, 1),
            embed_dim=12,
            separate_plane_heads=True,
        )
        self.assertTrue(hasattr(model, "local_heads"))
        self.assertEqual(len(model.local_heads), 3)

        inputs = _make_sparse_inputs(batch_size=2)
        mask = torch.tensor([[1.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float32)
        out = model(inputs, available_mask=mask, return_parts=True, return_maps=True)

        self.assertEqual(tuple(out["event_logit"].shape), (2, 1))
        self.assertEqual(tuple(out["plane_logits"].shape), (2, 3))
        self.assertEqual(tuple(out["embeddings"].shape), (2, 3, 12))
        self.assertEqual(set(out["local_evidence_maps"].keys()), {"u", "v", "w"})
        self.assertTrue(torch.equal(out["available_mask"], mask))
        expected = (out["plane_logits"] * mask).sum(dim=1, keepdim=True)
        torch.testing.assert_close(out["event_logit"], expected)
        self.assertEqual(float(out["event_logit"][1, 0].item()), 0.0)

    def test_zero_init_correction_and_backward_gradients(self):
        import torch
        from model import MultiPlaneSparseEvidenceUResNet

        torch.manual_seed(42)
        base_model = MultiPlaneSparseEvidenceUResNet(
            in_ch=2,
            preset="tiny",
            embed_dim=16,
            use_correction=False,
        )
        torch.manual_seed(42)
        corr_model = MultiPlaneSparseEvidenceUResNet(
            in_ch=2,
            preset="tiny",
            embed_dim=16,
            use_correction=True,
        )
        corr_model.load_state_dict(base_model.state_dict(), strict=False)

        inputs = _make_sparse_inputs(batch_size=2)
        mask = torch.ones((2, 3), dtype=torch.float32)
        y_base = base_model(inputs, available_mask=mask)
        y_corr = corr_model(inputs, available_mask=mask)
        torch.testing.assert_close(y_corr, y_base)

        loss = y_corr.sum()
        loss.backward()
        self.assertIsNotNone(corr_model.plane_scale.grad)
        self.assertIsNotNone(corr_model.plane_bias.grad)
        self.assertIsNotNone(corr_model.correction.net[-1].weight.grad)
        self.assertTrue(torch.isfinite(corr_model.plane_scale.grad).all())
        self.assertTrue(torch.isfinite(corr_model.correction.net[-1].weight.grad).all())
        self.assertGreater(float(corr_model.correction.net[-1].weight.grad.abs().sum().item()), 0.0)

    def test_infer_batch_column_helper(self):
        import torch
        from model import MultiPlaneSparseEvidenceUResNet

        self.assertEqual(MultiPlaneSparseEvidenceUResNet._infer_batch_column(torch.tensor([[0, 1, 2], [1, 1, 2]])), 0)
        self.assertEqual(MultiPlaneSparseEvidenceUResNet._infer_batch_column(torch.tensor([[1, 2, 0], [1, 2, 1]])), 2)
        self.assertEqual(MultiPlaneSparseEvidenceUResNet._infer_batch_column(torch.zeros((0, 3))), 0)


if __name__ == "__main__":
    unittest.main()
