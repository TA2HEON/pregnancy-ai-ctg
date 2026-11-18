import unittest
import torch
from ctg.patchtst import CTGPatchTST, ExportPatchify


class PatchTSTTests(unittest.TestCase):
    def test_export_patch_order(self):
        values = torch.arange(2*7200*4).reshape(2, 7200, 4).float()
        expected = values.unfold(1, 120, 60).transpose(1, 2).contiguous()
        torch.testing.assert_close(ExportPatchify()(values), expected, rtol=0, atol=0)

    def test_missing_signal_and_batch_independence(self):
        torch.set_num_threads(4)
        model = CTGPatchTST().eval()
        x = torch.zeros(2, 4, 7200)
        x[0, :2] = torch.randn(2, 7200) * .1
        x[0, 2:] = 1
        with torch.no_grad():
            result = model(x)
            single = model(x[:1])
        self.assertEqual(tuple(result.shape), (2, 3))
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result[:1], single, atol=1e-5, rtol=1e-4)
        # Confirm an actual trainable model, including patch embeddings.
        model.train()
        torch.nn.functional.cross_entropy(model(x), torch.tensor([0, 2])).backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))


if __name__ == '__main__':
    unittest.main()
