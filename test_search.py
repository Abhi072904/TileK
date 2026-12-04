"""Run python -m unittest discover -v; CUDA is optional."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fvecs import load_fvecs
from oracle import exact_numpy

try:
    import torch
except ModuleNotFoundError:
    torch = None


class IndependentTests(unittest.TestCase):
    def test_known_scores_and_ties(self):
        scores, ids = exact_numpy([[1, 0], [0, 1]], [[1, 0], [1, 0], [0, 1], [-1, 0]], 3, tile=2)
        np.testing.assert_array_equal(ids, [[0, 1, 2], [2, 0, 1]])
        np.testing.assert_array_equal(scores, [[1, 1, 0], [1, 0, 0]])

    def test_tiled_matches_single_tile(self):
        rng = np.random.default_rng(61)
        q = rng.normal(size=(7, 37))
        x = rng.normal(size=(211, 37))
        s1, i1 = exact_numpy(q, x, 9, tile=211)
        s2, i2 = exact_numpy(q, x, 9, tile=16)
        np.testing.assert_array_equal(i1, i2)
        np.testing.assert_allclose(s1, s2, rtol=1e-13, atol=1e-13)

    def test_zero_nonfinite_and_bad_shape(self):
        for q in ([[0, 0]], [[np.nan, 1]], [[0, 1, 2]]):
            with self.subTest(q=q), self.assertRaises(ValueError):
                exact_numpy(q, [[1, 0]], 1)

    def test_fvecs_roundtrip_and_malformed_row(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.fvecs"
            vectors = np.array([[1, -2, 0.5], [3, 4.1, 2.2]], dtype="<f4")
            packed = np.empty((2, 4), dtype="<i4")
            packed[:, 0] = 3
            packed[:, 1:] = vectors.view("<i4")
            packed.tofile(path)
            np.testing.assert_array_equal(load_fvecs(path), vectors)
            packed[1, 0] = 2
            packed.tofile(path)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                load_fvecs(path)


@unittest.skipIf(torch is None, "PyTorch not installed")
class TorchTests(unittest.TestCase):
    def test_blocked_matches_dense_and_numpy_for_non_ties(self):
        from search import agreement, blocked, dense, normalize
        rng = np.random.default_rng(432)
        raw_q = rng.normal(size=(5, 19))
        raw_x = rng.normal(size=(63, 19))
        q, x = [normalize(torch.from_numpy(z)) for z in (raw_q, raw_x)]
        ref = dense(q, x, 8)
        out = blocked(q, x, 8, chunk=3)
        self.assertEqual(agreement(q, x, ref, out)["ref_id_recall_at_k"], 1.0)
        scores, ids = exact_numpy(raw_q, raw_x, 8)
        np.testing.assert_array_equal(ref.indices.numpy(), ids)
        np.testing.assert_allclose(ref.scores.numpy(), scores, atol=1e-6)

    def test_duplicate_vectors_do_not_require_stable_tie_order(self):
        from search import agreement, blocked, dense, normalize
        q = normalize(torch.tensor([[1., 0.]]))
        x = normalize(torch.tensor([[1., 0.], [-1., 0.], [1., 0.], [0., 1.]]))
        ref, out = dense(q, x, 1), blocked(q, x, 1, chunk=1)
        agreement(q, x, ref, out)
        self.assertIn(out.indices.item(), (0, 2))

    def test_k_equal_to_n_and_invalid_input(self):
        from search import agreement, blocked, dense, normalize
        q = normalize(torch.tensor([[1., 0.]]))
        x = normalize(torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]))
        self.assertEqual(agreement(q, x, dense(q, x, 3), blocked(q, x, 3, chunk=2))["ref_id_recall_at_k"], 1.0)
        for bad_k in (0, 4):
            with self.subTest(bad_k=bad_k), self.assertRaises(ValueError):
                blocked(q, x, bad_k)
        with self.assertRaises(ValueError):
            normalize(torch.zeros((2, 5)))

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA not available")
    def test_triton_matches_dense_with_partial_tiles(self):
        try:
            from triton_search import fused
        except ImportError:
            self.skipTest("Triton not installed")
        from search import agreement, dense, normalize
        generator = torch.Generator(device="cuda").manual_seed(16)
        for n, d, k, rows in [(11, 19, 11, 32), (129, 37, 8, 64), (255, 128, 16, 128)]:
            with self.subTest(n=n, d=d, k=k, rows=rows):
                q = normalize(torch.randn((5, d), device="cuda", generator=generator))
                x = normalize(torch.randn((n, d), device="cuda", generator=generator))
                ref = dense(q, x, k)
                out = fused(q, x, k, rows=rows)
                self.assertEqual(agreement(q, x, ref, out)["ref_id_recall_at_k"], 1.0)


if __name__ == "__main__":
    unittest.main()

