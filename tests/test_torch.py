import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch not installed")
class TensorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_sparse_full_and_packed(self):
        from aslm.spectral import SpectralLinear
        m = SpectralLinear(16, 24, 4, 16)
        x = torch.randn(4, 16)
        expected = m(x).detach()
        m.freeze(backend="coo", quantize=False)
        torch.testing.assert_close(m(x), expected, atol=1e-5, rtol=1e-5)

    def test_adaptive_gradients(self):
        from aslm.spectral import SpectralLinear
        m = SpectralLinear(16, 16, 4, 4, adaptive=True)
        m(torch.randn(3, 16)).square().mean().backward()
        self.assertGreater(m.coeff.grad.abs().sum().item(), 0)
        self.assertGreater(m.scores.grad.abs().sum().item(), 0)
        self.assertEqual((m.active_spectrum(4).detach()!=0).sum(-1).unique().tolist(), [4])

    def test_local_bound(self):
        from aslm.spectral import SpectralLinear
        m = SpectralLinear(16, 16, 4, 4, 16, adaptive=True, native=True)
        m.freeze(backend="coo", epsilon=.1)
        x = torch.randn(20, 16)
        full = m._compute(x,16)
        for k in (4,8,16):
            actual = (m._compute(x,k)-full).norm(dim=-1)
            self.assertTrue(bool((actual <= m.bounds(x,k)+1e-5).all()))
        self.assertTrue(bool(((m(x)-full).norm(dim=-1) <= .10001).all()))

    def test_cache_and_speculation(self):
        from aslm.model import ASLM, crop_cache
        from aslm.config import Config, VARIANTS
        from aslm.decode import generate
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                cfg = Config(vocab_size=32, d_model=16, heads=2, layers=1, context=24,
                             tile=4, k=4, max_k=8, variant=variant)
                model = ASLM(cfg).eval()
                ids = torch.randint(0, 32, (1, 8))
                whole, _, _ = model(ids)
                _, _, kv = model(ids[:,:4])
                part, _, new = model(ids[:,4:], kv)
                torch.testing.assert_close(whole[:,4:], part, atol=2e-5, rtol=2e-5)
                self.assertEqual(kv[0][0].shape[-2],4)
                self.assertEqual(crop_cache(new,5)[0][0].shape[-2],5)
                model.freeze(backend="coo", epsilon=.05)
                self.assertEqual(generate(model, ids, 12, 1).tokens,
                                 generate(model, ids, 12, 4).tokens)

    def test_gpu_kernel(self):
        from aslm import gpu
        from aslm.spectral import SpectralLinear
        if not torch.cuda.is_available() or not gpu.available():
            self.skipTest("Triton/CUDA not available")
        m = SpectralLinear(32,32,8,16,32,adaptive=True,native=True).cuda()
        m.freeze("triton")
        x = torch.randn(5,32,device="cuda")
        expected = m._compute(x,16)
        m.backend = "coo"
        torch.testing.assert_close(expected, m._compute(x,16), atol=1e-4, rtol=1e-4)
