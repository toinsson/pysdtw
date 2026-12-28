import torch
import unittest

# run with:
# python -m unittest tests.tests_numerics

def engines():
    from pysdtw.sdtw_cpu import SoftDTWcpu
    from pysdtw.sdtw_cuda import SoftDTWcuda
    out = [("cpu", "cpu", SoftDTWcpu.apply)]
    if torch.cuda.is_available(): out.append(("cuda", "cuda", SoftDTWcuda.apply))
    return out

class TestUnreachable(unittest.TestCase):
    def test_unreachable_endpoint_is_inf(self):
        # M=7, N=3, bandwidth=1: (M, N) is outside the band
        for name, dev, sdtw in engines():
            with self.subTest(engine=name):
                D = torch.rand(1, 7, 3, dtype=torch.float64, device=dev, requires_grad=True)
                lengths = torch.tensor([[7, 3]], device=dev)
                loss = sdtw(D, lengths, 1.0, 1.0)
                self.assertTrue(torch.isposinf(loss).all())
                loss.sum().backward()
                self.assertTrue(torch.isfinite(D.grad).all())

    def test_banded_unequal_lengths_finite(self):
        # Unequal lengths under a band: (M, N) is reachable, loss and gradient stay finite
        torch.manual_seed(0)
        for name, dev, sdtw in engines():
            with self.subTest(engine=name):
                D = torch.rand(1, 6, 3, dtype=torch.float64, device=dev, requires_grad=True)
                lengths = torch.tensor([[6, 3]], device=dev)
                loss = sdtw(D, lengths, 1.0, 1.0)
                self.assertTrue(torch.isfinite(loss).all())
                loss.sum().backward()
                self.assertTrue(torch.isfinite(D.grad).all())

class TestPrecision(unittest.TestCase):
    def test_float64_output_and_gamma(self):
        torch.manual_seed(0)
        X = torch.randn(2, 20, 3, dtype=torch.float64); Y = torch.randn(2, 15, 3, dtype=torch.float64)
        from pysdtw import SoftDTW
        out = SoftDTW(gamma=0.1, use_cuda=False)(X, Y)
        self.assertEqual(out.dtype, torch.float64)

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_cpu_cuda_agree_float64(self):
        torch.manual_seed(0)
        X = torch.randn(4, 30, 3, dtype=torch.float64); Y = torch.randn(4, 25, 3, dtype=torch.float64)
        from pysdtw import SoftDTW
        cpu = SoftDTW(gamma=0.5, use_cuda=False)(X, Y)
        gpu = SoftDTW(gamma=0.5, use_cuda=True)(X.cuda(), Y.cuda()).cpu()
        self.assertTrue(torch.allclose(cpu, gpu, rtol=0, atol=1e-10))

class TestLargeCuda(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_large_square_forward_backward(self):
        from pysdtw import SoftDTW
        X = torch.randn(1, 1000, 2, device="cuda", requires_grad=True)
        Y = torch.randn(1, 1000, 2, device="cuda")
        SoftDTW(gamma=1.0, use_cuda=True)(X, Y).sum().backward()
        self.assertTrue(torch.isfinite(X.grad).all())

if __name__ == "__main__":
    unittest.main()
