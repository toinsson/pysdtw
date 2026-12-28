import torch
import unittest

# run with:
# python -m unittest tests.tests_padding

def engines():
    from pysdtw.sdtw_cpu import SoftDTWcpu
    from pysdtw.sdtw_cuda import SoftDTWcuda
    out = [("cpu", "cpu", SoftDTWcpu.apply)]
    if torch.cuda.is_available(): out.append(("cuda", "cuda", SoftDTWcuda.apply))
    return out

class TestPaddedBackward(unittest.TestCase):
    def test_padded_pair_grad_matches_unpadded(self):
        torch.manual_seed(0)
        n, m = 5, 7                                     # real lengths of the pair
        D = torch.rand(1, 10, 12, dtype=torch.float64)  # padded cost matrix; the padded region is random too
        for name, dev, sdtw in engines():
            with self.subTest(engine=name):
                lengths = torch.tensor([[n, m]], device=dev)

                D_pad = D.to(dev).clone().requires_grad_(True)
                sdtw(D_pad, lengths, 1.0, 0.0).sum().backward()

                D_unpad = D[:, :n, :m].to(dev).clone().requires_grad_(True)
                sdtw(D_unpad, lengths, 1.0, 0.0).sum().backward()

                g_pad = D_pad.grad.cpu()
                self.assertTrue(torch.allclose(g_pad[:, :n, :m], D_unpad.grad.cpu(), atol=1e-8))
                self.assertTrue((g_pad[:, n:, :] == 0).all())
                self.assertTrue((g_pad[:, :, m:] == 0).all())

    def test_repeated_backward_same_grad(self):
        torch.manual_seed(0)
        D0 = torch.rand(1, 10, 12, dtype=torch.float64)
        for name, dev, sdtw in engines():
            with self.subTest(engine=name):
                D = D0.detach().to(dev).requires_grad_(True)
                lengths = torch.tensor([[5, 7]], device=dev)

                loss = sdtw(D, lengths, 1.0, 0.0).sum()
                loss.backward(retain_graph=True)
                first = D.grad.clone()
                D.grad = None
                loss.backward()

                self.assertTrue(torch.allclose(D.grad, first, atol=1e-12))
