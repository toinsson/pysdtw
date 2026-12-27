import torch
import unittest

# run with:
# python -m unittest tests.tests_padding

class TestPaddedBackward(unittest.TestCase):
    def test_padded_pair_grad_matches_unpadded(self):
        from pysdtw.sdtw_cpu import SoftDTWcpu

        torch.manual_seed(0)
        n, m = 5, 7                                     # real lengths of the pair
        D = torch.rand(1, 10, 12, dtype=torch.float64)  # padded cost matrix; the padded region is random too
        lengths = torch.tensor([[n, m]])

        D_pad = D.clone().requires_grad_(True)
        SoftDTWcpu.apply(D_pad, lengths, 1.0, 0.0).sum().backward()

        D_unpad = D[:, :n, :m].clone().requires_grad_(True)
        SoftDTWcpu.apply(D_unpad, lengths, 1.0, 0.0).sum().backward()

        self.assertTrue(torch.allclose(D_pad.grad[:, :n, :m], D_unpad.grad, atol=1e-10))
        self.assertTrue((D_pad.grad[:, n:, :] == 0).all())
        self.assertTrue((D_pad.grad[:, :, m:] == 0).all())

    def test_repeated_backward_same_grad(self):
        from pysdtw.sdtw_cpu import SoftDTWcpu

        torch.manual_seed(0)
        D = torch.rand(1, 10, 12, dtype=torch.float64, requires_grad=True)
        lengths = torch.tensor([[5, 7]])

        loss = SoftDTWcpu.apply(D, lengths, 1.0, 0.0).sum()
        loss.backward(retain_graph=True)
        first = D.grad.clone()
        D.grad = None
        loss.backward()

        self.assertTrue(torch.allclose(D.grad, first, atol=1e-12))
