import unittest
import torch

from aslm.v15_ops import CompactProjection
from aslm.v16_ops import encoded, ridge_fit, choose_rank


class V16Tests(unittest.TestCase):
    def test_ridge_recovers_known_compact_map(self):
        torch.manual_seed(3)
        w=torch.randn(5,16)
        basis=torch.eye(8).expand(2,-1,-1).clone()
        proj=CompactProjection(w, None, basis,basis,4)
        x=torch.randn(256,16)
        target=torch.randn(8,5)
        y=encoded(proj,x)@target
        old=(proj(x)-y).square().mean().item()
        ridge_fit(proj,[(x[:128],y[:128]),(x[128:],y[128:])],1e-5)
        new=(proj(x)-y).square().mean().item()
        self.assertLess(new,old*1e-5)

    def test_reject_partial_or_invalid_rank(self):
        data=[dict(rank=4,layers=23,cache_passed=True,ppl_ratio=1.,parameters=4),
              dict(rank=6,layers=24,cache_passed=False,ppl_ratio=1.,parameters=6)]
        self.assertIsNone(choose_rank(data))

    def test_choose_smallest_passing_or_best_quality(self):
        def row(k,ppl):return dict(rank=k,layers=24,cache_passed=True,ppl_ratio=ppl,parameters=k)
        rs=[row(7,1.01),row(6,1.04),row(4,1.2)]
        self.assertEqual(choose_rank(rs)["rank"],6)
        self.assertEqual(choose_rank(rs,1.)["rank"],7)

if __name__=="__main__":
    unittest.main()
