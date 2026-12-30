import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch

from aslm.v15_ops import CompactProjection
from aslm.v16_ops import encoded, ridge_fit, choose_rank
from aslm.v16_colab import (CachedTargets, cache_targets, check_entries, compare_reports, TEXT_PROMPTS)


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

class ColabTests(unittest.TestCase):
    def config(self):
        return {"meta":{"model":"test","revision":"pinned","transformers":"test","parameters":1,
                        "dtype":"torch.float32","gpu":"test"},"context":3,"keep":2}

    def test_lossless_teacher_targets_and_window_identity(self):
        cfg=self.config()
        w=torch.tensor([[11,12,13,14]])
        logits=torch.randn(1,2,7)
        hidden=torch.randn(1,2,3)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/"cache"
            with patch("aslm.v16_colab.final_hidden",return_value=(logits,hidden)):
                cache_targets(None,[w],cfg,folder,SimpleNamespace(device="cpu",keep=2))
            targets=CachedTargets(folder,cfg,"cpu")
            t,h=targets(w)
            self.assertTrue(torch.equal(t,logits))
            self.assertTrue(torch.equal(h,hidden))
            with self.assertRaises(ValueError):targets(w+1)
            with self.assertRaises(ValueError):CachedTargets(folder,{**cfg,"keep":1},"cpu")

    def test_requires_all_24_rank_entries(self):
        full=[{"layer":i,"k":7} for i in range(24)]
        check_entries(full,7)
        for entries in (full[:-1],full[:-1]+[full[0]],full[:-1]+[{"layer":23,"k":6}]):
            with self.assertRaises(RuntimeError):check_entries(entries,7)

    def test_paired_results_no_false_equivalence(self):
        texts=[{"prompt":p,"completion":"a","token_ids":[1,2]} for p in TEXT_PROMPTS]
        t={"gpu":"T4","dtype":"float32","parameters":100,"layers":0,
           "lm":{"nll":2.,"perplexity":7.389},"cache":{"passed":True},
           "speed":{"generated_tokens":16,"tokens_per_second":10.,"repeat_stable":True},"texts":texts}
        s={**t,"layers":24,"parameters":90,"lm":{"nll":2.1,"perplexity":8.166},
           "speed":{**t["speed"],"tokens_per_second":11.},
           "texts":[{**x,"token_ids":[1,3],"completion":"b"} for x in texts]}
        comparison=compare_reports(t,s)
        self.assertAlmostEqual(comparison["speedup"],1.1)
        self.assertFalse(comparison["ppl_passed"])
        self.assertEqual(comparison["text_comparisons"][0]["common_prefix_tokens"],1)
        with self.assertRaises(ValueError):compare_reports(t,{**s,"gpu":"A100"})
        with self.assertRaises(ValueError):compare_reports(t,{**s,"layers":23})

if __name__=="__main__":
    unittest.main()
