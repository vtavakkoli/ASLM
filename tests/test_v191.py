import unittest
import tempfile
from pathlib import Path
import torch
from torch import nn
from aslm.v191_model import AllSpectralLM, counts, make_spec
from aslm.v191_audit import dual_audit
from aslm.v11_delta import FixedDeltaProjection
from aslm.v19_config import BUDGET


class AllSpectralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_full_size_budget_and_all_blocks(self):
        c=make_spec()
        self.assertEqual((c.layers,c.dim,c.ff),(32,3072,8576))
        with torch.device("meta"):
            m=AllSpectralLM(c)
        self.assertEqual(sum(p.numel() for p in m.parameters()),1785208704)
        self.assertEqual(counts(c)["trainable_parameters"],1785208704)
        self.assertLessEqual(counts(c)["trainable_parameters"],BUDGET)
        report=m.architecture_report()
        self.assertTrue(report["all_decoder_blocks_spectral"])
        self.assertEqual(sum(b.global_attention for b in m.blocks),8)
        self.assertTrue(all(isinstance(b.mixer.gates,FixedDeltaProjection) for b in m.blocks if not b.global_attention))
        self.assertFalse(any(isinstance(x,nn.Linear) for b in m.blocks for x in b.modules()))

    def test_full_prefix_incremental_and_causality(self):
        c=make_spec(97,tiny=True);m=AllSpectralLM(c).eval()
        x=torch.randint(0,97,(1,17))
        with torch.no_grad():
            full=m(x).logits
            past=m(x[:,:8],use_cache=True)
            nxt=m(x[:,8:],use_cache=True,past_key_values=past.past_key_values)
            torch.testing.assert_close(torch.cat([past.logits,nxt.logits],1),full,atol=5e-5,rtol=1e-3)
            other=x.clone();other[:,10:]=torch.randint(0,97,other[:,10:].shape)
            torch.testing.assert_close(m(other).logits[:,:10],full[:,:10],atol=5e-5,rtol=1e-3)
            self.assertTrue(all(s.dtype==torch.float32 for b,s in zip(m.blocks,nxt.past_key_values.states) if not b.global_attention))

    def test_mixed_precision_audit_and_gradients(self):
        c=make_spec(97,tiny=True);m=AllSpectralLM(c)
        windows=[torch.randint(0,97,(1,17)) for _ in range(2)]
        m.train();m.set_training_progress(0,.5)
        loss=m(windows[0][:,:-1],logits_to_keep=4).logits.float().square().mean()
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        r=dual_audit(m,windows,torch.device("cpu"))
        self.assertTrue(r["precisions"]["float32"]["passed"])
        # CPU BF16 kernel behavior is not used as a substitute for the A100 gate.
        self.assertTrue(r["precisions"]["bfloat16"]["delta_state_fp32"])
        self.assertIn("first_module_above_logit_rms_limit",r["precisions"]["bfloat16"]["trace"])

    def test_teacher_aligned_init(self):
        from aslm.v191_init import initialize,restore
        c=make_spec(97,tiny=True)
        class Teacher(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed=nn.Embedding(97,80)
                self.model=nn.Module()
                self.model.rotary_emb=nn.Identity()
                self.model.layers=nn.ModuleList()
                for _ in range(c.layers):
                    layer=nn.Module();layer.mlp=nn.Module()
                    layer.mlp.gate_proj=nn.Linear(80,160,bias=False)
                    layer.mlp.up_proj=nn.Linear(80,160,bias=False)
                    layer.mlp.down_proj=nn.Linear(160,80,bias=False)
                    self.model.layers.append(layer)
            def get_input_embeddings(self):return self.embed
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            report=initialize(Teacher(),c,root,42)
            self.assertEqual(report["ffn_layers"],c.layers)
            model=AllSpectralLM(c)
            restore(model,root)
            for block in model.blocks:
                for p in (block.mlp.gate_proj,block.mlp.up_proj,block.mlp.down_proj):
                    self.assertTrue(torch.isfinite(p.weight).all())
                    self.assertTrue(torch.equal(p.fixed_flat,(p.fixed_support+torch.arange(p.ni)[:,None]*8).flatten()))
            self.assertTrue(torch.isfinite(model(torch.randint(0,97,(1,12))).logits).all())

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),"requires BF16 CUDA")
    def test_cuda_dual_precision(self):
        m=AllSpectralLM(make_spec(97,tiny=True)).cuda()
        torch.set_float32_matmul_precision("highest")
        windows=[torch.randint(0,97,(1,33)) for _ in range(2)]
        self.assertTrue(dual_audit(m,windows,torch.device("cuda"))["passed"])


if __name__=="__main__":unittest.main()
