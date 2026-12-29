import unittest
from types import SimpleNamespace
import torch
from torch import nn
from aslm.v15_ops import (AdaptiveFFN, CompactProjection, block_cov, block_gram,
                         learned_basis,dct_basis,schedule,count_params)

class TestV15(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        torch.set_num_threads(2)

    def test_weighted_subspace(self):
        # One block; correlated activations, unequal variances. Verify weighted
        # low-rank reconstruction is no worse than the fixed DCT top-K control.
        x=torch.randn(4096,8) @ (torch.randn(8,8)+torch.diag(torch.arange(1.,9.)))
        w=torch.randn(15,8)
        c,g=block_cov(x),block_gram(w)
        e,d,scores,norm=learned_basis(c,g)
        identity=e.transpose(-1,-2)@norm@e
        torch.testing.assert_close(identity,torch.eye(8)[None],rtol=2e-4,atol=2e-4)
        torch.testing.assert_close((w@d[0])@e[0].T,w,rtol=2e-4,atol=2e-4)
        t=x@w.T
        dc,dd,_,_=dct_basis(c,g)
        for k in (4,6,7):
            a=CompactProjection(w,None,e,d,k)(x)
            b=CompactProjection(w,None,dc,dd,k)(x)
            self.assertLessEqual(float((a-t).square().mean()),float((b-t).square().mean())+1e-4)
        self.assertTrue(bool((scores[:,1:]<=scores[:,:-1]).all()))

    def test_ffn_full_rank_and_grad(self):
        old=SimpleNamespace(gate_proj=nn.Linear(32,64,bias=False),up_proj=nn.Linear(32,64,bias=False),
                            down_proj=nn.Linear(64,32,bias=False),act_fn=nn.SiLU())
        x=torch.randn(2,32,32)
        z=old.act_fn(old.gate_proj(x))*old.up_proj(x)
        ci,cd=block_cov(x),block_cov(z)
        full=AdaptiveFFN(old,ci,cd,8)
        torch.testing.assert_close(full(x),old.down_proj(z),rtol=2e-4,atol=2e-5)
        for k in (4,6,7):
            m=AdaptiveFFN(old,ci,cd,k)
            self.assertLess(count_params(m),sum(count_params(p) for p in (old.gate_proj,old.up_proj,old.down_proj)))
            m(x).square().mean().backward()
            for p in m.parameters():self.assertIsNotNone(p.grad);self.assertTrue(torch.isfinite(p.grad).all())

    def test_rank_and_schedule(self):
        s=[schedule(i,120) for i in range(120)]
        self.assertEqual(s[0],1e-3);self.assertEqual(s[-1],5e-5)
        self.assertTrue(all(x>y for x,y in zip(s,s[1:])))
        with self.assertRaises(ValueError):schedule(0,0)

    def test_tiny_qwen_capture_and_roundtrip(self):
        import copy
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
        from aslm.v15_campaign import capture_input, final_hidden, save_patch,load_patch,freeze
        from aslm.v14_campaign import cache_audit
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16,
            linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=16,
            linear_value_head_dim=16,linear_conv_kernel_dim=4,
            layer_types=["linear_attention","full_attention"],
            rope_parameters={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":.5,"mrope_section":[2,1,1]})
        teacher=freeze(Qwen3_5ForCausalLM(cfg))
        student=copy.deepcopy(teacher)
        w=torch.randint(0,128,(1,17))
        x,r=capture_input(student,0,w,"cpu")
        self.assertEqual(x.shape,r.shape)
        layer=student.model.layers[0];old=layer.mlp
        with torch.no_grad():z=old.act_fn(old.gate_proj(x))*old.up_proj(x)
        layer.mlp=AdaptiveFFN(old,block_cov(x),block_cov(z),6)
        pred,h=final_hidden(student,w[:,:-1],4)
        (pred.square().mean()+h.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.mlp.parameters()))
        self.assertTrue(cache_audit(student,[w,w],"cpu",torch.float32)["passed"])
        with TemporaryDirectory() as out:
            path=Path(out)/"patch.pt"
            save_patch(student,{"revision":"test"},path)
            restored=load_patch(copy.deepcopy(teacher),path,"test")
            with torch.no_grad():
                torch.testing.assert_close(restored(input_ids=w).logits,student(input_ids=w).logits,rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available(),"actual CUDA required")
    def test_fused_bf16(self):
        try:import triton
        except ImportError:self.skipTest("Triton unavailable")
        from aslm.v15_triton import fused_gemv,compact_encode
        for k in (4,6,7):
            x=torch.randn(1,1,128,device="cuda",dtype=torch.bfloat16)
            w=torch.randn(256,128,device="cuda",dtype=torch.bfloat16)
            c=block_cov(torch.randn(32,128,device="cuda"))
            e,d,_,_=learned_basis(c,block_gram(w))
            p=CompactProjection(w,None,e,d,k).eval()
            with torch.no_grad():
                ref=p(x);got=fused_gemv(x,p.basis,p.weight)
                rms=(ref.float()-got.float()).square().mean().sqrt()/ref.float().square().mean().sqrt()
                self.assertLessEqual(float(rms),.025)
                torch.testing.assert_close(p.weight @ compact_encode(x,p.basis).flatten(),ref.flatten(),rtol=.03,atol=.1)

if __name__=="__main__":unittest.main()
