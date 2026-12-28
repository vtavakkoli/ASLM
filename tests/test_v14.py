import unittest
from types import SimpleNamespace
import torch
from torch import nn
from aslm.v14_ops import SpectralLinear,SpectralMLP,NativeDeltaSpectral,IdentityRotary
from aslm.v14_campaign import relative_gate

class TestV14(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(445)
        torch.set_num_threads(2)

    def test_spectral_full_rank(self):
        linear=nn.Linear(32,48);x=torch.randn(2,7,32)
        m=SpectralLinear.from_linear(linear,8)
        torch.testing.assert_close(m(x),linear(x),rtol=2e-5,atol=2e-6)
        small=SpectralLinear.from_linear(linear,4)
        self.assertEqual(small.weight.numel(),linear.weight.numel()//2)
        small(x).square().mean().backward()
        self.assertTrue(torch.isfinite(small.weight.grad).all())

    def test_ffn(self):
        old=SimpleNamespace(gate_proj=nn.Linear(32,64,bias=False),up_proj=nn.Linear(32,64,bias=False),
                            down_proj=nn.Linear(64,32,bias=False),act_fn=nn.SiLU())
        x=torch.randn(1,5,32)
        torch.testing.assert_close(SpectralMLP(old,8)(x),old.down_proj(old.act_fn(old.gate_proj(x))*old.up_proj(x)),
                                   rtol=2e-5,atol=2e-6)

    def test_delta_cache(self):
        old=SimpleNamespace(layer_idx=0,num_v_heads=2,num_k_heads=2,head_k_dim=16,head_v_dim=16,
            key_dim=32,hidden_size=32,conv_kernel_size=4,in_proj_qkv=nn.Linear(32,96,bias=False),
            in_proj_z=nn.Linear(32,32,bias=False),out_proj=nn.Linear(32,32,bias=False),
            conv1d=nn.Conv1d(96,96,4,groups=96,bias=False),in_proj_b=nn.Linear(32,2,bias=False),
            in_proj_a=nn.Linear(32,2,bias=False),dt_bias=nn.Parameter(torch.zeros(2)),
            A_log=nn.Parameter(torch.zeros(2)),norm=nn.LayerNorm(16),layer_norm_epsilon=1e-6)
        m=NativeDeltaSpectral(old,6,8);x=torch.randn(1,11,32)
        full=m(x)
        cache=SimpleNamespace(conv_states=[None],recurrent_states=[None])
        cached=torch.cat([m(x[:,:3],cache_params=cache),*(m(x[:,i:i+1],cache_params=cache) for i in range(3,11))],dim=1)
        torch.testing.assert_close(full,cached,rtol=2e-4,atol=1e-5)
        self.assertEqual(cache.recurrent_states[0].shape,(1,2,8,8))
        full.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        # Separate cache object cannot inherit memory.
        fresh=SimpleNamespace(conv_states=[None],recurrent_states=[None])
        torch.testing.assert_close(m(x[:,:1],cache_params=fresh),full[:,:1],rtol=2e-4,atol=1e-5)

    def test_real_qwen_tiny(self):
        from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16,
            linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=16,
            linear_value_head_dim=16,linear_conv_kernel_dim=4,
            layer_types=["linear_attention","full_attention"],
            rope_parameters={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":.5,"mrope_section":[2,1,1]})
        model=Qwen3_5ForCausalLM(cfg).eval()
        model.model.layers[0].mlp=SpectralMLP(model.model.layers[0].mlp,6)
        model.model.layers[0].linear_attn=NativeDeltaSpectral(model.model.layers[0].linear_attn,6,8)
        x=torch.randint(0,128,(1,8))
        with torch.no_grad():
            for positionless in (False,True):
                if positionless:model.model.rotary_emb=IdentityRotary(model.model.rotary_emb)
                ref=model(input_ids=x,use_cache=False).logits
                out=model(input_ids=x[:,:5],use_cache=True)
                for i in range(5,8):
                    out=model(input_ids=x[:,i:i+1],past_key_values=out.past_key_values,use_cache=True)
                    torch.testing.assert_close(out.logits[:,-1],ref[:,i],rtol=4e-4,atol=3e-5)

    def test_gate(self):
        self.assertTrue(relative_gate({"nll":3.},{"nll":3.05},1.1))
        self.assertFalse(relative_gate({"nll":3.},{"nll":3.2},1.1))

if __name__=="__main__":unittest.main()
