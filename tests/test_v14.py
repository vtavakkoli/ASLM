import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import copy
import json
import torch
from torch import nn
from aslm.v14_ops import SpectralLinear,SpectralMLP,NativeDeltaSpectral,IdentityRotary
from aslm.v14_campaign import relative_gate,cache_audit,smoke,construct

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

    def _delta(self,index=0):
        old=SimpleNamespace(layer_idx=index,num_v_heads=2,num_k_heads=2,head_k_dim=16,head_v_dim=16,
            key_dim=32,hidden_size=32,conv_kernel_size=4,in_proj_qkv=nn.Linear(32,96,bias=False),
            in_proj_z=nn.Linear(32,32,bias=False),out_proj=nn.Linear(32,32,bias=False),
            conv1d=nn.Conv1d(96,96,4,groups=96,bias=False),in_proj_b=nn.Linear(32,2,bias=False),
            in_proj_a=nn.Linear(32,2,bias=False),dt_bias=nn.Parameter(torch.zeros(2)),
            A_log=nn.Parameter(torch.zeros(2)),norm=nn.LayerNorm(16),layer_norm_epsilon=1e-6)
        return NativeDeltaSpectral(old,6,8)

    def test_delta_cache(self):
        m=self._delta();x=torch.randn(1,11,32)
        full=m(x)
        cache=SimpleNamespace(conv_states=[None],recurrent_states=[None])
        cached=torch.cat([m(x[:,:3],cache_params=cache),*(m(x[:,i:i+1],cache_params=cache) for i in range(3,11))],dim=1)
        torch.testing.assert_close(full,cached,rtol=2e-4,atol=1e-5)
        self.assertEqual(cache.recurrent_states[0].shape,(1,2,8,8))
        full.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        fresh=SimpleNamespace(conv_states=[None],recurrent_states=[None])
        torch.testing.assert_close(m(x[:,:1],cache_params=fresh),full[:,:1],rtol=2e-4,atol=1e-5)

    def test_dictionary_cache(self):
        # Transformers 5.14+ uses a per-layer dict keyed by state number.
        # Deliberately use layer 1 so confusing layer_idx and state_idx fails.
        class MultiCache:
            def __init__(self):
                self.layers=[None,SimpleNamespace(conv_states={0:None},recurrent_states={0:None},
                    has_previous_state={0:False},record_past=False)]
                self.calls=[]
            def update_conv_state(self,new,layer_idx,state_idx=0,conv_kernel_size=None):
                self.calls.append((layer_idx,state_idx,new.shape[-1],conv_kernel_size))
                assert layer_idx==1 and state_idx==0 and conv_kernel_size==4
                l=self.layers[layer_idx]
                if l.has_previous_state[state_idx]:
                    new=torch.cat((l.conv_states[state_idx],new),dim=-1)
                new=torch.nn.functional.pad(new,(max(0,conv_kernel_size-new.shape[-1]),0))
                l.conv_states[state_idx]=new[...,-conv_kernel_size:].clone()
                l.has_previous_state[state_idx]=True
            def update_recurrent_state(self,state,layer_idx,state_idx=0):
                self.layers[layer_idx].recurrent_states[state_idx]=state.clone()
        class GetterCache(MultiCache):
            def get_conv_state(self,idx):
                l=self.layers[idx]
                return l.conv_states[0] if l.has_previous_state[0] else None
            def get_recurrent_state(self,idx):
                l=self.layers[idx]
                return l.recurrent_states[0] if l.has_previous_state[0] else None
        m=self._delta(1);x=torch.randn(1,11,32)
        with torch.no_grad():
            full=m(x)
            for cache_type in (MultiCache,GetterCache):
                with self.subTest(cache_type=cache_type.__name__):
                    cache=cache_type()
                    out=torch.cat([m(x[:,:1],cache=cache),m(x[:,1:5],cache=cache),
                        *(m(x[:,i:i+1],cache=cache) for i in range(5,11))],dim=1)
                    torch.testing.assert_close(full,out,rtol=2e-4,atol=1e-5)
                    self.assertEqual(cache.calls[:2],[(1,0,1,4),(1,0,4,4)])
                    self.assertEqual(cache.layers[1].recurrent_states[0].shape,(1,2,8,8))
                    # Reset leaves allocated buffers present but invalid.
                    cache.layers[1].has_previous_state[0]=False
                    torch.testing.assert_close(m(x[:,:1],cache=cache),full[:,:1],rtol=2e-4,atol=1e-5)

    def test_scalar_layer_cache(self):
        class ScalarCache:
            def __init__(self):
                self.layers=[SimpleNamespace(conv_states=None,recurrent_states=None,has_previous_state=False)]
            def update_conv_state(self,new,idx):
                l=self.layers[idx]
                if l.has_previous_state:
                    new=torch.cat((l.conv_states,new),dim=-1)
                else:
                    assert new.shape[-1]==4
                l.conv_states=new[...,-4:].clone()
                l.has_previous_state=True
            def update_recurrent_state(self,state,idx):
                self.layers[idx].recurrent_states=state.clone()
        m=self._delta();x=torch.randn(1,9,32)
        with torch.no_grad():
            cache=ScalarCache()
            got=torch.cat([m(x[:,:1],cache=cache),m(x[:,1:4],cache=cache),
                *(m(x[:,i:i+1],cache=cache) for i in range(4,9))],dim=1)
            torch.testing.assert_close(m(x),got,rtol=2e-4,atol=1e-5)

    def _qwen_tiny(self):
        from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
        cfg=Qwen3_5TextConfig(vocab_size=128,hidden_size=32,intermediate_size=64,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16,
            linear_num_key_heads=2,linear_num_value_heads=2,linear_key_head_dim=16,
            linear_value_head_dim=16,linear_conv_kernel_dim=4,
            layer_types=["linear_attention","full_attention"],
            rope_parameters={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":.5,"mrope_section":[2,1,1]})
        return Qwen3_5ForCausalLM(cfg).eval()

    def test_real_qwen_tiny(self):
        model=self._qwen_tiny()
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

    def test_bf16_fp32_operator_cache(self):
        # The reference mode must preserve BF16 storage and residual dtype
        # while doing projection, convolution and delta-state math in FP32.
        m=self._delta().bfloat16()
        m.precision="fp32"
        x=torch.randn(1,11,32).bfloat16()
        full=m(x)
        cache=SimpleNamespace(conv_states=[None],recurrent_states=[None])
        cached=torch.cat([m(x[:,:3],cache=cache),*(m(x[:,i:i+1],cache=cache) for i in range(3,11))],1)
        self.assertEqual(full.dtype,torch.bfloat16)
        self.assertEqual(m.qkv.weight.dtype,torch.bfloat16)
        self.assertEqual(cache.conv_states[0].dtype,torch.float32)
        self.assertEqual(cache.recurrent_states[0].dtype,torch.float32)
        torch.testing.assert_close(full.float(),cached.float(),rtol=.009,atol=.0002)
        full.float().square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        model=self._qwen_tiny().bfloat16()
        layer=model.model.layers[0]
        layer.mlp=SpectralMLP(layer.mlp,6,"fp32")
        layer.linear_attn=NativeDeltaSpectral(layer.linear_attn,6,8,"fp32")
        windows=[torch.randint(0,128,(1,17)),torch.randint(0,128,(1,17))]
        result=cache_audit(model,windows,"cpu",torch.bfloat16)
        self.assertTrue(result["passed"],result)
        self.assertEqual(result["total_checks"],10)

    def test_smoke_retry_and_diagnostics(self):
        # Force the native cache audit to fail; verify retry, unchanged gate,
        # diagnostics written to disk, and restoration of the original model.
        teacher=self._qwen_tiny().bfloat16()
        student=copy.deepcopy(teacher)
        original=(student.model.layers[0].mlp,student.model.layers[0].linear_attn)
        tok=SimpleNamespace(encode=lambda *args,**kwargs:list(range(1,34)))
        with TemporaryDirectory() as output:
            a=SimpleNamespace(output=Path(output),device="cpu",torch_dtype=torch.bfloat16,
                rank=8,k=6,operator_precision="auto")
            good={"passed":True,"checks":[]}
            failed={"passed":False,"checks":[{"passed":False,"rms_relative":.08}]}
            def replace_module(teacher,student,index,name,windows,a,steps,*,k,rank):
                layer=student.model.layers[index];old=getattr(layer,name)
                setattr(layer,name,construct(old,name,k,rank,a.selected_precision))
                return old,{"steps":steps}
            with patch("aslm.v14_campaign.cache_audit",side_effect=[good,failed,good,good]), \
                 patch("aslm.v14_campaign.trace_cache_failure",return_value=[{"module":"layer-0","rms_relative":.08}]), \
                 patch("aslm.v14_campaign.train_local",side_effect=replace_module), \
                 patch("aslm.v14_campaign.train_logits",return_value=([],{"steps":1})):
                report=smoke(teacher,student,tok,[0],a)
            self.assertEqual(report["selected_precision"],"fp32")
            self.assertEqual([x["status"] for x in report["attempts"]],["rejected","passed"])
            saved=json.loads((a.output/"smoke.json").read_text())
            self.assertEqual(saved["attempts"][0]["layer_trace"][0]["module"],"layer-0")
            self.assertIs(student.model.layers[0].mlp,original[0])
            self.assertIs(student.model.layers[0].linear_attn,original[1])

            # A real rollback snapshot is accepted only when the restored
            # model itself passes a second cache audit.
            a.output=Path(output)/"rollback"
            restored=[]
            def fake_kd(teacher,student,windows,a,steps):
                m=student.model.layers[0].mlp
                snap={k:v.clone() for k,v in m.state_dict().items()}
                with torch.no_grad():m.gate_proj.weight.add_(1)
                restored.append((m,snap))
                return [(m,snap)],{"steps":1}
            def audit_restore(*args):
                model=args[0]
                if not restored:return good
                m,snap=restored[0]
                return good if torch.equal(m.gate_proj.weight,snap["gate_proj.weight"]) else failed
            with patch("aslm.v14_campaign.cache_audit",side_effect=audit_restore), \
                 patch("aslm.v14_campaign.trace_cache_failure",return_value=[]), \
                 patch("aslm.v14_campaign.train_local",side_effect=replace_module), \
                 patch("aslm.v14_campaign.train_logits",side_effect=fake_kd):
                report=smoke(teacher,student,tok,[0],a)
            self.assertEqual(report["selected_precision"],"native")
            self.assertEqual(report["attempts"][0]["logit_kd_status"],"rejected")
            self.assertTrue(report["attempts"][0]["pre_kd_cache"]["passed"])
            self.assertIs(student.model.layers[0].mlp,original[0])

    def test_gate(self):
        self.assertTrue(relative_gate({"nll":3.},{"nll":3.05},1.1))
        self.assertFalse(relative_gate({"nll":3.},{"nll":3.2},1.1))

if __name__=="__main__":unittest.main()
