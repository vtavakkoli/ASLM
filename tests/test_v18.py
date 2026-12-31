import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from dataclasses import asdict
from aslm.v17_config import BUDGET, REVISION, TEACHER, TEACHER_PARAMETERS
from aslm.v17_kd import losses,teacher_groups
from aslm.v17_model import relations
from aslm.v18_config import make_spec,spectral_counts,cache_geometry
from aslm.v18_model import GlobalSpectralLM,GlobalSpectralMixer
from aslm.v17_campaign import load_data,train
from aslm.v16_colab import window_key


class SpectralAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_comparison_rejects_mismatched_budget(self):
        from scripts.compare_v18 import compare
        c={"identity":{"gpu":"same"},"train_windows":["a"],"validation_windows":["b"],
           "target_identity":{"seed":42},"selected_step":3,"stage_steps":[1,1,1],
           "selected_exposures":384,"fast50_manifest_id":"same","fast50_samples":{"x":50},
           "fast50":{"x":.5},"cache_passed":True,"repeat_stable":True,"tok_per_s":10.,
           "ppl":10.,"global_kv_bytes":100,"name":"v17"}
        improved={**c,"name":"v18","tok_per_s":20.,"global_kv_bytes":50}
        self.assertTrue(compare(c,improved)["quality_preserving_speed_screen_eligible"])
        wrong={**improved,"selected_step":2}
        self.assertFalse(compare(c,wrong)["quality_preserving_speed_screen_eligible"])
        self.assertFalse(compare(c,{**improved,"fast50_manifest_id":"different"})["quality_preserving_speed_screen_eligible"])

    def test_budget(self):
        c=make_spec()
        self.assertEqual(spectral_counts(c)["trainable_parameters"],375173056)
        self.assertLessEqual(spectral_counts(c)["trainable_parameters"],BUDGET)
        self.assertEqual(cache_geometry(c,tokens=4096)["reduction_vs_v17"],.5)
        self.assertEqual(cache_geometry(c,tokens=4096)["active_global_kv_bytes"],18874368)

    def test_dense_reference_and_packing(self):
        torch.manual_seed(42)
        c=make_spec(97,tiny=True)
        a=GlobalSpectralMixer(c).eval()
        x=torch.randn(2,7,c.dim)
        with torch.no_grad():
            y,(kc,vc)=a(x)
            pairs=a.pairs();qids=a.row_ids(pairs,True);kids=a.row_ids(pairs)
            def full(p,ids,h):
                return p(x).index_select(-1,ids).reshape(2,7,h,c.global_rank).transpose(1,2)
            q=a._rope(full(a.q_proj,qids,c.heads),pairs.repeat_interleave(c.heads//c.kv_heads,0),0)
            k=a._rope(full(a.k_proj,kids,c.kv_heads),pairs,0)
            v=full(a.v_proj,kids,c.kv_heads)
            z=(q@k.repeat_interleave(c.heads//c.kv_heads,1).transpose(-1,-2))/c.global_rank**.5
            z=z.masked_fill(torch.ones(7,7,dtype=torch.bool).triu(1),-torch.inf)
            ref=z.softmax(-1)@v.repeat_interleave(c.heads//c.kv_heads,1)
            ref=F.linear(ref.transpose(1,2).reshape(2,7,-1),a.o_weight.index_select(1,qids))
            torch.testing.assert_close(y,ref,atol=2e-6,rtol=1e-5)
            torch.testing.assert_close(kc,k)
            torch.testing.assert_close(vc,v)
            self.assertEqual(kc.shape,(2,c.kv_heads,7,c.global_rank))
            self.assertIsNotNone(a._packed)
            old=a._packed
            a.o_weight.add_(.01)
            a(x)
            self.assertIsNot(a._packed,old)
            a.float()
            self.assertIsNone(a._packed)

    def test_causal_prefill_chunk_decode_and_positionless(self):
        torch.manual_seed(7)
        for rope in (True,False):
            c=make_spec(97,tiny=True,rope=rope)
            m=GlobalSpectralLM(c).eval()
            self.assertEqual(sum(p.numel() for p in m.parameters()),spectral_counts(c)["trainable_parameters"])
            x=torch.randint(0,97,(1,13))
            with torch.no_grad():
                y=m(x).logits
                p=m(x[:,:5],use_cache=True)
                q=m(x[:,5:10],use_cache=True,past_key_values=p.past_key_values)
                r=m(x[:,10:],use_cache=True,past_key_values=q.past_key_values)
                torch.testing.assert_close(torch.cat([p.logits,q.logits,r.logits],1),y,atol=3e-5,rtol=5e-4)
                alt=x.clone();alt[:,7:]=torch.randint(0,97,(1,6))
                torch.testing.assert_close(m(alt).logits[:,:7],y[:,:7],atol=1e-5,rtol=5e-4)
                report=m.routing_report(r.past_key_values)
                self.assertEqual(report["actual_global_kv_bytes"],cache_geometry(c,bytes_per_value=4,tokens=13)["active_global_kv_bytes"])
                self.assertEqual(report["total_cache_bytes"],m.cache_bytes(r.past_key_values))
                restored=GlobalSpectralLM(c).eval();restored.load_state_dict(m.state_dict())
                torch.testing.assert_close(restored(x).logits,y)
                for b in restored.blocks:
                    if b.global_attention:self.assertEqual(b.mixer.use_rope,rope)

    def test_train_warmup_and_hard_router(self):
        torch.manual_seed(5)
        c=make_spec(97,tiny=True)
        m=GlobalSpectralLM(c).train();m.activation_checkpointing=True
        x=torch.randint(0,97,(1,9))
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
        mixers=[b.mixer for b in m.blocks if b.global_attention]
        initial=mixers[0].frequency_scores.detach().clone()
        for stage in (0,1,2):
            m.set_training_stage(stage);opt.zero_grad(set_to_none=True)
            out,h=m(x[:,:-1],logits_to_keep=4,return_relations=True)
            ids,logp=teacher_groups(torch.randn(1,4,97),8,2.)
            loss,_=losses(out.logits,x[:,1:][:,-4:],h,ids,logp,relations(torch.randn(1,4,4,64)),2.,(.25,.65,.1))
            loss.backward()
            for name,p in m.named_parameters():
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)
            for a in mixers:
                self.assertGreater(float(a.frequency_scores.grad.abs().sum()),0.)
            opt.step()
        self.assertFalse(torch.equal(initial,mixers[0].frequency_scores.detach()))
        # Selection order remains unchanged when inference weights are cast.
        live=mixers[0];pairs=live.pairs().clone();live.bfloat16()
        self.assertEqual(live.frequency_scores.dtype,torch.float32)
        torch.testing.assert_close(live.pairs(),pairs)
        fixed=GlobalSpectralLM(make_spec(97,tiny=True,learned_support=False))
        self.assertFalse(any("frequency_scores" in name for name,_ in fixed.named_parameters()))
        self.assertEqual(sum(p.numel() for p in fixed.parameters()),spectral_counts(fixed.config)["trainable_parameters"])

    def test_real_campaign_three_steps_tiny_cpu_and_shared_targets(self):
        torch.manual_seed(3);c=make_spec(97,tiny=True)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"teacher";root.mkdir();(root/"targets").mkdir()
            out=Path(d)/"student";out.mkdir()
            windows={name:[torch.randint(0,97,(1,13))] for name in ("train","validation","test")}
            hashes={k:[window_key(w) for w in v] for k,v in windows.items()}
            meta={"context":12,"keep":4,"topk":8,"temperature":2.,"seed":3,"dtype":"float32",
                  "train_windows":1,"validation_windows":1,"test_windows":1,"revision":REVISION,
                  "teacher":TEACHER,"teacher_parameters":TEACHER_PARAMETERS,"teacher_vocab":97,
                  "config":asdict(c),"windows":hashes}
            (root/"targets.json").write_text(json.dumps(meta))
            torch.save(windows,root/"windows.pt")
            torch.save(torch.randn(97,16)*.02,root/"embedding-init.pt")
            ids,logp=teacher_groups(torch.randn(1,4,97),8,2.)
            torch.save({"window":hashes["train"][0],"ids":ids,"logp":logp,
                        "relations":relations(torch.randn(1,4,4,64))},root/"targets/0000000.pt")
            a=SimpleNamespace(output=out,teacher_cache=root,architecture="v18",context=12,keep=4,topk=8,
                              temperature=2.,seed=3,dtype="float32",train_windows=1,validation_windows=1,
                              test_windows=1,device="cpu",checkpoint_activations=True,steps=3,
                              max_train_minutes=0.,log_every=1)
            with patch("aslm.v17_campaign.architecture_spec",return_value=c):
                _,loaded=load_data(a);self.assertEqual(len(loaded["train"]),1)
                train(a)
            report=json.loads((out/"training.json").read_text())
            self.assertEqual(report["steps"],3)
            self.assertEqual(report["status"],"completed")
            self.assertEqual([x["routing_mode"] for x in report["stages"]],
                             ["soft-full-bank","hard-active-bank","hard-active-bank"])
            self.assertTrue((out/"student.pt").exists())
            self.assertFalse((root/"student.pt").exists())


if __name__=="__main__":unittest.main()
