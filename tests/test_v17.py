import unittest
import torch
from torch.nn import functional as F
from aslm.v17_config import make_spec, student_counts, BUDGET, StudentSpec, TEACHER_PARAMETERS
from aslm.v17_model import StudentLM, relations
from aslm.v17_kd import teacher_groups, grouped_logp, kd_loss, losses


class StudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_budget(self):
        c=make_spec()
        n=student_counts(c)
        self.assertEqual(n["trainable_parameters"],376351936)
        self.assertLessEqual(n["trainable_parameters"],BUDGET)
        self.assertGreaterEqual(1-n["trainable_parameters"]/TEACHER_PARAMETERS,.8)
        self.assertEqual((n["delta_layers"],n["global_layers"]),(18,6))
        self.assertEqual(make_spec(248321).ff,4288)

    def test_counts_cache_causality_roundtrip(self):
        torch.manual_seed(7)
        c=make_spec(97,tiny=True)
        s=StudentLM(c).eval()
        self.assertEqual(sum(p.numel() for p in s.parameters()),student_counts(c)["trainable_parameters"])
        self.assertEqual(tuple(s.embed.weight.shape),(97,16))
        x=torch.randint(0,97,(1,12))
        with torch.no_grad():
            full=s(x).logits
            cached=s(x[:,:5],use_cache=True)
            out=[cached.logits]
            for i in range(5,12):
                cached=s(x[:,i:i+1],use_cache=True,past_key_values=cached.past_key_values)
                out.append(cached.logits)
            torch.testing.assert_close(torch.cat(out,dim=1),full,atol=2e-5,rtol=5e-4)
            self.assertEqual(cached.past_key_values.position,12)
            alt=x.clone();alt[:,7:]=torch.randint(0,97,(1,5))
            torch.testing.assert_close(s(alt).logits[:,:7],full[:,:7],atol=1e-6,rtol=1e-5)
            restored=StudentLM(c).eval();restored.load_state_dict(s.state_dict())
            torch.testing.assert_close(restored(x).logits,full)

    def test_tail_grouping_and_gradient(self):
        torch.manual_seed(7)
        t=torch.randn(2,3,7)*2
        ids,logp=teacher_groups(t,6,2.)
        torch.testing.assert_close(logp.exp().sum(-1),torch.ones(2,3))
        s=torch.randn_like(t,requires_grad=True)
        grouped=kd_loss(s,ids,logp,2.)
        true=F.kl_div((s/2).log_softmax(-1),(t/2).softmax(-1),reduction="none").sum(-1).mean()*4
        torch.testing.assert_close(grouped,true,atol=1e-6,rtol=1e-5)
        g1=torch.autograd.grad(grouped,s,retain_graph=True)[0]
        g2=torch.autograd.grad(true,s)[0]
        torch.testing.assert_close(g1,g2,atol=1e-6,rtol=1e-5)
        ids,logp=teacher_groups(t,2,2.)
        self.assertGreaterEqual(float(kd_loss(s,ids,logp,2.).detach()),0.)
        tiny=kd_loss(t,ids,logp,2.)
        self.assertLess(abs(float(tiny)),1e-6)

    def test_train_all_layers(self):
        torch.manual_seed(123)
        c=make_spec(97,tiny=True)
        s=StudentLM(c).train()
        s.activation_checkpointing=True
        x=torch.randint(0,97,(1,9))
        opt=torch.optim.AdamW(s.parameters(),lr=1e-3)
        w=s.embed.weight.detach().clone()
        result,feature=s(x[:,:-1],logits_to_keep=4,return_relations=True)
        self.assertEqual(feature.shape,(1,4,4,4))
        teacher=torch.randn(1,4,97)
        ids,logp=teacher_groups(teacher,8,2.)
        target=relations(torch.randn(1,4,4,128))
        loss,_=losses(result.logits,x[:,1:][:,-4:],feature,ids,logp,target,2.,(.25,.65,.1))
        loss.backward()
        for name,p in s.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        opt.step()
        self.assertFalse(torch.equal(w,s.embed.weight.detach()))


if __name__=="__main__":
    unittest.main()
