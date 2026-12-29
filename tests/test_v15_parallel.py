"""Offline checks for parallel request routing; GPU smoke is on the target node."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from aslm.v15_parallel import cpu_layout,work_chunks,restore_reply,GPUWorkers


class TestParallel(unittest.TestCase):
    def test_cpu_layout(self):
        for n,g in ((320,8),(9,8),(8,8),(32,1),(1,1)):
            cpu=list(range(50,50+n))
            parent,shards=cpu_layout(cpu,g)
            self.assertEqual(len(shards),g)
            self.assertTrue(all(shards))
            flat=sum(shards,[])
            self.assertEqual(len(flat),len(set(flat)))
            self.assertEqual(set(flat)|set(parent),set(cpu))
            if n>g:self.assertFalse(set(parent)&set(flat))

    def test_likelihood_keep_context_groups(self):
        req=[("context"+str(i%7),str(i)) for i in range(93)]
        chunks=work_chunks("loglikelihood",req,8)
        self.assertEqual(sorted(i for c in chunks for i,_ in c),list(range(len(req))))
        assigned={}
        for j,c in enumerate(chunks):
            for _,a in c:
                self.assertEqual(assigned.setdefault(a[0],j),j)

    def test_generations_and_restore_order(self):
        req=[("prompt"+str(i),{"max_gen_toks":256}) for i in range(491)]
        chunks=work_chunks("generate_until",req,8,2)
        results=[None]*len(req);seen=set()
        for c in reversed(chunks):
            restore_reply(results,[i for i,_ in c],[a[0] for _,a in c],seen)
        self.assertEqual(results,[a[0] for a in req])
        self.assertEqual(len(seen),491)
        with self.assertRaises(RuntimeError):restore_reply(results,[0],["duplicate"],seen)
        with self.assertRaises(RuntimeError):restore_reply(results,[491],["bad"],seen)

    def test_full_pool_router_reassembles(self):
        class FakeQueue:
            def __init__(self):self.pending=[]
            def put(self,x):self.pending.append(x)
            def receive(self,timeout):
                jid,method,rows=self.pending.pop()
                return ("result",0,jid,[i for i,_ in rows],[a[0] for _,a in rows],1)
        p=GPUWorkers.__new__(GPUWorkers)
        p.jobs=FakeQueue();p._receive=p.jobs.receive
        p.processes=[object() for _ in range(4)]
        p.healthy=True;p.generation_chunk=1;p.truncated=0
        requests=[SimpleNamespace(args=(f"t{i}",{})) for i in range(19)]
        self.assertEqual(p.call("generate_until",requests),[r.args[0] for r in requests])
        self.assertEqual(p.truncated,19)

    @unittest.skipUnless(importlib.util.find_spec("lm_eval") and importlib.util.find_spec("torch"),"optional harness")
    def test_proxy_adapter_original_harness(self):
        from aslm.v15_parallel import proxy_adapter
        from aslm.v13_quality import make_adapter
        from aslm.v11_delta import DeltaSpectralLM,DeltaConfig
        import torch
        torch.manual_seed(7);torch.set_num_threads(2)
        class Tokenizer:
            eos_token_id=1;bos_token_id=2
            def encode(self,text,add_special_tokens=False):return [3+ord(c)%90 for c in text]
            def decode(self,ids,**kw):return "".join(chr(32+int(x)%90) for x in ids)
        model=DeltaSpectralLM(DeltaConfig(vocab_size=96,dim=32,layers=2,heads=2,kv_heads=1,head_dim=16,
                  ff=64,delta_rank=8,attention_every=2,chunk=4,k=32,direct_init=True,native_intermediates=True)).eval()
        tok=Tokenizer();local=make_adapter(model,tok,"cpu",64,8)
        class Pool:
            truncated=0
            def call(self,method,requests):
                before=local.truncated
                res=getattr(local,method)(requests)
                self.truncated+=local.truncated-before
                return res
        proxy=proxy_adapter(Pool(),tok,64,8)
        ll=[SimpleNamespace(args=("A or B?",s)) for s in (" A"," B")]
        self.assertEqual(local.loglikelihood(ll),proxy.loglikelihood(ll))
        gen=[SimpleNamespace(args=("Hello",{"max_gen_toks":4,"until":[]}))]
        self.assertEqual(local.generate_until(gen),proxy.generate_until(gen))


if __name__=="__main__":unittest.main()
