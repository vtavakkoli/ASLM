import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch not installed")
class V11Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17);torch.set_num_threads(2)

    def test_native_cpu_selected_and_integer(self):
        from aslm.v10 import CompactLinear,Recipe10
        from aslm.v11_ops import Packed11,Int8Linear11
        for dtype in (torch.float32,torch.bfloat16):
            for spectral in (False,True):
                for k in (24,32,64):
                    l=CompactLinear(torch.nn.Linear(32,48),Recipe10(k,"all",False,True),from_dense=True)
                    l.input_spectral=spectral;l.eval().freeze(dtype);l.to(dtype=dtype)
                    native=Packed11(l,"cpu-native")
                    x=torch.randn(2,5,32).to(dtype)
                    torch.testing.assert_close(native(x),l(x),rtol=.04 if dtype==torch.bfloat16 else 1e-4,
                                               atol=.02 if dtype==torch.bfloat16 else 1e-5)
                    quant=Packed11(l,"int8")
                    self.assertTrue(bool(torch.isfinite(quant(x)).all()))
                    self.assertLess(float((quant(x).float()-l(x).float()).square().mean().sqrt()),.1)
        dense=torch.nn.Linear(32,48)
        q=Int8Linear11(dense.weight,dense.bias)
        x=torch.randn(2,3,32)
        self.assertLess(float((q(x)-dense(x)).square().mean().sqrt()),.1)

    def test_delta_scan_and_grad(self):
        from aslm.v11_delta import delta_scan,delta_step_reference
        from torch.nn import functional as F
        q,k,v=[torch.randn(2,3,19,8,requires_grad=True) for _ in range(3)]
        qn,kn=F.normalize(q,dim=-1),F.normalize(k,dim=-1)
        beta=torch.rand(2,3,19,requires_grad=True)
        decay=.9+.099*torch.rand(2,3,19,requires_grad=True)
        s=torch.randn(2,3,8,8)*.1;ref=s;out=[]
        for i in range(19):
            y,ref=delta_step_reference(qn[:,:,i],kn[:,:,i],v[:,:,i],beta[:,:,i],decay[:,:,i],ref)
            out.append(y)
        y,last=delta_scan(qn,kn,v,beta,decay,s,chunk=5)
        torch.testing.assert_close(y,torch.stack(out,2),rtol=2e-4,atol=2e-5)
        torch.testing.assert_close(last,ref,rtol=2e-4,atol=2e-5)
        (y.square().mean()+last.square().mean()).backward()
        for g in (q.grad,k.grad,v.grad,beta.grad):
            self.assertTrue(bool(torch.isfinite(g).all()));self.assertGreater(float(g.abs().sum()),0)

    def test_native_delta_cache_training_and_matching(self):
        from aslm.v11_delta import DeltaConfig,build_delta,DeltaMixer,GlobalMixer
        from aslm.v10 import freeze10,count
        from aslm.v10_train import train
        # Large enough embedding to make rounded FFN width match within one percent.
        cfg=DeltaConfig(vocab_size=4096,dim=64,layers=4,heads=4,kv_heads=2,head_dim=16,ff=128,delta_rank=8,attention_every=2,chunk=4)
        m,c=build_delta(cfg,"delta-spectral",42)
        d,dc=build_delta(cfg,"delta-dense-matched",42)
        self.assertLess(abs(count(m)-count(d))/count(m),.01)
        self.assertEqual(sum(isinstance(x,DeltaMixer) for x in m.modules()),2)
        self.assertEqual(sum(isinstance(x,GlobalMixer) for x in m.modules()),2)
        data=torch.randint(5,512,(8,9),dtype=torch.int32)
        seen=[]
        train(m,data,23,8,2,"cpu","bfloat16",.001,lambda row,save:seen.append((row,save)),[11,23])
        self.assertEqual([x["tokens"] for x,save in seen if save],[11,23])
        ids=torch.randint(5,512,(1,13))
        with torch.inference_mode():
            first=m(ids).logits
            cache=None;pieces=[]
            for i in range(ids.shape[-1]):
                o=m(ids[:,i:i+1],use_cache=True,past_key_values=cache);cache=o.past_key_values;pieces.append(o.logits)
            torch.testing.assert_close(first,torch.cat(pieces,1),rtol=1e-3,atol=2e-4)
            self.assertEqual(cache.position,13)
            prefix=m(ids[:,:5],use_cache=True)
            continued=m(ids[:,5:],use_cache=True,past_key_values=prefix.past_key_values)
            torch.testing.assert_close(first[:,5:],continued.logits,rtol=1e-3,atol=2e-4)
            self.assertGreater(m.cache_bytes(cache),m.cache_bytes(prefix.past_key_values))
            # Delta states have a fixed-size cache, while global layers grow.
            self.assertEqual(cache.states[0].shape,prefix.past_key_values.states[0].shape)
            self.assertTrue(torch.equal(m.generate(ids,max_new_tokens=3)[:,:13],ids))
            freeze10(m,torch.float32)
            torch.testing.assert_close(first,m(ids).logits,rtol=1e-3,atol=2e-4)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(),"CUDA unavailable")
    def test_cuda_operator_and_delta(self):
        from aslm.v10 import CompactLinear,Recipe10
        from aslm.v11_ops import Packed11
        from aslm.v11_delta import delta_step_reference
        from aslm import gpu11
        if gpu11.triton is None:self.skipTest("Triton unavailable")
        for dtype in (torch.float32,torch.bfloat16):
            l=CompactLinear(torch.nn.Linear(128,96,device="cuda"),Recipe10(32,"all",False,True),from_dense=True)
            l.eval().freeze(dtype);l.to(dtype=dtype)
            for backend in ("cuda-gather","cuda-fused","int8"):
                m=Packed11(l,backend);x=torch.randn(1,1,128,device="cuda",dtype=dtype)
                y=m(x);self.assertTrue(bool(torch.isfinite(y).all()))
                if backend!="int8":torch.testing.assert_close(y,l(x),rtol=.04 if dtype==torch.bfloat16 else 2e-4,atol=.025 if dtype==torch.bfloat16 else 2e-5)
        q,k,v=[torch.randn(1,3,16,device="cuda") for _ in range(3)]
        q=torch.nn.functional.normalize(q,dim=-1);k=torch.nn.functional.normalize(k,dim=-1)
        b=torch.rand(1,3,device="cuda");d=.95+.04*b;s=torch.randn(1,3,16,16,device="cuda")*.1
        a,ss=delta_step_reference(q,k,v,b,d,s)
        z,zz=gpu11.delta_step(q,k,v,b,d,s)
        torch.testing.assert_close(a,z,rtol=5e-4,atol=5e-5)
        torch.testing.assert_close(ss,zz,rtol=5e-4,atol=5e-5)


if __name__=="__main__":unittest.main()
