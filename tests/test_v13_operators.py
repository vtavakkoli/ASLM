"""Small numerical checks; no CPU performance benchmarks or GPU claims."""
import copy
import unittest
import torch
from aslm.v11_delta import DeltaSpectralLM,DeltaConfig
from aslm.v10 import freeze10
from aslm.v13_gpu import apply_engine,GraphDecoder

def tiny():
    torch.manual_seed(11)
    c=DeltaConfig(vocab_size=96,dim=32,layers=2,heads=2,kv_heads=1,head_dim=16,
                  ff=64,delta_rank=8,attention_every=2,chunk=4,k=32,direct_init=True,native_intermediates=True)
    m=DeltaSpectralLM(c).eval()
    freeze10(m,torch.float32);return m

class OperatorsTest(unittest.TestCase):
    @torch.inference_mode()
    def test_packed_grouped(self):
        x=torch.tensor([[1,2,3,4]])
        for engine in ("packed","grouped"):
            base=tiny();candidate=copy.deepcopy(base);apply_engine(candidate,engine)
            self.assertTrue(torch.allclose(base(x).logits,candidate(x).logits,rtol=2e-4,atol=2e-5))
            self.assertTrue(torch.equal(base.generate(x,max_new_tokens=8),candidate.generate(x,max_new_tokens=8)))
    @torch.inference_mode()
    def test_static_step_eager(self):
        m=tiny();x=torch.tensor([[1,2,3,4]])
        d=GraphDecoder(m,32)
        for prompt in (x,x[:,:2]):
            expected=m.generate(prompt,max_new_tokens=8)[:,prompt.shape[1]:]
            self.assertTrue(torch.equal(expected,d.generate(prompt,8,capture=False)))
    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    @torch.inference_mode()
    def test_cuda_graph(self):
        m=tiny().cuda();x=torch.tensor([[1,2,3,4]],device="cuda")
        d=GraphDecoder(m,32)
        for prompt in (x,x[:,:2]):
            expected=m.generate(prompt,max_new_tokens=8)[:,prompt.shape[1]:]
            self.assertTrue(torch.equal(expected,d.generate(prompt,8)))
if __name__=="__main__":unittest.main()
