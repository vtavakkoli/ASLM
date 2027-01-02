import unittest
import torch
from aslm.v193_precision import choose,probe
from aslm.v192_optim import CPUOffloadedAdamW,resolve,estimate


class AdaptivePrecisionTests(unittest.TestCase):
    def test_device_policy(self):
        self.assertEqual(choose("auto",(8,0),True,True),"bfloat16")
        self.assertEqual(choose("auto",(8,0),False,True),"float16")
        self.assertEqual(choose("auto",(7,5),True,True),"float16")
        self.assertEqual(choose("float16",(8,0),True,True),"float16")
        with self.assertRaises(RuntimeError):choose("bfloat16",(7,5),True,True)
        with self.assertRaises(RuntimeError):choose("auto",(7,5),False,False)
        self.assertEqual(resolve("auto",15),"cpu-grad-offload")
        self.assertEqual(estimate(100,"cpu-grad-offload")["cpu_gradient_bytes_estimate"],400)

    def test_accumulation_scaling_clipping_and_offload(self):
        torch.manual_seed(3)
        a=torch.nn.Parameter(torch.randn(5,7))
        b=torch.nn.Parameter(a.detach().clone())
        base=torch.optim.AdamW([a],lr=.002,foreach=False)
        opt=CPUOffloadedAdamW([b],lr=.002,chunk_elements=9,gradient_offload=True)
        for i in range(3):
            base.zero_grad();opt.zero_grad()
            for _ in range(3):
                x=torch.randn_like(a)
                (a*x).sum().backward()
                ((b*x).sum()*128).backward()
                self.assertIsNone(b.grad)
            ref_norm=float(torch.nn.utils.clip_grad_norm_([a],1.))
            self.assertAlmostEqual(opt.unscale_and_clip(128),ref_norm,places=5)
            base.step();opt.step()
            torch.testing.assert_close(a,b,rtol=3e-6,atol=3e-7)
        opt.zero_grad()
        (b.sum()*float("inf")).backward()
        self.assertEqual(opt.unscale_and_clip(1),float("inf"))
        opt.zero_grad();self.assertFalse(opt.cpu_grads)

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_native_probe(self):
        dtype,info=probe(torch.device("cuda:0"))
        self.assertIn(dtype,(torch.float16,torch.bfloat16))
        self.assertIn(info["precision"],("float16","bfloat16"))


if __name__=="__main__":unittest.main()
