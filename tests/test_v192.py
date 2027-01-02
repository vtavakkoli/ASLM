import unittest
import torch
from aslm.v192_optim import CPUOffloadedAdamW, resolve, estimate, make_optimizer


class MemoryOptimizerTests(unittest.TestCase):
    def test_device_policy(self):
        self.assertEqual(resolve("auto",22.5),"adamw8bit")
        self.assertEqual(resolve("auto",22.5,bnb_available=False),"cpu-offload")
        self.assertEqual(resolve("auto",39.5),"adamw")
        self.assertEqual(resolve("auto",22.5,world=4),"adamw")
        self.assertEqual(resolve("cpu-offload",22.5),"cpu-offload")
        with self.assertRaises(ValueError):resolve("adamw8bit",22.5,world=4)
        self.assertEqual(estimate(1785208704,"adamw8bit")["gpu_parameter_gradient_optimizer_bytes_estimate"],17852087040)
        self.assertEqual(estimate(1785208704,"cpu-offload")["cpu_optimizer_moment_bytes_estimate"],14281669632)

    def test_cpu_offload_matches_adamw(self):
        torch.manual_seed(7)
        a=[torch.nn.Parameter(torch.randn(5,7)),torch.nn.Parameter(torch.randn(11))]
        b=[torch.nn.Parameter(p.detach().clone()) for p in a]
        expected=torch.optim.AdamW(a,lr=.002,betas=(.85,.995),eps=1e-8,weight_decay=.03,foreach=False)
        actual=CPUOffloadedAdamW(b,lr=.002,betas=(.85,.995),eps=1e-8,weight_decay=.03,chunk_elements=9)
        for i in range(7):
            lr=.002/(i+1)
            for opt in (expected,actual):opt.param_groups[0]["lr"]=lr;opt.zero_grad(set_to_none=True)
            for j,(p,q) in enumerate(zip(a,b)):
                if j==1 and i%2==0:continue
                g=torch.randn_like(p)
                p.grad=g.clone();q.grad=g.clone()
            expected.step();actual.step()
            for p,q in zip(a,b):torch.testing.assert_close(p,q,atol=2e-7,rtol=2e-6)
        for p in b:
            self.assertEqual(actual.state[p]["exp_avg"].device.type,"cpu")
            self.assertEqual(actual.state[p]["exp_avg_sq"].dtype,torch.float32)

    def test_cpu_reference_factory(self):
        p=torch.nn.Parameter(torch.ones(10))
        opt,info=make_optimizer([p],"auto",.001,torch.device("cpu"),1,10)
        self.assertEqual(info["resolved"],"adamw")
        (p.square().sum()).backward();opt.step()
        self.assertTrue(torch.isfinite(p).all())

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_cpu_offload_cuda(self):
        a=torch.nn.Parameter(torch.randn(65,64,device="cuda"))
        b=torch.nn.Parameter(a.detach().clone())
        opt=CPUOffloadedAdamW([a],lr=.001,chunk_elements=101)
        ref=torch.optim.AdamW([b],lr=.001,foreach=False)
        for _ in range(3):
            g=torch.randn_like(a)
            a.grad=g.clone();b.grad=g.clone();opt.step();ref.step()
        torch.testing.assert_close(a,b,atol=4e-7,rtol=3e-6)


if __name__=="__main__":unittest.main()
