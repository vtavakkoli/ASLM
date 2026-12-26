import copy
import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch not installed")
class V09Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_column_selection_full_rank_and_gradients(self):
        from aslm.v09 import Recipe09,ColumnLinear,column_support
        s=torch.ones(2,3,8,8)
        m=torch.ones(3,8);m[:,-1]=10
        self.assertTrue(bool((column_support(s,m,1)==7).all()))
        layer=torch.nn.Linear(32,48,bias=True)
        r=Recipe09(k=64,codec="float32",backend="reference",activation_dtype="float32")
        spec=ColumnLinear(layer,r)
        x=torch.randn(2,3,32)
        torch.testing.assert_close(layer(x),spec(x),rtol=3e-5,atol=5e-6)
        spec(x).square().mean().backward()
        self.assertGreater(float(spec.values.grad.abs().sum()),0)
        spec.pack()
        torch.testing.assert_close(layer(x),spec(x),rtol=3e-5,atol=5e-6)
        self.assertEqual(spec.indices.dtype,torch.uint8)
        self.assertEqual(spec.indices.shape,(6,4,8))

    def test_qat_and_progressive_bound(self):
        from aslm.v09 import Recipe09,ColumnLinear
        r=Recipe09(k=48,backend="reference",activation_dtype="float32",progressive_tol=.4)
        l=ColumnLinear(torch.nn.Linear(32,48,bias=False),r)
        z=torch.randn(12,32)
        y=l(z).detach();l.pack()
        l.progressive_tol=None
        torch.testing.assert_close(l(z),y,rtol=3e-5,atol=5e-6)
        self.assertEqual(l.codes.dtype,torch.int8)
        l.progressive_tol=.4
        budgets=l.route(z)
        full=l.spectrum()
        for row,n in zip(z,budgets.tolist()):
            actual=(full@row-l.spectrum(n)@row).norm()
            bound=l.tail_norms[n-min(2,l.c)]@row.abs()
            self.assertLessEqual(float(actual),float(bound)+1e-5)
            self.assertLessEqual(float(bound),float(.4*row.norm()*l.full_norm)+1e-5)
        l.progressive_tol=0.
        self.assertTrue(bool((l.route(z)==l.c).all()))
        l.progressive_tol=100.
        self.assertTrue(bool((l.route(z)==2).all()))

    def tiny(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        cfg=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                         tie_word_embeddings=True,bos_token_id=1,eos_token_id=2,pad_token_id=0)
        return LlamaForCausalLM(cfg)

    def test_persistent_equivalence(self):
        try:
            import transformers
        except ImportError:
            self.skipTest("Transformers absent")
        from aslm.v09 import Recipe09,convert09,pack09
        dense=self.tiny().eval();student=copy.deepcopy(dense)
        r=Recipe09(k=64,scope="all",codec="float32",backend="reference",activation_dtype="float32",persistent=True)
        convert09(student,r);pack09(student)
        ids=torch.tensor([[1,4,7,9,10]])
        with torch.no_grad():
            torch.testing.assert_close(dense(input_ids=ids).logits,student(input_ids=ids).logits,rtol=3e-4,atol=3e-5)
            a=dense.generate(input_ids=ids,max_new_tokens=3,do_sample=False)
            b=student.generate(input_ids=ids,max_new_tokens=3,do_sample=False)
            self.assertTrue(torch.equal(a,b))

    def test_matched_distill_and_native_scratch(self):
        try:
            import transformers
        except ImportError:
            self.skipTest("Transformers absent")
        from aslm.v09 import Recipe09,convert09,layers09,pack09
        from aslm.v09_train import train09,select_dense_parameters
        from aslm.v08 import calibrate
        teacher=self.tiny().eval();dense=copy.deepcopy(teacher);student=copy.deepcopy(teacher)
        r=Recipe09(k=32,backend="reference",activation_dtype="float32")
        batches=[torch.tensor([[1,4,7,9,10,12]])]
        select_dense_parameters(dense,r)
        moments=calibrate(teacher,r,batches);convert09(student,r,moments)
        starts=[m.values.detach().clone() for m in layers09(student)]
        a=train09(dense,batches,2,.001,teacher)
        b=train09(student,batches,2,.001,teacher)
        self.assertEqual(a["tokens"],b["tokens"])
        self.assertGreater(a["trainable_parameters"],b["trainable_parameters"])
        self.assertTrue(any(not torch.equal(p,m.values) for p,m in zip(starts,layers09(student))))
        native=self.tiny()
        convert09(native,Recipe09(k=32,scope="all",native=True,backend="reference",activation_dtype="float32"))
        before=native.get_input_embeddings().weight.detach().clone()
        t=train09(native,batches,2,.001,nested=True)
        self.assertTrue(t["trainable_parameters"]>b["trainable_parameters"])
        self.assertFalse(torch.equal(before,native.get_input_embeddings().weight))
        pack09(native)
        self.assertTrue(bool(torch.isfinite(native(input_ids=batches[0]).logits).all()))

    def test_gpu_fused_kernel(self):
        from aslm import gpu09
        if not torch.cuda.is_available() or not gpu09.available():
            self.skipTest("CUDA/Triton unavailable")
        from aslm.v09 import Recipe09,ColumnLinear
        for codec in ("float32","int8","bfloat16"):
            for tol in (None,100.,0.):
                r=Recipe09(k=40,codec=codec,backend="cuda",activation_dtype="float32" if codec=="float32" else "bfloat16",progressive_tol=tol)
                layer=ColumnLinear(torch.nn.Linear(40,56,bias=True).cuda(),r)
                layer.pack()
                x=torch.randn(2,3,40,device="cuda")
                actual=layer(x)
                self.assertFalse(layer._cache)
                layer.backend="reference"
                expected=layer(x)
                torch.testing.assert_close(actual,expected,rtol=3e-3,atol=2e-3)
                for cache in layer._cache.values():
                    self.assertTrue(cache.is_cuda)


if __name__=="__main__":
    unittest.main()
