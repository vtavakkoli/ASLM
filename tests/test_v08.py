import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch not installed")
class V08Tests(unittest.TestCase):
    def test_activation_selection_and_budget(self):
        from aslm.v08 import score_tiles,allocate_budgets
        s=torch.ones(1,1,64)
        moment=torch.tensor([[1.,10.,1.,1.,1.,1.,1.,1.]])
        score=score_tiles(s,moment,8)
        self.assertEqual(score[0,0,1].item(),10.)
        self.assertEqual(score[0,0,9].item(),10.)
        curves={"a":[float(i)*4 for i in range(64)],"b":[float(i) for i in range(64)]}
        plan=allocate_budgets(curves,{"a":1,"b":1},32,16)
        self.assertLessEqual(sum(plan.values()),64)
        self.assertGreater(plan["a"],plan["b"])

    def test_pack_and_gradient(self):
        from aslm.v08 import TileLinear,Recipe08
        torch.manual_seed(7)
        old=torch.nn.Linear(32,48,bias=True)
        r=Recipe08(k=56,backend="gemm")
        layer=TileLinear(old,r.k,r,torch.ones(4,8))
        x=torch.randn(2,5,32)
        y=layer(x)
        y.square().mean().backward()
        self.assertGreater(layer.values.grad.abs().sum().item(),0)
        layer.pack()
        torch.testing.assert_close(y.detach(),layer(x),atol=2e-6,rtol=2e-5)
        self.assertEqual(layer.indices.dtype,torch.uint8)
        self.assertTrue(bool((layer.offsets[...,0]==0).all()))
        self.assertTrue(bool((layer.offsets[...,-1]==56).all()))
        if torch.cuda.is_available():
            from aslm import gpu
            if gpu.available():
                layer=layer.cuda();x=x.cuda()
                expected=layer(x)
                layer.backend="tile";layer._cache=None
                torch.testing.assert_close(layer(x),expected,atol=3e-5,rtol=2e-4)
                self.assertIsNone(layer._cache)

    def tiny(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        cfg=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                         pad_token_id=0,bos_token_id=1,eos_token_id=2,tie_word_embeddings=True)
        return LlamaForCausalLM(cfg).eval()

    def test_persistent_fullrank(self):
        try:
            import transformers
        except ImportError:
            self.skipTest("Transformers not installed")
        import copy
        from aslm.v08 import Recipe08,convert,make_plan,pack_all,storage08
        torch.manual_seed(12)
        teacher=self.tiny();student=copy.deepcopy(teacher)
        ids=torch.tensor([[1,4,7,9,10]])
        r=Recipe08(k=64,scope="all",persistent=True,selection="magnitude",quantize=False,backend="gemm")
        plan=make_plan(teacher,r,{})
        convert(student,r,plan)
        pack_all(student)
        with torch.no_grad():
            a=teacher(input_ids=ids).logits;b=student(input_ids=ids).logits
            torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-4)
            x=teacher.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=3)
            y=student.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=3)
            self.assertTrue(torch.equal(x,y))
        self.assertEqual(storage08(student)["layers"],14)

    def test_distillation_activation_persistent(self):
        try:
            import transformers
        except ImportError:
            self.skipTest("Transformers not installed")
        import copy
        from aslm.v08 import Recipe08,calibrate,make_plan,convert,pack_all,layers08
        from aslm.v08_train import distill
        torch.manual_seed(13)
        teacher=self.tiny();student=copy.deepcopy(teacher)
        r=Recipe08(k=48,scope="all",persistent=True,adaptive=True,backend="gemm")
        inputs=[torch.tensor([[1,4,7,9,10,12]])]
        moments=calibrate(teacher,r,inputs)
        plan=make_plan(teacher,r,moments)
        convert(student,r,plan,moments)
        old=layers08(student)[0].values.detach().clone()
        history=distill(teacher,student,inputs,2,persistent=True)
        self.assertEqual(len(history),2)
        self.assertTrue(torch.isfinite(torch.tensor(history[-1]["loss"])))
        self.assertFalse(torch.equal(old,layers08(student)[0].values))
        pack_all(student)
        self.assertTrue(torch.isfinite(student(input_ids=inputs[0]).logits).all())


if __name__=="__main__":
    unittest.main()
