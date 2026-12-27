import copy
import unittest
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"PyTorch not installed")
class V10Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(2)

    def test_learned_support_and_frozen_compact(self):
        from aslm.v10 import CompactLinear,Recipe10
        x=torch.randn(2,5,32)
        d=torch.nn.Linear(32,48)
        l=CompactLinear(d,Recipe10(32,"mlp",True,False))
        l(x).square().mean().backward()
        self.assertGreater(float(l.weight.grad.abs().sum()),0)
        self.assertGreater(float(l.scores.grad.abs().sum()),0)
        self.assertEqual(tuple(l.weight.shape),(48,16))
        y=l.eval()(x).detach()
        l.freeze()
        torch.testing.assert_close(y,l(x),rtol=1e-4,atol=1e-6)
        self.assertFalse(hasattr(l,"weight"))
        l.set_tier(2)
        low=l(x)
        self.assertEqual(low.shape,y.shape)
        self.assertEqual(tuple(l.prepare()[1].shape),(48,8))
        l.set_tier(4)
        torch.testing.assert_close(y,l(x),rtol=1e-4,atol=1e-6)

    def test_full_rank_dense_equivalence(self):
        from aslm.v10 import CompactLinear,Recipe10
        d=torch.nn.Linear(32,48)
        l=CompactLinear(d,Recipe10(64,"mlp",False,False),from_dense=True).eval()
        x=torch.randn(5,32)
        torch.testing.assert_close(d(x),l(x),rtol=1e-4,atol=1e-5)
        l.freeze()
        torch.testing.assert_close(d(x),l(x),rtol=1e-4,atol=1e-5)

    def tiny(self,family):
        from aslm.v10 import model_from_config
        if family=="smol":
            from transformers import LlamaConfig
            c=LlamaConfig(vocab_size=64,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                         num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=128,
                         tie_word_embeddings=True,bos_token_id=1,eos_token_id=2,pad_token_id=0)
        else:
            try:from transformers import Qwen3_5TextConfig
            except ImportError:self.skipTest("Qwen3.5 requires recent Transformers")
            c=Qwen3_5TextConfig(vocab_size=64,hidden_size=64,intermediate_size=128,num_hidden_layers=2,
                               num_attention_heads=4,num_key_value_heads=2,head_dim=16,
                               layer_types=["linear_attention","full_attention"],
                               linear_num_key_heads=2,linear_num_value_heads=2,
                               linear_key_head_dim=16,linear_value_head_dim=16,linear_conv_kernel_dim=4,
                               max_position_embeddings=128,tie_word_embeddings=True,
                               rope_parameters={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":.25},
                               bos_token_id=1,eos_token_id=2,pad_token_id=0)
        return model_from_config(c)

    def test_native_model_training_and_cached_decode(self):
        from aslm.v10 import convert10,recipe_for,dense_match,count,model_from_config,freeze10,layers10
        from aslm.v10_train import train
        for family in ("smol","qwen"):
            with self.subTest(family=family):
                model=self.tiny(family)
                r=recipe_for(family,32)
                cfg,target=dense_match(model,r)
                control=model_from_config(cfg)
                self.assertLess(abs(count(control)-target)/target,.05)
                convert10(model,r)
                self.assertEqual(count(model),target)
                data=torch.randint(3,64,(8,9),dtype=torch.int32)
                rows=[]
                train(model,data,19,8,2,"cpu","float32",.001,lambda row,save: rows.append((row,save)),[9,19])
                self.assertEqual([x["tokens"] for x,save in rows if save],[9,19])
                self.assertTrue(all(m.scores.grad is not None for m in layers10(model)))
                ids=torch.tensor([[1,4,7,9,10]])
                with torch.inference_mode():
                    a=model(input_ids=ids,use_cache=False).logits
                    generated=model.generate(ids,max_new_tokens=2,min_new_tokens=2,do_sample=False)
                    freeze10(model,torch.float32)
                    b=model(input_ids=ids,use_cache=False).logits
                    torch.testing.assert_close(a,b,rtol=3e-4,atol=3e-5)
                    g=model.generate(ids,max_new_tokens=2,min_new_tokens=2,do_sample=False)
                    self.assertTrue(torch.equal(g,generated))

    def test_controller_validation_and_fallback(self):
        from aslm.v10 import convert10,freeze10,recipe_for
        from aslm.v10_controller import fit_controller,Controller
        m=self.tiny("smol")
        convert10(m,recipe_for("smol",32))
        freeze10(m,torch.float32)
        w=torch.randint(3,64,(8,9),dtype=torch.int32)
        state=fit_controller(m,w,"cpu")
        self.assertEqual(state["validation_windows"],2)
        self.assertFalse(state["enabled"] and state["validation_false_low"]>0)
        state["enabled"]=False
        self.assertEqual(Controller(state,"cpu").choose(m,w[0:1].long()),1.)

    def test_disjoint_data_and_digest(self):
        from aslm.v10_data import packed_windows,digest
        class Tokenizer:
            eos_token_id=0
            def __call__(self,batch,**kw):
                return {"input_ids":[[ord(c) for c in s] for s in batch]}
        t=Tokenizer()
        a=packed_windows(t,"synthetic","test",4,16,42)
        b=packed_windows(t,"synthetic","test",2,16,42,skip=2)
        self.assertTrue(torch.equal(a[2:],b))
        c=packed_windows(t,"synthetic","train",2,16,42)
        self.assertNotEqual(digest(c),digest(a[:2]))


if __name__=="__main__":
    unittest.main()
