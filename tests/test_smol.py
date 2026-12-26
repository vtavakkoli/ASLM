import unittest
from aslm.fast50 import cases, selected, correct, options_for
try:
    import torch
except ImportError:
    torch=None


class Fast50Tests(unittest.TestCase):
    def test_cases(self):
        self.assertEqual(len(cases()),50)
        self.assertEqual(len(set(x[0] for x in selected(5))),5)
        self.assertTrue(correct(" Paris. ","Paris"))
        self.assertFalse(correct("The answer is Paris","Paris"))
        for i,(category,question,answer) in enumerate(cases()):
            options,label=options_for(category,question,answer,i)
            self.assertEqual(len(set(options)),4)
            self.assertEqual(options[label],answer)


@unittest.skipIf(torch is None,"PyTorch not installed")
class SmolTests(unittest.TestCase):
    def test_full_rank(self):
        from aslm.smol import ConvertedLinear,Recipe
        torch.manual_seed(7)
        old=torch.nn.Linear(32,48,bias=True)
        x=torch.randn(2,7,32)
        new=ConvertedLinear(old,Recipe(tile=8,k=64,backend="gemm",quantize=False))
        torch.testing.assert_close(old(x),new(x),atol=2e-6,rtol=2e-5)
        new.backend="coo"
        torch.testing.assert_close(old(x),new(x),atol=2e-6,rtol=2e-5)
        self.assertAlmostEqual(new.original_energy,new.retained_energy,places=4)
        self.assertGreater(new.runtime_bytes()["expanded_cache_bytes"],0)

    def test_quantized_backend_agreement_and_selection(self):
        from aslm.smol import ConvertedLinear,Recipe,eligible
        old=torch.nn.Linear(32,48,bias=False)
        new=ConvertedLinear(old,Recipe(tile=8,k=32,backend="gemm"))
        x=torch.randn(2,3,32)
        dense=new(x)
        new.backend="csr"
        torch.testing.assert_close(dense,new(x),atol=2e-6,rtol=2e-5)
        self.assertLess(new.retained_energy,new.original_energy)
        self.assertTrue(eligible("model.layers.0.mlp.up_proj","mlp"))
        self.assertFalse(eligible("model.layers.0.self_attn.q_proj","mlp"))
        self.assertFalse(eligible("lm_head","all"))

    def test_llama_integration(self):
        try:
            from transformers import LlamaConfig,LlamaForCausalLM
        except ImportError:
            self.skipTest("Transformers not installed")
        from aslm.smol import Recipe,convert_model,storage_report
        torch.manual_seed(12)
        cfg=LlamaConfig(vocab_size=64,hidden_size=32,intermediate_size=64,
                         num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                         max_position_embeddings=64,pad_token_id=0,bos_token_id=1,eos_token_id=2)
        m=LlamaForCausalLM(cfg).eval()
        ids=torch.tensor([[1,4,7,9,10]])
        with torch.no_grad():
            before=m(input_ids=ids).logits
            convert_model(m,Recipe(k=64,scope="all",backend="gemm",quantize=False))
            after=m(input_ids=ids).logits
            torch.testing.assert_close(before,after,atol=2e-5,rtol=2e-4)
            self.assertEqual(storage_report(m)["converted_layers"],14)
            m.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=3)
