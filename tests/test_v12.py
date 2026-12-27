import unittest
from dataclasses import asdict
from aslm.v12_config import spec,counts

try:
    import torch
except ImportError:
    torch=None


class NativeSpecTests(unittest.TestCase):
    def test_exact_2b_geometry(self):
        c=spec("2b")
        n=counts(c)
        self.assertEqual(n["trainable_parameters"],2_002_785_840)
        self.assertEqual((n["delta_layers"],n["global_layers"]),(30,10))
        self.assertTrue(c.native_intermediates and c.direct_init)
        with self.assertRaises(ValueError):spec("2b",1000)


@unittest.skipIf(torch is None,"PyTorch unavailable")
class NativeModelTests(unittest.TestCase):
    def test_full_size_meta_parameter_audit(self):
        from aslm.v11_delta import DeltaSpectralLM,DeltaConfig
        with torch.device("meta"):
            model=DeltaSpectralLM(DeltaConfig(**asdict(spec("2b"))))
        self.assertEqual(sum(p.numel() for p in model.parameters()),2_002_785_840)

    def test_native_model_count_and_cache(self):
        from aslm.v11_delta import DeltaConfig,DeltaSpectralLM,FixedDeltaProjection
        from aslm.v10 import count,freeze10
        torch.manual_seed(42);torch.set_num_threads(2)
        c=spec("tiny",512)
        model=DeltaSpectralLM(DeltaConfig(**asdict(c)))
        self.assertEqual(count(model),counts(c)["trainable_parameters"])
        layers=[m for m in model.modules() if isinstance(m,FixedDeltaProjection)]
        self.assertTrue(layers)
        self.assertTrue(all(m.input_spectral and m.output_spectral for m in layers))
        model.activation_checkpointing=True
        ids=torch.randint(5,512,(1,12));out=model(ids).logits
        out.float().square().mean().backward()
        self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters()))
        model.eval()
        with torch.inference_mode():
            full=model(ids).logits;cache=None;rows=[]
            for i in range(ids.shape[-1]):
                o=model(ids[:,i:i+1],use_cache=True,past_key_values=cache)
                cache=o.past_key_values;rows.append(o.logits)
            torch.testing.assert_close(full,torch.cat(rows,1),rtol=1e-3,atol=2e-4)
            freeze10(model,torch.float32)
            torch.testing.assert_close(full,model(ids).logits,rtol=1e-3,atol=2e-4)


if __name__=="__main__":unittest.main()
