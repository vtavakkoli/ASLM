import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from aslm.v19_config import make_spec,TEACHER_PARAMETERS,BUDGET,REVISION
from aslm.v18_config import spectral_counts
from aslm.v18_model import GlobalSpectralLM
from aslm.v17_kd import teacher_groups
from aslm.v17_model import relations,tap_indices
from aslm.v16_colab import window_key
from aslm.v19_campaign import train,stage_steps


class LargeStudentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_exact_budget_on_meta(self):
        c=make_spec()
        self.assertEqual(spectral_counts(c)["trainable_parameters"],1786978176)
        self.assertLessEqual(spectral_counts(c)["trainable_parameters"],BUDGET)
        self.assertEqual((c.layers,c.dim,c.embedding_rank,c.ff),(32,3072,768,8576))
        with torch.device("meta"):m=GlobalSpectralLM(c)
        self.assertEqual(sum(p.numel() for p in m.parameters()),1786978176)
        self.assertEqual(len(m.blocks),32)
        self.assertEqual(len(tap_indices(32)),6)

    def test_causal_and_cached(self):
        torch.manual_seed(9);c=make_spec(97,tiny=True);m=GlobalSpectralLM(c).eval()
        x=torch.randint(0,97,(1,12))
        with torch.no_grad():
            full=m(x).logits
            a=m(x[:,:8],use_cache=True)
            b=m(x[:,8:],use_cache=True,past_key_values=a.past_key_values)
            torch.testing.assert_close(torch.cat([a.logits,b.logits],1),full,atol=3e-5,rtol=5e-4)

    def test_stage_steps_and_training_save(self):
        self.assertEqual(stage_steps(3),(1,1,1))
        self.assertEqual(sum(stage_steps(4883)),4883)
        torch.manual_seed(11);c=make_spec(97,tiny=True)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/"targets").mkdir()
            windows={key:[torch.randint(0,97,(1,13))] for key in ("train","validation","test")}
            meta={"windows":{k:[window_key(w) for w in rows] for k,rows in windows.items()}}
            torch.save(torch.randn(97,16)*.02,root/"embedding-init.pt")
            ids,logp=teacher_groups(torch.randn(1,4,97),8,2.)
            torch.save({"window":meta["windows"]["train"][0],"ids":ids,"logp":logp,
                        "relations":relations(torch.randn(1,4,4,64)).bfloat16()},root/"targets/0000000.pt")
            a=SimpleNamespace(output=root,context=12,keep=4,topk=8,temperature=2.,seed=11,
                train_windows=1,validation_windows=1,test_windows=1,train_corpus="wikitext103",
                global_rank=8,no_rope=False,fixed_support=False,accumulation=1,tokens=36,
                smoke=True,max_train_minutes=0,log_every=1)
            with patch("aslm.v19_campaign.load_data",return_value=(root,meta,windows,c)):
                train(a,0,1,torch.device("cpu"),tiny=True)
            report=json.loads((root/"training.json").read_text())
            self.assertEqual(report["status"],"completed");self.assertEqual(report["steps"],3)
            self.assertEqual(report["input_token_exposures"],36)
            payload=torch.load(root/"student.pt",weights_only=True)
            self.assertEqual(payload["revision"],REVISION)
            self.assertEqual(payload["state"]["embed.weight"].dtype,torch.bfloat16)
            self.assertTrue(all(v.dtype==torch.float32 for k,v in payload["state"].items() if "frequency_scores" in k))
            restored=GlobalSpectralLM(c);restored.load_state_dict(payload["state"])


if __name__=="__main__":unittest.main()
