"""Offline harness/adapter integration on a tiny synthetic task."""
import json
import tempfile
from pathlib import Path
import unittest
import torch
try:
    import lm_eval
except ModuleNotFoundError as e:
    if e.name!="lm_eval":raise
    raise unittest.SkipTest("optional V0.13 harness not installed; dedicated CI installs it")
from lm_eval.tasks import TaskManager
from lm_eval import utils
from aslm.v13_quality import make_adapter,summarize_harness
from aslm.v13_protocol import active_leaves,digest
from aslm.v13_tasks import custom_specs,make_manager,load_tasks,resolve
from aslm.v11_delta import DeltaSpectralLM,DeltaConfig

class TinyTokenizer:
    eos_token_id=1;bos_token_id=2
    def encode(self,text,add_special_tokens=False):return [3+ord(c)%90 for c in text]
    def decode(self,ids,**kw):return "".join(chr(32+int(x)%90) for x in ids)

class HarnessTest(unittest.TestCase):
    def test_registered_tasks_and_templates(self):
        manager=make_manager()
        for name in ("MMLU-Pro","MMLU-Redux","C-Eval","SuperGPQA","IFEval","MMMLU"):
            self.assertTrue(resolve(name,manager),name)
        spec=custom_specs("SuperGPQA")[0]
        self.assertEqual(utils.apply_template(spec["doc_to_choice"],{"options":["a","b","c","d"]}),"['A', 'B', 'C', 'D']")
    def test_offline_evaluation(self):
        c=DeltaConfig(vocab_size=96,dim=32,layers=2,heads=2,kv_heads=1,head_dim=16,ff=64,
                      delta_rank=8,attention_every=2,chunk=4,k=32,direct_init=True,native_intermediates=True)
        m=DeltaSpectralLM(c).eval()
        adapter=make_adapter(m,TinyTokenizer(),"cpu",64,8)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=root/"data.jsonl"
            data.write_text("\n".join(json.dumps({"question":"A or B?","answer":i%2}) for i in range(4)))
            task={"task":"aslm_v13_tiny","dataset_path":"json","dataset_kwargs":{"data_files":{"test":str(data)}},
                  "test_split":"test","num_fewshot":0,"output_type":"multiple_choice","doc_to_text":"question",
                  "doc_to_choice":["A","B"],"doc_to_target":"answer","metric_list":[{"metric":"acc","aggregation":"mean","higher_is_better":True}]}
            (root/"task.yaml").write_text(json.dumps(task))
            (root/"empty.yaml").write_text(json.dumps({**task,"task":"aslm_v13_unselected"}))
            manager=TaskManager(include_path=d)
            leaves={"aslm_v13_tiny":{"indices":[1,3],"spec":"aslm_v13_tiny"},
                    "aslm_v13_unselected":{"indices":[],"spec":"aslm_v13_unselected"}}
            selection=active_leaves({"leaves":leaves,"selection_id":digest(leaves),"samples":2})
            tasks=load_tasks([v["spec"] for v in selection.values()],manager)
            self.assertEqual(set(tasks),{"aslm_v13_tiny"})
            result=lm_eval.simple_evaluate(model=adapter,tasks=list(tasks.values()),samples={"aslm_v13_tiny":[1,3]},
                            num_fewshot=0,task_manager=manager,bootstrap_iters=0,log_samples=True)
            metrics,leaves=summarize_harness(result,selection)
            self.assertIn("acc,none",metrics);self.assertEqual(set(leaves["aslm_v13_tiny"]["per_example"]),{"1:none","3:none"})
if __name__=="__main__":unittest.main()
