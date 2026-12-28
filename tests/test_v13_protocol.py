import copy
import unittest
from aslm.v13_protocol import balanced_samples,digest,weighted_metrics,quality_gate,CORE,HARNESS_VERSION,active_leaves,retained_quality_rows
from aslm.v13_tasks import custom_specs,validate_manifest,REDUX_SUBJECTS
from aslm.v13_speed import accept_speed

class ProtocolTest(unittest.TestCase):
    def test_selection(self):
        sizes={"a":80,"b":2,"c":45,"d":0}
        res=balanced_samples(sizes,50,42)
        self.assertEqual(sum(map(len,res.values())),50)
        self.assertEqual(res,balanced_samples(sizes,50,42))
        self.assertNotEqual(res,balanced_samples(sizes,50,43))
        other=balanced_samples(sizes,50,43,excluded=res)
        self.assertEqual(sum(map(len,other.values())),50)
        self.assertTrue(all(not set(idx).intersection(res.get(k,())) for k,idx in other.items()))
        self.assertEqual(len(res["b"]),2)
        for k,idx in res.items():self.assertEqual(len(idx),len(set(idx)));self.assertLess(max(idx),sizes[k])
        self.assertEqual(sum(map(len,balanced_samples({"a":1},50,42).values())),1)
    def test_more_tasks_than_samples(self):
        for task_count in (52,57):
            sizes={f"subject_{i}":100 for i in range(task_count)}
            result=balanced_samples(sizes,50,2027)
            self.assertEqual(len(result),50)
            self.assertTrue(all(len(idx)==1 for idx in result.values()))
            self.assertEqual(sum(map(len,result.values())),50)
    def test_legacy_empty_leaves_and_resume(self):
        leaves={"selected":{"indices":[3],"doc_sha256":"a","spec":"selected"},
                "unselected":{"indices":[],"doc_sha256":digest([]),"spec":"unselected"}}
        row={"status":"ready","samples":1,"selection_id":digest(leaves),"leaves":leaves}
        original=copy.deepcopy(row)
        self.assertEqual(set(active_leaves(row)),{"selected"})
        self.assertEqual(row,original)
        manifest={"benchmarks":{"valid":row,"failed":row}}
        report={"model":"native","native":True,"checkpoint_id":"c","manifest_id":"m",
                "protocol":{"dtype":"bfloat16"},"engine":"reference","gpu":{"name":"A30"}}
        previous=copy.deepcopy(report)
        previous["benchmarks"]={"valid":{"status":"completed","samples":1,"sample_id":row["selection_id"],
              "metrics":{"acc,none":1.0},"leaf_metrics":{"selected":{"samples":1,"per_example":{"3:none":{"acc":1}}}}},
              "failed":{"status":"failed"}}
        self.assertEqual(set(retained_quality_rows(previous,report,manifest)),{"valid"})
        wrong=copy.deepcopy(previous);wrong["checkpoint_id"]="other"
        with self.assertRaises(ValueError):retained_quality_rows(wrong,report,manifest)
        wrong=copy.deepcopy(previous);wrong["benchmarks"]["valid"]["leaf_metrics"]["selected"]["per_example"]={"4:none":{"acc":1}}
        self.assertFalse(retained_quality_rows(wrong,report,manifest))
        wrong=copy.deepcopy(row);wrong["samples"]=2
        with self.assertRaises(ValueError):active_leaves(wrong)
        wrong=copy.deepcopy(row);wrong["leaves"]["selected"]["indices"]=[7]
        with self.assertRaises(ValueError):active_leaves(wrong)
    def test_manifest(self):
        m={"harness":HARNESS_VERSION,"benchmarks":{"MMLU-Pro":{"status":"ready","samples":1}}}
        m["manifest_id"]=digest(m);validate_manifest(m)
        m["benchmarks"]["MMLU-Pro"]["samples"]=2
        with self.assertRaises(ValueError):validate_manifest(m)
    def test_metrics_and_specs(self):
        self.assertEqual(weighted_metrics([(2,{"acc":.5}),(3,{"acc":1.})]),{"acc":.8})
        self.assertEqual(len(CORE),6);self.assertEqual(len(REDUX_SUBJECTS),57)
        self.assertEqual(len(custom_specs("MMMLU")),14);self.assertEqual(len(custom_specs("MMLU-Redux")),57)
        self.assertEqual(custom_specs("SuperGPQA")[0]["doc_to_target"],"answer_letter")
    def test_quality_gate(self):
        r={"status":"completed","checkpoint_id":"c","manifest_id":"m","protocol":{"dtype":"bfloat16"},
           "benchmarks":{"MMLU-Pro":{"status":"completed","samples":2,"sample_id":"s","metrics":{"acc,none":.5},
            "truncated_requests":0,"leaf_metrics":{"task":{"per_example":{"0:none":{"acc":1},"1:none":{"acc":0}}}}}}}
        self.assertTrue(quality_gate(r,copy.deepcopy(r))["passed"])
        c=copy.deepcopy(r);c["benchmarks"]["MMLU-Pro"]["leaf_metrics"]["task"]["per_example"]={"0:none":{"acc":0},"1:none":{"acc":1}}
        self.assertFalse(quality_gate(r,c)["passed"])
        c=copy.deepcopy(r);c["manifest_id"]="bad";self.assertFalse(quality_gate(r,c)["passed"])
        c=copy.deepcopy(r);c["benchmarks"]["MMLU-Pro"]["truncated_requests"]=1;self.assertFalse(quality_gate(r,c)["passed"])
        c=copy.deepcopy(r);c["status"]="partial";self.assertFalse(quality_gate(r,c)["passed"])
    def test_speed_gate(self):
        r={"engine":"reference","checkpoint_id":"c","manifest_id":"m","protocol":{},"gpu":{},"stable":True,
           "decode_sha256":"a","repeats":3,"tokens_per_second":10}
        c={**r,"engine":"packed","tokens_per_second":20}
        self.assertTrue(accept_speed(r,c,{"reasons":[]})["eligible_for_confirmation"])
        c["decode_sha256"]="b";self.assertFalse(accept_speed(r,c,{"reasons":[]})["passed"])
if __name__=="__main__":unittest.main()
