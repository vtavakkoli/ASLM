"""Scheduler-only tests; no PyTorch or GPU dependency."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from cpu_schedule_v11 import CorePool,discover_topology,parallel_cpu_stage,affinity_command
from summarize_v11 import protocol


class CPUParallelTests(unittest.TestCase):
    def test_eight_numa_nodes_and_smt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for node in range(8):
                p=root/"node"/f"node{node}";p.mkdir(parents=True)
                start=node*20;end=start+19
                (p/"cpulist").write_text(f"{start}-{end},{start+160}-{end+160}")
            for cpu in range(320):
                p=root/"cpu"/f"cpu{cpu}"/"topology";p.mkdir(parents=True)
                core=cpu%160;(p/"thread_siblings_list").write_text(f"{core},{core+160}")
            nodes=discover_topology(root,set(range(320)))
            self.assertEqual(len(nodes),8)
            self.assertEqual(sum(map(len,nodes.values())),160)
            self.assertTrue(all(len(v)==20 and all(c<160 for c in v) for v in nodes.values()))
            # A restricted allocation may expose only the other SMT sibling.
            restricted=discover_topology(root,{0,160,161,182,183})
            self.assertEqual(restricted,{0:(0,161),1:(182,183)})

    def test_mixed_thread_count_concurrency(self):
        nodes={i:tuple(range(i*20,i*20+20)) for i in range(8)}
        jobs={str(i):{"threads":(1,4,8,16)[i%4]} for i in range(56)}
        active={};finished=[];peak=[0];lock=threading.Lock()
        def execute(name,cores):
            with lock:
                self.assertEqual(len(cores),jobs[name]["threads"])
                self.assertEqual(len({c//20 for c in cores}),1)
                self.assertTrue(set(cores).isdisjoint(c for v in active.values() for c in v))
                active[name]=cores
                peak[0]=max(peak[0],len(active))
            time.sleep(.025)
            with lock:
                active.pop(name);finished.append(name)
        parallel_cpu_stage(jobs,jobs,nodes,16,execute)
        self.assertEqual(set(finished),set(jobs))
        self.assertGreater(peak[0],1)
        self.assertLessEqual(peak[0],16)

    def test_prefer_single_node_and_support_large_job(self):
        pool=CorePool({0:[0,1],1:[2,3]})
        a=pool.allocate(2);self.assertEqual(a,(0,1))
        b=pool.allocate(2);self.assertEqual(b,(2,3))
        self.assertIsNone(pool.allocate(1))
        pool.release(a);pool.release(b)
        self.assertEqual(len(pool.allocate(3)),3)

    @unittest.skipUnless(hasattr(os,"sched_getaffinity") and shutil.which("taskset"),"Linux taskset required")
    def test_child_affinity(self):
        core=min(os.sched_getaffinity(0))
        cmd=affinity_command([sys.executable,"-c","import json,os;print(json.dumps(sorted(os.sched_getaffinity(0))))"],[core])
        self.assertEqual(json.loads(subprocess.check_output(cmd,text=True)),[core])

    def test_parallel_protocol_not_paired_with_isolated(self):
        baseline={"model":"smol","actual_tokens":128,"train_protocol":{},"evaluation":{}}
        parallel={**baseline,"measurement_context":{"mode":"parallel-cpu-screen","workers":16}}
        self.assertNotEqual(protocol(baseline),protocol(parallel))
        self.assertNotEqual(protocol(parallel),protocol({**parallel,"measurement_context":{"mode":"parallel-cpu-screen","workers":8}}))


if __name__=="__main__":unittest.main()
