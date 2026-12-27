"""NUMA-aware CPU screening. One logical CPU per physical core.

Affinity is applied before the child imports PyTorch, using taskset.
This is not a machine reservation or a strict NUMA memory binding.
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import os
import shutil


def parse_cpulist(value):
    out=set()
    for part in value.strip().split(","):
        if not part:continue
        ends=part.split("-")
        out.update(range(int(ends[0]),int(ends[-1])+1))
    return out


def discover_topology(sysfs=Path("/sys/devices/system"),allowed=None):
    """Return one allowed logical representative per physical core by node."""
    if allowed is None:
        if not hasattr(os,"sched_getaffinity"):raise RuntimeError("CPU screening requires Linux affinity")
        allowed=os.sched_getaffinity(0)
    allowed=set(allowed)
    if not allowed:raise RuntimeError("empty CPU affinity")
    sysfs=Path(sysfs)
    nodes={}
    for path in sorted((sysfs/"node").glob("node[0-9]*")):
        cpulist=path/"cpulist"
        if cpulist.is_file():nodes[int(path.name[4:])]=parse_cpulist(cpulist.read_text())&allowed
    if not nodes:nodes={0:allowed}
    result={};seen=set()
    for node,cpus in sorted(nodes.items()):
        selected=[]
        for cpu in sorted(cpus):
            siblings=sysfs/"cpu"/f"cpu{cpu}"/"topology"/"thread_siblings_list"
            if not siblings.is_file():raise RuntimeError(f"cannot identify physical core for CPU {cpu}")
            group=frozenset(parse_cpulist(siblings.read_text())|{cpu})
            if group not in seen:
                selected.append(cpu);seen.add(group)
        if selected:result[node]=tuple(selected)
    if not result:raise RuntimeError("no available physical cores")
    return result


class CorePool:
    def __init__(self,nodes):
        self.nodes={int(k):tuple(sorted(v)) for k,v in nodes.items() if v}
        all_cores=[cpu for group in self.nodes.values() for cpu in group]
        if not all_cores or len(all_cores)!=len(set(all_cores)):
            raise ValueError("CPU topology must have nonoverlapping physical cores")
        self.used=set()

    def allocate(self,n):
        if not 0<n<=sum(map(len,self.nodes.values())):raise ValueError("invalid physical core budget")
        free={k:[c for c in v if c not in self.used] for k,v in self.nodes.items()}
        order=sorted(free,key=lambda k:((len(self.nodes[k])-len(free[k]))/len(self.nodes[k]),k))
        # Prefer single NUMA node; never split a job that can fit within
        # one node just because other jobs are temporarily using those cores.
        fits=[k for k in order if len(free[k])>=n]
        if fits:cores=tuple(free[fits[0]][:n])
        elif n>max(map(len,self.nodes.values())) and sum(map(len,free.values()))>=n:
            cores=tuple(c for k in order for c in free[k])[:n]
        else:return None
        self.used.update(cores)
        return cores

    def release(self,cores):
        self.used.difference_update(cores)


def parallel_cpu_stage(names,jobs,nodes,workers,execute):
    """Schedule disjoint physical cores, releasing slots only after exit."""
    pool=CorePool(nodes)
    pending=list(names);running={}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while pending or running:
            for name in pending[:]:
                if len(running)>=workers:break
                cores=pool.allocate(jobs[name]["threads"])
                if cores is None:continue
                pending.remove(name)
                future=executor.submit(execute,name,cores)
                running[future]=cores
            if not running:
                if pending:raise RuntimeError("CPU scheduler could not place pending job")
                break
            done,_=wait(running,return_when=FIRST_COMPLETED)
            for future in done:
                pool.release(running.pop(future))
                future.result()


def affinity_command(command,cores):
    taskset=shutil.which("taskset")
    if taskset is None:raise RuntimeError("parallel CPU screening requires taskset")
    return [taskset,"-c",",".join(map(str,cores)),*command]
