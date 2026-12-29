"""Version-pinned lm-evaluation-harness task selections and shared sample manifest."""
import importlib.metadata
import tempfile
import json
from pathlib import Path
from .v13_protocol import CATALOG,CORE,HARNESS_VERSION,balanced_samples,digest,write_json

LANGUAGES=("AR_XY","BN_BD","DE_DE","ES_LA","FR_FR","HI_IN","ID_ID","IT_IT",
           "JA_JP","KO_KR","PT_BR","SW_KE","YO_NG","ZH_CN")


REDUX_SUBJECTS=tuple("""abstract_algebra anatomy astronomy business_ethics clinical_knowledge
college_biology college_chemistry college_computer_science college_mathematics college_medicine college_physics
computer_security conceptual_physics econometrics electrical_engineering elementary_mathematics formal_logic global_facts
high_school_biology high_school_chemistry high_school_computer_science high_school_european_history high_school_geography
high_school_government_and_politics high_school_macroeconomics high_school_mathematics high_school_microeconomics
high_school_physics high_school_psychology high_school_statistics high_school_us_history high_school_world_history
human_aging human_sexuality international_law jurisprudence logical_fallacies machine_learning management marketing
medical_genetics miscellaneous moral_disputes moral_scenarios nutrition philosophy prehistory professional_accounting
professional_law professional_medicine professional_psychology public_relations security_studies sociology
us_foreign_policy virology world_religions""".split())


def check_harness():
    version=importlib.metadata.version("lm_eval")
    if version!=HARNESS_VERSION:
        raise RuntimeError(f"V0.13 requires lm_eval=={HARNESS_VERSION}; found {version}")
    return version


def custom_specs(name):
    """Public benchmark datasets, explicit zero-shot letter-likelihood protocol."""
    common={"output_type":"multiple_choice","num_fewshot":0,
            "metric_list":[{"metric":"acc","aggregation":"mean","higher_is_better":True}],
            "metadata":{"version":1.0}}
    if name=="SuperGPQA":
        return [{**common,"task":"aslm_supergpqa_mc","dataset_path":"m-a-p/SuperGPQA",
                 "test_split":"train",
                 "doc_to_text":"{{question}}\n{% for option in options %}{{'ABCDEFGHIJ'[loop.index0]}}. {{option}}\n{% endfor %}Answer:",
                 "doc_to_choice":"{{ ['A','B','C','D','E','F','G','H','I','J'][:options|length] }}",
                 "doc_to_target":"answer_letter"}]
    if name=="MMLU-Redux":
        # Explicit fallback: only items annotated 'ok' in Redux 2.0, using
        # the published filtered dataset. Do not score disputed original labels.
        return [{**common,"task":"aslm_redux_ok_"+subject,
                 "dataset_path":"fxmarty/mmlu-redux-2.0-ok","dataset_name":subject,
                 "test_split":"test",
                 "doc_to_text":"{{question}}\n{% for choice in choices %}{{'ABCD'[loop.index0]}}. {{choice}}\n{% endfor %}Answer:",
                 "doc_to_choice":["A","B","C","D"],"doc_to_target":"answer"} for subject in REDUX_SUBJECTS]
    if name=="MMMLU":
        return [{**common,"task":"aslm_mmmlu_"+lang.lower(),
                 "dataset_path":"openai/MMMLU","dataset_name":lang,"test_split":"test",
                 "doc_to_text":"{{Question}}\nA. {{A}}\nB. {{B}}\nC. {{C}}\nD. {{D}}\nAnswer:",
                 "doc_to_choice":["A","B","C","D"],"doc_to_target":"Answer"}
                for lang in LANGUAGES]
    return []


def make_manager():
    from lm_eval.tasks import TaskManager
    # Register custom tasks through include_path so the harness knows their
    # names, including when simple_evaluate receives preloaded Task objects.
    temp=tempfile.TemporaryDirectory(prefix="aslm-v13-tasks-")
    for name in ("SuperGPQA","MMMLU","MMLU-Redux"):
        for spec in custom_specs(name):
            (Path(temp.name)/(spec["task"]+".yaml")).write_text(json.dumps(spec))
    manager=TaskManager(include_path=temp.name)
    manager._aslm_temp_directory=temp
    return manager


def resolve(name,manager):
    if name in ("SuperGPQA","MMMLU"):return [s["task"] for s in custom_specs(name)]
    for task in CATALOG[name]:
        if task in manager.all_tasks:return [task]
    if name=="MMLU-Redux":return [s["task"] for s in custom_specs(name)]
    raise ValueError(f"No vetted harness task installed for {name}; candidates={CATALOG[name]}")


def flatten(tree):
    return {k:v for k,v in _leaves(tree)}


def _leaves(tree):
    for k,v in tree.items():
        if isinstance(v,dict):yield from _leaves(v)
        elif v is not None:
            name=v.config.task
            yield name,v


def load_tasks(specs,manager):
    from lm_eval.tasks import get_task_dict
    tasks=flatten(get_task_dict(specs,task_manager=manager))
    if not tasks:raise RuntimeError("no tasks loaded")
    return tasks


def doc_hash(task,indices):
    docs=task.eval_docs
    return digest([docs[i] for i in indices])


def make_manifest(names,limit,seed,output,exclude_manifest=None,*,allow_partial_limit=False):
    from lm_eval.tasks import TaskManager
    manager=make_manager();version=check_harness()
    results={"format":"aslm-fast-standard-v1","harness":version,
             "limit_per_benchmark":limit,"seed":seed,"benchmarks":{}}
    excluded=None
    if exclude_manifest:
        excluded=json.loads(Path(exclude_manifest).read_text());validate_manifest(excluded)
        if set(names)!=set(excluded["benchmarks"]):raise ValueError("confirmation benchmark coverage must match")
        results["excluded_manifest_id"]=excluded["manifest_id"]
    for name in names:
        print(f"Preparing {name}",flush=True)
        try:
            specs=resolve(name,manager);tasks=load_tasks(specs,manager)
            supported={k:t for k,t in tasks.items() if t.OUTPUT_TYPE in ("multiple_choice","loglikelihood","generate_until")}
            if not supported or len(supported)!=len(tasks):raise ValueError("unsupported task output type")
            # Refuse tasks requiring unsafe code / external agent execution.
            if any(getattr(t,"UNSAFE_CODE",False) or t.get_config("unsafe_code") for t in tasks.values()):raise ValueError("unsafe task not enabled")
            exclude={}
            if excluded:
                old=excluded["benchmarks"][name]
                if old["status"]!="ready":raise ValueError("first screen lacks benchmark samples")
                for k,info in old["leaves"].items():
                    if k not in tasks or doc_hash(tasks[k],info["indices"])!=info["doc_sha256"]:
                        raise ValueError(f"first-screen data changed: {k}")
                    exclude[k]=info["indices"]
            selection=balanced_samples({k:len(t.eval_docs) for k,t in tasks.items()},limit,
                                       int(digest([seed,name])[:16],16),exclude)
            if not selection or (not allow_partial_limit and sum(map(len,selection.values()))!=limit):raise ValueError("insufficient distinct evaluation examples for requested limit")
            customs={s["task"]:s for s in specs if isinstance(s,dict)}
            leaves={k:{"spec":customs.get(k,k),"indices":idx,"doc_sha256":doc_hash(tasks[k],idx)}
                    for k,idx in selection.items()}
            row={"status":"ready","samples":sum(map(len,selection.values())),
                 "task_source":[str(t.get_config("dataset_path")) for t in (tasks[k] for k in selection)][:1],
                 "leaves":leaves,"selection_id":digest(leaves)}
            print(f"{name}: {row['samples']} examples across {len(leaves)} selected tasks ({len(tasks)} available)",flush=True)
        except Exception as exc:
            row={"status":"unavailable","error":f"{type(exc).__name__}: {exc}"[:700]}
            print(f"{name}: {row['error']}",flush=True)
        results["benchmarks"][name]=row
        write_json(output,results)
    results["manifest_id"]=digest(results);write_json(output,results)
    return results


def validate_manifest(m):
    if m.get("harness")!=HARNESS_VERSION or m.get("manifest_id")!=digest({k:v for k,v in m.items() if k!="manifest_id"}):
        raise ValueError("manifest version or digest mismatch")
    if not any(r.get("status")=="ready" for r in m["benchmarks"].values()):
        raise RuntimeError("no available benchmark samples; check dependency/data access")
