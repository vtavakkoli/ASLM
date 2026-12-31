"""Compare completed V17/V18 controls, refusing unmatched speed/quality claims."""
import argparse
import json
from pathlib import Path


def load(root):
    root=Path(root)
    result=json.loads((root/"results.json").read_text())
    train=json.loads((root/"training.json").read_text())
    s=result["models"]["student"]
    q=result.get("fast50",{}).get("benchmarks",{})
    r=s.get("routing",{})
    source=root/"shared-targets.json"
    if not source.exists():source=root/"targets.json"
    targets=json.loads(source.read_text())
    manifest_path=root/"student-fast50.json"
    manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest_id=manifest.get("manifest_id")
    return {"name":root.name,"architecture":result["architecture"],"config":result["config"],
            "parameters":s["parameters"],"identity":result["identity"],
            "train_windows":targets["windows"]["train"],"validation_windows":targets["windows"]["validation"],
            "target_identity":{k:targets[k] for k in ("topk","temperature","teacher","revision","seed")},
            "selected_step":train["selected_step"],"selected_exposures":train["selected_input_token_exposures"],
            "stage_steps":[x["steps"] for x in train["stages"]],
            "planned_steps":train["planned_steps"],"training_status":train["status"],
            "cache_passed":s["cache_audit"]["passed"],"repeat_stable":s.get("gpu",{}).get("repeat_stable",False),
            "tok_per_s":s.get("gpu",{}).get("tokens_per_second"),
            "ppl":s["lm"]["perplexity"],"token_accuracy":s["lm"]["token_accuracy"],
            "global_kv_bytes":r.get("actual_global_kv_bytes"),"total_cache_bytes":r.get("total_cache_bytes"),
            "extra_packed_bytes":r.get("additional_packed_weight_bytes"),
            "fast50_manifest_id":manifest_id,"fast50":{k:v["candidate"] for k,v in q.items()},
            "fast50_samples":{k:v["samples"] for k,v in q.items()}}


def compare(base,other):
    tests=base["identity"]==other["identity"]
    data=(base["train_windows"]==other["train_windows"] and base["validation_windows"]==other["validation_windows"]
          and base["target_identity"]==other["target_identity"])
    budget=(base["selected_step"]==other["selected_step"] and base["stage_steps"]==other["stage_steps"]
            and base["selected_exposures"]==other["selected_exposures"])
    same_fast50=bool(base["fast50_manifest_id"] and base["fast50_manifest_id"]==other["fast50_manifest_id"]
                     and base["fast50_samples"]==other["fast50_samples"] and base["fast50"] and other["fast50"])
    cache=base["cache_passed"] and other["cache_passed"] and base["repeat_stable"] and other["repeat_stable"]
    speed=(other["tok_per_s"]/base["tok_per_s"] if base["tok_per_s"] and other["tok_per_s"] else None)
    delta={k:other["fast50"][k]-v for k,v in base["fast50"].items() if k in other["fast50"]} if same_fast50 else {}
    pnl=other["ppl"]/base["ppl"]
    return {"baseline":base["name"],"variant":other["name"],"matched_eval":tests,"matched_train_data":data,
            "matched_training_budget":budget,"matched_fast50_manifest":same_fast50,"cache_and_repeats_pass":cache,
            "observed_speed_ratio":speed,"observed_ppl_ratio":pnl,
            "fast50_delta":delta,"global_kv_ratio":other["global_kv_bytes"]/base["global_kv_bytes"] if base["global_kv_bytes"] and other["global_kv_bytes"] else None,
            "quality_preserving_speed_screen_eligible":bool(tests and data and budget and same_fast50 and cache and speed is not None
                and speed>1 and pnl<=1.05 and delta and all(v>=-.04 for v in delta.values())),
            "interpretation":"observed figures only unless all matching and screening conditions pass; Fast50 is not equivalence proof"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("variants",nargs="+",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    base=load(a.baseline);others=[load(p) for p in a.variants]
    comparisons=[compare(base,o) for o in others]
    # Avoid duplicating large corpus fingerprints in the archive.
    models=[{k:v for k,v in m.items() if k not in ("train_windows","validation_windows","identity")} for m in [base]+others]
    report={"models":models,"comparisons":comparisons}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(comparisons,indent=2,allow_nan=False))


if __name__=="__main__":main()
