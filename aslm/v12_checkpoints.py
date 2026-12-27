"""Transactional checkpoints and bounded retention for native ASLM training.

Only ASLM-owned checkpoint directories are modified. A replacement must
be committed before an older checkpoint's optimizer/weights are removed.
Metadata and tokenizer files are retained for the research audit trail.
"""
import errno
import json
from pathlib import Path
import re
import shutil
import time
import warnings


CHECKPOINT=re.compile(r"checkpoint-([0-9]+)")
INCOMPLETE=re.compile(r"checkpoint-([0-9]+)\.incomplete")
MARKER=".aslm-incomplete"


def _write(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False))
    temp.replace(path)


def _token(path,pattern=CHECKPOINT):
    m=pattern.fullmatch(path.name)
    return int(m.group(1)) if m else None


def _safe_dir(path):
    return not path.is_symlink() and path.is_dir()


def complete(path,staged=False):
    """Check committed file layout, not a proof of tensor numerical integrity."""
    path=Path(path);number=_token(path,INCOMPLETE if staged else CHECKPOINT)
    shards=path/"shards"
    if number is None or not _safe_dir(path) or not _safe_dir(shards):
        return None
    try:
        meta=json.loads((path/"metadata.json").read_text())
        if (meta["status"]!="checkpoint" or meta["actual_tokens"]!=number or
            not isinstance(meta.get("settings"),dict) or
            meta.get("architecture")!="delta-spectral-hybrid" or
            not (shards/".metadata").is_file() or
            not (path/"tokenizer"/"tokenizer.json").is_file()):
            return None
        files=list(shards.glob("*.distcp"))
        if not files or any(f.is_symlink() or not f.is_file() or f.stat().st_size==0 for f in files):
            return None
        return meta
    except (OSError,ValueError,TypeError,KeyError):
        return None


def begin(root,tokens):
    root=Path(root)
    if not _safe_dir(root) or not isinstance(tokens,int) or tokens<1:
        raise ValueError("invalid checkpoint root/token cursor")
    stage=root/f"checkpoint-{tokens}.incomplete"
    target=root/f"checkpoint-{tokens}"
    if target.exists() or target.is_symlink():raise FileExistsError(target)
    stage.mkdir(exist_ok=False)
    (stage/MARKER).write_text("ASLM native checkpoint staging\n")
    return stage


def commit(stage):
    stage=Path(stage);number=_token(stage,INCOMPLETE)
    if number is None or not (stage/MARKER).is_file() or complete(stage,staged=True) is None:
        raise RuntimeError("staged checkpoint is incomplete; refusing publication")
    final=stage.parent/f"checkpoint-{number}"
    if final.exists() or final.is_symlink():raise FileExistsError(final)
    # Commit the whole directory on the same filesystem.
    stage.rename(final)
    # Keep the marker as an ownership record even after publication.
    return final


def prune(root,latest,keep=1,resume=None):
    """Retain the newest N compatible checkpoints. Optional explicit resume
    path extends the retention set to the preceding run. Never scan siblings.
    """
    if keep<0:raise ValueError("invalid retention limit")
    if keep==0:return []
    root=Path(root);latest=Path(latest)
    if not _safe_dir(root) or latest.parent.resolve()!=root.resolve() or complete(latest) is None:
        raise RuntimeError("cannot prune without a committed replacement in this run")
    new=complete(latest);cursor=new["actual_tokens"]
    candidates=[p for p in root.iterdir() if _token(p) is not None]
    if resume is not None:candidates.append(Path(resume))
    # No symlink following or deletion outside explicitly named checkpoint dirs.
    compatible={}
    for p in candidates:
        m=complete(p)
        if m is not None and m["settings"]==new["settings"] and m["actual_tokens"]<=cursor:
            compatible[p.resolve()]=(p,m)
    ordered=sorted(compatible.values(),key=lambda x:x[1]["actual_tokens"],reverse=True)
    removed=[]
    # Finish a prior interrupted retirement, but only if a newer compatible
    # replacement is committed. A failed unlink may leave this directory.
    for p in candidates:
        retired=p/"shards.pruning"
        if not _safe_dir(p) or not _safe_dir(retired) or (p/"shards").exists():continue
        try:
            meta=json.loads((p/"metadata.json").read_text())
        except (OSError,ValueError):continue
        if (not isinstance(meta,dict) or meta.get("architecture")!="delta-spectral-hybrid" or
            meta.get("status") not in ("checkpoint","pruned") or
            meta.get("settings")!=new["settings"] or
            meta.get("actual_tokens")!=_token(p) or _token(p)>=cursor):continue
        _write(p/"metadata.json",{**meta,"status":"pruned",
                    "pruned_after_tokens":cursor,"checkpoint_retention":keep})
        shutil.rmtree(retired)
        removed.append(p)
    for p,meta in ordered[keep:]:
        if p.resolve()==latest.resolve() or meta["actual_tokens"]>=cursor:continue
        shards=p/"shards";retired=p/"shards.pruning"
        if retired.exists() or retired.is_symlink():continue
        # Atomically retire the old checkpoint before deletion so it cannot be
        # mistaken for a resumable state after an interruption.
        shards.rename(retired)
        _write(p/"metadata.json",{**meta,"status":"pruned",
                    "pruned_after_tokens":cursor,"checkpoint_retention":keep})
        shutil.rmtree(retired)
        removed.append(p)
    return removed


def cleanup_incomplete(root):
    """After the worker group has exited, remove unfinished ASLM staging dirs.

    A staged distributed save with .metadata may be recoverable: retain it.
    Never touch finalized checkpoints or arbitrary directories.
    """
    root=Path(root)
    if not _safe_dir(root):return [],[]
    removed=[];preserved=[]
    for stage in root.iterdir():
        n=_token(stage,INCOMPLETE)
        if n is None or not _safe_dir(stage) or not (stage/MARKER).is_file():continue
        if (stage/"shards"/".metadata").exists() or complete(stage,staged=True) is not None:
            preserved.append(stage);continue
        # A network filesystem may briefly retain open files after rank exit.
        # Retry transient removal failures, and distinguish removal from a
        # subsequent failure to write a small audit record.
        for attempt in range(3):
            try:
                shutil.rmtree(stage)
                break
            except OSError as exc:
                if not stage.exists():break
                if attempt==2 or exc.errno not in (errno.ENOENT,errno.ENOTEMPTY,errno.EBUSY,errno.ESTALE):
                    raise
                time.sleep(.25*(attempt+1))
        removed.append(stage)
        try:
            _write(root/f"checkpoint-{n}-aborted.json",{
                "status":"aborted-incomplete-save","actual_tokens":n,
                "reason":"distributed checkpoint metadata was not finalized"})
        except OSError as exc:
            warnings.warn(f"Removed {stage.name}, but audit record write failed: {exc!r}",RuntimeWarning)
    return removed,preserved
