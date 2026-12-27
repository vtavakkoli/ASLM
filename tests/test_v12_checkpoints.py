"""Filesystem-only checkpoint transaction and retention tests."""
import errno
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from aslm.v12_checkpoints import begin,commit,complete,prune,cleanup_incomplete


def payload(folder,tokens,seed=42,finalize=True):
    shards=folder/"shards";shards.mkdir()
    (shards/"__0_0.distcp").write_bytes(b"mock weights")
    if finalize:(shards/".metadata").write_bytes(b"mock dcp metadata")
    (folder/"tokenizer").mkdir()
    (folder/"tokenizer"/"tokenizer.json").write_text("{}")
    (folder/"metadata.json").write_text(json.dumps({
        "status":"checkpoint","actual_tokens":tokens,"settings":{"seed":seed},
        "architecture":"delta-spectral-hybrid"}))


def save(root,tokens,seed=42):
    stage=begin(root,tokens);payload(stage,tokens,seed);return commit(stage)


class CheckpointTests(unittest.TestCase):
    def test_commit_then_prune_keeps_reports(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=save(root,16);new=save(root,32)
            foreign=save(root,8,7)
            self.assertTrue(complete(old))
            self.assertEqual(prune(root,new,1),[old])
            self.assertFalse((old/"shards").exists())
            self.assertEqual(json.loads((old/"metadata.json").read_text())["status"],"pruned")
            self.assertTrue((old/"tokenizer"/"tokenizer.json").is_file())
            self.assertTrue(complete(new));self.assertTrue(complete(foreign))

    def test_incomplete_cannot_replace_valid_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=save(root,16);stage=begin(root,32)
            payload(stage,32,finalize=False)
            with self.assertRaises(RuntimeError):commit(stage)
            with self.assertRaises(RuntimeError):prune(root,stage,1)
            self.assertTrue(complete(old))
            removed,preserved=cleanup_incomplete(root)
            self.assertEqual(removed,[stage]);self.assertEqual(preserved,[])
            self.assertFalse(stage.exists())
            self.assertTrue((root/"checkpoint-32-aborted.json").is_file())
            self.assertTrue(complete(old))

    def test_resume_only_when_explicit_and_compatible(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/"a";b=root/"b";a.mkdir();b.mkdir()
            old=save(a,16);new=save(b,32)
            unrelated=save(a,8,123)
            self.assertEqual(prune(b,new,1),[])
            self.assertTrue(complete(old))
            self.assertEqual(prune(b,new,1,resume=old),[old])
            self.assertTrue(complete(unrelated));self.assertTrue(complete(new))

    def test_keep_two_and_keep_all(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=save(root,16);b=save(root,32);c=save(root,48)
            self.assertEqual(prune(root,c,0),[])
            self.assertEqual(prune(root,c,2),[a])
            self.assertTrue(complete(b));self.assertTrue(complete(c))

    def test_preserve_finalized_or_unknown_staging(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);suspect=begin(root,32);payload(suspect,32)
            unrelated=root/"checkpoint-48.incomplete";unrelated.mkdir()
            self.assertEqual(cleanup_incomplete(root),([],[suspect]))
            self.assertTrue(suspect.exists());self.assertTrue(unrelated.exists())

    def test_audit_failure_does_not_hide_completed_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=save(root,16);stage=begin(root,32)
            payload(stage,32,finalize=False)
            with patch("aslm.v12_checkpoints._write",side_effect=OSError(errno.EDQUOT,"quota")):
                with self.assertWarns(RuntimeWarning):
                    removed,preserved=cleanup_incomplete(root)
            self.assertEqual(removed,[stage]);self.assertEqual(preserved,[])
            self.assertFalse(stage.exists())
            self.assertTrue(complete(old))

    def test_same_cursor_storage_copy_preserves_source_until_newer(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/"a";b=root/"b";a.mkdir();b.mkdir()
            old=save(a,16);copy=save(b,16)
            self.assertEqual(prune(b,copy,1,resume=old),[])
            self.assertTrue(complete(old));self.assertTrue(complete(copy))
            newer=save(b,32)
            self.assertEqual(set(prune(b,newer,1,resume=old)),{old,copy})
            self.assertTrue(complete(newer))

    def test_interrupted_retirement_is_finished(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=save(root,16);new=save(root,32)
            (old/"shards").rename(old/"shards.pruning")
            self.assertEqual(prune(root,new,1),[old])
            self.assertFalse((old/"shards.pruning").exists())
            self.assertEqual(json.loads((old/"metadata.json").read_text())["status"],"pruned")
            self.assertTrue(complete(new))

    def test_symlink_not_pruned(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/"a";b=root/"b";a.mkdir();b.mkdir()
            old=save(a,16);new=save(b,32);(b/old.name).symlink_to(old,target_is_directory=True)
            self.assertEqual(prune(b,new,1),[])
            self.assertTrue(complete(old))


if __name__=="__main__":unittest.main()
