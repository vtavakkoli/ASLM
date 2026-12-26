import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts.export_results import export


class ExportTests(unittest.TestCase):
    def test_shareable_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            private = "/private/username/secret-home"
            report = {"config": {"variant": "dense", "d_model": 64},
                      "data": {"source": private, "tokenizer": private,
                               "document_hashes": {"train": "privatehash"}},
                      "args": {"checkpoint": private, "width": 4, "device": "cuda:7"},
                      "summary": {"completed": 5, "expected": 5,
                                  "all_exact": True, "speedup": 1.2},
                      "packed": {"perplexity": 4.0},
                      "generation": [{"exact": True, "greedy_tokens": [123456, 789],
                                      "speculative_tokens": [123456, 789]}],
                      "kernel": {"backend": "coo", "backend_comparison": {
                          "triton": {"error": private}}},
                      "unexpected": private}
            (run / "dense-42-eval.json").write_text(json.dumps(report))
            (run / "status.json").write_text(json.dumps({"jobs": {
                "dense-42": {"status": "failed", "error": private, "gpu": 7,
                             "log": private}}, "total": 1, "finished": 1}))
            (run / "dense-42-train.log").write_text(
                "python " + private + "\nTrain 1/50 loss=2.0 next_nll=1.5 ETA=9s\n"
                "Validation " + json.dumps({"accuracy": 0.4, "source": private}) + "\n")
            (run / "model.pt").write_text(private)
            (run / "secrets.log").write_text(private)
            (run / "linked.json").symlink_to(run / "dense-42-eval.json")
            archive = root / "results.zip"
            self.assertEqual(export(run, archive), {"reports": 1, "progress_logs": 1, "status": 1})
            with zipfile.ZipFile(archive) as z:
                content = "\n".join(z.read(n).decode() for n in z.namelist())
                self.assertNotIn(private, content)
                self.assertNotIn("privatehash", content)
                self.assertNotIn("123456", content)
                self.assertNotIn("cuda:7", content)
                self.assertNotIn("model.pt", z.namelist())
                self.assertNotIn("linked.json", z.namelist())
                clean = json.loads(z.read("results/dense-42-eval.json"))
                self.assertEqual(clean["summary"]["speedup"], 1.2)
                self.assertEqual(clean["generation"][0]["greedy_tokens_count"], 2)
                self.assertIn("Train 1/50", z.read("results/dense-42-train.log").decode())


if __name__ == "__main__":
    unittest.main()
