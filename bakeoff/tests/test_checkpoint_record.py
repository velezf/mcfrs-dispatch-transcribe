"""infra/aws/checkpoint_record.py: what an arm's checkpoints are, before any of them leaves the instance."""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / "infra/aws/checkpoint_record.py"


class RecordCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.arm = pathlib.Path(self._tmp.name) / "a0-s1"
        for n, step in enumerate((50, 100, 300)):
            folder = self.arm / ("checkpoint-%d" % step)
            folder.mkdir(parents=True)
            (folder / "model.safetensors").write_bytes(b"w" * (10 + n))
            (folder / "preprocessor_config.json").write_text("{}")
            (folder / "trainer_state.json").write_text(json.dumps(
                {"global_step": step, "max_steps": 300, "epoch": step / 265, "total_flos": 1e12 * step, "log_history": []}))
            os.utime(folder / "model.safetensors", (1766400000 + 60 * n, 1766400000 + 60 * n))
        self.out = pathlib.Path(self._tmp.name) / "checkpoints.json"

    def tool(self, *args):
        return subprocess.run([sys.executable, str(TOOL), *[str(a) for a in args]], capture_output=True, text=True)

    def test_every_checkpoint_is_recorded_in_step_order_with_its_files_sizes_hashes_and_the_time_it_was_written(self):
        p = self.tool(self.arm, "--out", self.out)
        self.assertEqual(p.returncode, 0, p.stderr)
        r = json.loads(self.out.read_text())
        self.assertEqual([c["step"] for c in r["checkpoints"]], [50, 100, 300])
        first = r["checkpoints"][0]
        self.assertEqual(first["bytes"], 10 + 2 + len((self.arm / "checkpoint-50/trainer_state.json").read_bytes()))
        import hashlib
        self.assertEqual(first["files"]["model.safetensors"], {"bytes": 10, "sha256": hashlib.sha256(b"w" * 10).hexdigest()})
        self.assertEqual(sorted(first["files"]), ["model.safetensors", "preprocessor_config.json", "trainer_state.json"])
        self.assertEqual([c["written"] for c in r["checkpoints"]],
                         ["2025-12-22T10:40:00Z", "2025-12-22T10:41:00Z", "2025-12-22T10:42:00Z"])
        self.assertEqual(first["trainer_state"], {"global_step": 50, "max_steps": 300, "epoch": 50 / 265, "total_flos": 5e13})
        self.assertIn("3 checkpoints", p.stdout)
        self.assertNotIn("checkpoint-50/", p.stdout)                    # counts only

    def test_a_folder_without_a_checkpoint_or_a_file_that_is_there_already_is_refused(self):
        empty = pathlib.Path(self._tmp.name) / "nothing"
        empty.mkdir()
        self.assertEqual(self.tool(empty, "--out", self.out).returncode, 1)
        self.assertFalse(self.out.exists())
        self.out.write_text("{}")
        self.assertEqual(self.tool(self.arm, "--out", self.out).returncode, 1)
        self.assertEqual(self.out.read_text(), "{}")


if __name__ == "__main__":
    unittest.main()
