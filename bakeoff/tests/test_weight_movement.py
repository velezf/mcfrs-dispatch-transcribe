"""infra/aws/weight_movement.py. It needs torch, which the Mac's test Python lacks, so these
are skipped there and run where the training environment is (and were run once by hand in a
scratch environment when written, 2026-12-14)."""
import importlib.util
import pathlib
import unittest

REPO = pathlib.Path(__file__).resolve().parents[2]
try:
    import torch
except ImportError:
    torch = None


def tool():
    spec = importlib.util.spec_from_file_location("weight_movement", REPO / "infra/aws/weight_movement.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@unittest.skipUnless(torch, "needs torch")
class TestMovement(unittest.TestCase):
    def start(self):
        return {"thinker.audio_tower.w": torch.tensor([0.5, 0.25, 0.0005, 0.02]),
                "thinker.model.w": torch.tensor([0.5, 0.25, 0.0005, 0.02], dtype=torch.bfloat16),
                "thinker.model.ids": torch.tensor([1, 2, 3])}

    def test_nothing_moved_reads_zero_everywhere(self):
        rep = tool().movement(self.start(), self.start())
        self.assertEqual(rep["the rest"]["all"]["changed"], 0.0)
        self.assertEqual(rep["audio encoder"]["all"]["changed"], 0.0)
        self.assertEqual(rep["tensors"]["compared"], 2)                  # the integer tensor is left out

    def test_a_change_too_small_for_bfloat16_counts_as_changed_but_not_once_rounded(self):
        end = self.start()
        end["thinker.model.w"] = end["thinker.model.w"].float() + torch.tensor([1e-5, 0.0, 1e-5, 0.0])
        rep = tool().movement(self.start(), end)
        rest = rep["the rest"]
        self.assertEqual(rest["all"]["changed"], 0.5)
        self.assertEqual(rest["all"]["changed_once_bf16"], 0.25)         # only the small weight keeps its change
        self.assertEqual(rest["bands"]["0.1 and over"]["changed"], 0.5)
        self.assertEqual(rest["bands"]["0.1 and over"]["changed_once_bf16"], 0.0)
        self.assertEqual(rest["bands"]["under 0.001"]["changed_once_bf16"], 1.0)
        self.assertEqual(rep["audio encoder"]["all"]["changed"], 0.0)
        self.assertEqual(rep["tensors"]["checkpoint_dtypes"], ["torch.float32"])
        self.assertIn("the rest", tool().render(rep))

    def test_folders_that_share_nothing_are_refused(self):
        with self.assertRaises(SystemExit):
            tool().movement(self.start(), {"other": torch.tensor([1.0])})


if __name__ == "__main__":
    unittest.main()
