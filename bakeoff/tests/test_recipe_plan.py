"""infra/aws/recipe_plan.py: the bake-off of training recipes as builds and plan files."""
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

from bakeoff import cli

REPO = pathlib.Path(__file__).resolve().parents[2]
TOOL = REPO / "infra/aws/recipe_plan.py"


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *args], capture_output=True, text=True)


def steps(day="2026-12-04"):
    p = run("plan", "--run", "mcfrs-asr-3", "--fold", day)
    assert p.returncode == 0, p.stderr
    return {w[0]: w[1:] for w in (line.split() for line in p.stdout.splitlines()) if w and w[0] != "#"}


def option(words, name):
    return words[words.index(name) + 1]


class Plan(unittest.TestCase):
    def test_every_arm_has_three_seeds_on_the_fold(self):
        arms = {}
        for name in steps():
            m = re.fullmatch(r"([a-z0-9-]+)-f1204-s(\d)", name)
            if m:
                arms.setdefault(m.group(1), set()).add(m.group(2))
        self.assertEqual(arms.pop("base"), {"1", "2"})           # the same weights twice: what chance alone does
        self.assertEqual(set(arms), {"ref", "frozen", "bf16", "lr5e-6", "steps150", "steps600", "half", "quarter"})
        self.assertEqual(set(map(frozenset, arms.values())), {frozenset("123")})

    def test_a_departure_differs_from_the_reference_in_one_thing(self):
        s = steps()
        def settings(name):
            w = s[name]
            return {k: option(w, k) for k in ("--freeze", "--weights", "--steps", "--lr", "--seed", "--build")}
        ref = settings("ref-f1204-s2")
        for arm, changed in (("frozen", "--freeze"), ("bf16", "--weights"), ("lr5e-6", "--lr"), ("steps150", "--steps"),
                             ("steps600", "--steps"), ("half", "--build"), ("quarter", "--build")):
            other = settings(arm + "-f1204-s2")
            self.assertEqual([k for k in ref if ref[k] != other[k]], [changed], arm)

    def test_the_data_size_arms_draw_other_calls_for_each_seed(self):
        s = steps()
        builds = {option(s["half-f1204-s%d" % n], "--build") for n in (1, 2, 3)}
        self.assertEqual(len(builds), 3)

    def test_gates_then_baselines_come_first_and_whole_seeds_after(self):
        names = list(steps())
        self.assertEqual(names[:4], ["gates-fp32-f1204", "gates-bf16-f1204", "base-f1204-s1", "base-f1204-s2"])
        seeds = [n[-1] for n in names[4:]]
        self.assertEqual(seeds, sorted(seeds))                   # a cap that cuts the run leaves whole seeds

    def test_every_build_a_plan_names_is_made_once(self):
        p = run("builds", "--run", "mcfrs-asr-3", "--fold", "2026-12-04", "--fold", "2026-12-09")
        made = []
        for line in p.stdout.splitlines():
            words = shlex.split(line)
            self.assertEqual(words[:3], ["python3", "-m", "bakeoff"])
            a = cli.parse_args(words[3:])
            self.assertEqual(a.audio_prefix, "/home/ubuntu/job/label/")
            made.append(pathlib.Path(a.out).name)
        self.assertEqual(len(made), len(set(made)))
        named = {option(w, "--build") for day in ("2026-12-04", "2026-12-09") for w in steps(day).values()}
        self.assertEqual(set(made), named)

    def test_a_day_that_is_not_a_date_is_refused(self):
        self.assertEqual(run("plan", "--run", "mcfrs-asr-3", "--fold", "friday").returncode, 2)


if __name__ == "__main__":
    unittest.main()
