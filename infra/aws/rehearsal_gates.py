"""Three gates on the real model before any arm is trained (ADR 0013, "Changed 2026-12-14").

    env -u LD_LIBRARY_PATH ~/asr/venv-train/bin/python infra/aws/rehearsal_gates.py \\
        --script ~/asr/Qwen3-ASR/finetuning/qwen3_asr_sft.py --model ~/asr/models/qwen3-asr-p25-0.6b \\
        --train train.jsonl --freeze audio|audio+projector|none --weights bf16|fp32 --batch 8 --json gates.json

It loads the model the way the fine-tuning script does, with the launcher's padding fix and
the stated weight precision and freeze (the launcher's own `apply_freeze`, so `--freeze`
means here what it means there; ADR 0015 F20), and checks, in this order:

1. **Padding invariance.** A short, a middle and a long call are put through the script's
   own collator alone and together. Each row must supervise exactly its transcript's tokens
   both ways, no row may start with padding, and a row's loss must be the same alone as in
   the padded batch (within `--loss-tolerance`, for bfloat16 arithmetic). This is the check
   that the script's masking and the processor's padding agree. The three are the shortest,
   the middle and the longest call that have at least `--padding-min-tokens` label tokens: a
   call passed over for having fewer is named in the numbers and not judged. A row's loss is
   a mean over its label tokens, and over a handful it moves with that arithmetic alone: on
   2026-12-19 the longest call was one without speech, 4 tokens, and its loss differed by
   0.063 in a batch where it had no padding at all, while the two padded rows agreed within
   0.008 (docs/first-session-2026-12-19.md).
2. **The longest batch fits, with room.** The `--batch` longest training calls go through
   `--memory-steps` rounds of forward, backward and optimizer step; AdamW allocates its
   state on the first, and memory is read after it and again at the end. The learning rate
   is 0, so no weight changes. Then the longest call alone, as evaluation runs it. Peak GPU
   memory must stay under `--max-gb`, by default `MEMORY_SHARE` of the card it runs on
   (`--memory-share` states another share, for a model whose part that does not depend on
   the batch is already above that: ADR 0016):
   on 2026-12-14 one step at 18.2 GB passed a 21 GB limit on a 22 GB card and the arm ran
   out of memory at its third step. A batch that runs out of memory here fails the gate
   and is in the numbers with the step it reached and the peak before it (ADR 0015, M2: the
   1.7B model may not fit); gate 3 is then not run.
3. **Ten calls overfit.** Ten training calls are trained on, alone, until their loss is
   under `--overfit-loss` and the model's most likely token is the label's at
   `--overfit-accuracy` of the supervised positions, within `--overfit-steps` steps. A model
   that cannot learn ten calls by heart is not being trained on what we think.

Prints one line per gate and writes the numbers to `--json`. Exit 0 only when every gate
passed; 1 when one failed. Nothing is saved: the model is thrown away. Without a GPU, gate
2 cannot measure anything and fails, unless `--no-gpu-ok` (for trying the code path only).
"""
import argparse
import importlib.util
import json
import os
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


LAUNCHER = _load(os.path.join(HERE, "train_qwen.py"), "train_qwen")      # loading it needs the standard library only


def seconds(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def rows_by_length(train_file):
    """The training lines once each (a repeated gold line counts once), shortest first."""
    seen, rows = set(), []
    with open(train_file) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if row["audio"] not in seen:
                    seen.add(row["audio"])
                    rows.append(row)
    return sorted(rows, key=lambda r: (seconds(r["audio"]), r["audio"]))


class Bench:
    """The model, processor and collator as the script builds them, and losses row by row."""

    def __init__(self, a):
        import torch
        self.torch = torch
        LAUNCHER.set_right_padding()
        self.sft = _load(os.path.expanduser(a.script), "qwen3_asr_sft")
        from qwen_asr import Qwen3ASRModel
        self.cuda = torch.cuda.is_available()
        wrapper = Qwen3ASRModel.from_pretrained(os.path.expanduser(a.model),
                                                dtype=torch.bfloat16 if self.cuda else torch.float32, device_map=None)
        self.model, self.processor = wrapper.model, wrapper.processor
        self.sft.patch_outer_forward(self.model)
        if a.weights == "fp32":
            self.model.float()
        self.frozen = LAUNCHER.apply_freeze(self.model, a.freeze)        # the line that says what was frozen
        self.device = "cuda:0" if self.cuda else "cpu"
        self.model.to(self.device)
        self.prepare = self.sft.make_preprocess_fn_prefix_only(self.processor)
        self.collate = self.sft.DataCollatorForQwen3ASRFinetuning(processor=self.processor, sampling_rate=16000)

    def batch(self, rows):
        made = self.collate([self.prepare(dict(r)) for r in rows])
        dtype = next(self.model.parameters()).dtype
        out = {}
        for k, v in made.items():
            v = v.to(self.device)
            out[k] = v.to(dtype) if v.is_floating_point() else v
        return out

    def forward(self, batch, labels=True):
        torch = self.torch
        inputs = batch if labels else {k: v for k, v in batch.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cuda):
            return self.model(**inputs)

    def per_row(self, batch):
        """(loss, supervised tokens, share of them the model ranks first) for each row."""
        torch = self.torch
        with torch.no_grad():
            logits = self.forward(batch, labels=False).logits.float()
        labels = batch["labels"]
        out = []
        for i in range(labels.shape[0]):
            target = labels[i, 1:]
            keep = target != -100
            n = int(keep.sum())
            picked = logits[i, :-1][keep]
            loss = float(torch.nn.functional.cross_entropy(picked, target[keep])) if n else 0.0
            right = float((picked.argmax(-1) == target[keep]).float().mean()) if n else 1.0
            out.append((loss, n, right))
        return out

    def target_tokens(self, row):
        tok = self.processor.tokenizer
        return len(tok(row["text"] + (tok.eos_token or ""))["input_ids"])


PADDING_MIN_TOKENS = 20     # label tokens a row needs to be judged; the rows of the sessions before had 34 to 79


class TooFewRows(Exception):
    """Fewer than three training calls have enough label tokens for the padding check."""


def padding_rows(rows, tokens_of, least):
    """(the three rows the padding check judges, the rows passed over). `rows` are by length:
    the shortest, the middle and the longest call with at least `least` label tokens, each
    the nearest such to its place and none taken twice. Passed over are the calls with fewer
    that stood nearer: from the short end, from the long end, then around the middle."""
    count = {i: tokens_of(row) for i, row in enumerate(rows)}
    enough = [i for i in range(len(rows)) if count[i] >= least]
    if len(enough) < 3:
        raise TooFewRows("%d of %d training calls have %d label tokens or more, and the check takes three"
                         % (len(enough), len(rows), least))
    low, high = enough[0], enough[-1]
    passed = list(range(low)) + list(range(len(rows) - 1, high, -1))
    middle = len(rows) // 2
    for i in sorted(range(len(rows)), key=lambda i: (abs(i - middle), -i)):       # the longer neighbour first
        if i in (low, high):
            continue
        if count[i] >= least:
            break
        if i not in passed:
            passed.append(i)
    return [rows[low], rows[i], rows[high]], [rows[j] for j in passed]


def gate_padding(bench, rows, tolerance, least=PADDING_MIN_TOKENS):
    tokens = {}

    def tokens_of(row):
        if row["audio"] not in tokens:
            tokens[row["audio"]] = bench.target_tokens(row)
        return tokens[row["audio"]]

    try:
        three, passed = padding_rows(rows, tokens_of, least)
    except TooFewRows as e:
        return {"pass": False, "rows_starting_with_padding": 0, "rows": [], "passed_over": [], "least_tokens": least,
                "not_judged": str(e)}
    together = bench.batch(three)
    leading = int((together["attention_mask"][:, 0] == 0).sum())
    in_batch = bench.per_row(together)
    detail, ok = [], leading == 0
    for row, (loss_b, n_b, _) in zip(three, in_batch):
        (loss_a, n_a, _), = bench.per_row(bench.batch([row]))
        want = tokens_of(row)
        same_loss = abs(loss_a - loss_b) <= tolerance * max(1.0, abs(loss_a))
        ok = ok and n_a == n_b == want and same_loss
        detail.append({"seconds": round(seconds(row["audio"]), 1), "target_tokens": want, "supervised_alone": n_a,
                       "supervised_in_batch": n_b, "loss_alone": loss_a, "loss_in_batch": loss_b})
    return {"pass": bool(ok), "rows_starting_with_padding": leading, "rows": detail, "least_tokens": least,
            "passed_over": [{"seconds": round(seconds(row["audio"]), 1), "target_tokens": tokens_of(row)} for row in passed]}


MEMORY_SHARE = 0.8      # of the card. 2026-12-14: 18.2 GB of 22 after one step passed, and step 3 of the arm ran out
MEMORY_STEPS = 3


def memory_limit_gb(stated, card_gb, share=MEMORY_SHARE):
    """The most the longest batch may use: what was stated, else a share of this card."""
    if stated is not None:
        return stated
    return None if card_gb is None else share * card_gb


def _out_of_memory(torch, error):
    """Whether `error` is the card running out: the library's own class where it has one
    (`torch.OutOfMemoryError`, before that `torch.cuda.OutOfMemoryError`), else its words."""
    kinds = tuple(k for k in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
                  if isinstance(k, type))
    return isinstance(error, kinds) if kinds else "out of memory" in str(error).lower()


def gate_memory(bench, rows, batch_size, max_gb, no_gpu_ok, steps=MEMORY_STEPS):
    torch = bench.torch
    longest = rows[-batch_size:]
    trainable = [p for p in bench.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=0.0)            # state is allocated on the first step
    bench.model.train()
    if bench.cuda:
        torch.cuda.reset_peak_memory_stats()
    after_step, done, ran_out = None, 0, False
    try:
        for _ in range(steps):
            loss = bench.forward(bench.batch(longest)).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            done += 1
            if done == 1 and bench.cuda:
                after_step = torch.cuda.max_memory_allocated() / 2 ** 30
            del loss
        bench.model.eval()
        bench.per_row(bench.batch(longest[-1:]))                 # evaluation, one call at a time
    except RuntimeError as e:
        if not _out_of_memory(torch, e):
            raise
        ran_out = True                                           # a failed gate with its numbers, not a traceback
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if bench.cuda else None
    del optimizer
    result = {"batch": len(longest), "longest_seconds": round(seconds(longest[-1]["audio"]), 1),
              "shortest_in_batch_seconds": round(seconds(longest[0]["audio"]), 1),
              "trainable_parameters": sum(p.numel() for p in trainable),
              "weights_dtype": str(trainable[0].dtype), "peak_gb_after_first_step": after_step, "peak_gb": peak,
              "max_gb": max_gb, "optimizer_steps": steps, "optimizer_steps_done": done, "out_of_memory": ran_out}
    fits = bool(peak is not None and max_gb is not None and peak <= max_gb) or (peak is None and no_gpu_ok)
    result["pass"] = fits and not ran_out
    return result


OVERFIT_NOT_RUN = "the longest batch ran out of memory, and a model that does not fit is not trained"


def overfit_unless_out_of_memory(memory, run):
    """Gate 3's numbers from `run()`, unless gate 2 ran out of memory: then it is not run, and fails."""
    if memory.get("out_of_memory"):
        return {"pass": False, "not_run": OVERFIT_NOT_RUN}
    return run()


def card_gb(bench):
    return bench.torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if bench.cuda else None


def gate_overfit(bench, rows, steps, lr, loss_under, accuracy_over):
    torch = bench.torch
    step = max(1, len(rows) // 10)
    ten = rows[::step][:10]
    halves = [ten[:5], ten[5:]] if len(ten) > 5 else [ten]
    optimizer = torch.optim.AdamW([p for p in bench.model.parameters() if p.requires_grad], lr=lr)

    def measure():
        bench.model.eval()
        per = [x for half in halves for x in bench.per_row(bench.batch(half))]
        tokens = sum(n for _, n, _ in per)
        return (sum(loss * n for loss, n, _ in per) / max(tokens, 1), sum(right * n for _, n, right in per) / max(tokens, 1))

    first, done = measure(), 0
    now = first
    while done < steps and not (now[0] < loss_under and now[1] >= accuracy_over):
        bench.model.train()
        for _ in range(10):
            loss = bench.forward(bench.batch(halves[done % len(halves)])).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in bench.model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            done += 1
        now = measure()
    return {"pass": bool(now[0] < loss_under and now[1] >= accuracy_over), "calls": len(ten), "steps": done,
            "learning_rate": lr, "loss_before": first[0], "loss_after": now[0],
            "token_accuracy_before": first[1], "token_accuracy_after": now[1],
            "loss_under": loss_under, "accuracy_over": accuracy_over}


def _share(value):
    try:
        share = float(value)
    except ValueError:
        share = 0.0
    if not 0 < share <= 1:
        raise argparse.ArgumentTypeError("a share of the card is above 0 and at most 1, not %r" % value)
    return share


ALL_PASSED, ONE_FAILED = "[gate] ALL GATES PASSED", "[gate] A GATE FAILED"


def lines(report):
    """What is printed: one line per gate, then the verdict."""
    out = []
    g = report["padding"]
    if "not_judged" in g:
        out.append("[gate] padding invariance: FAIL; not judged: %s" % g["not_judged"])
    else:
        over = g.get("passed_over") or []
        said = ""
        if over:
            said = "; %d call%s passed over, under %d label tokens (%s%s): not judged" % (
                len(over), "" if len(over) == 1 else "s", g["least_tokens"],
                ", ".join("%d tokens at %.0f s" % (r["target_tokens"], r["seconds"]) for r in over[:3]), ", ..." if len(over) > 3 else "")
        out.append("[gate] padding invariance: %s; %d rows start with padding; supervised alone/in batch/target %s; loss alone/in batch %s%s"
                   % ("PASS" if g["pass"] else "FAIL", g["rows_starting_with_padding"],
                      ", ".join("%d/%d/%d" % (r["supervised_alone"], r["supervised_in_batch"], r["target_tokens"]) for r in g["rows"]),
                      ", ".join("%.3f/%.3f" % (r["loss_alone"], r["loss_in_batch"]) for r in g["rows"]), said))
    g = report["memory"]
    gb = lambda x: "not measured" if x is None else "%.1f GB" % x
    if g.get("out_of_memory"):
        where = ("in the evaluation after its %d optimizer steps" % g["optimizer_steps"] if g["optimizer_steps_done"] == g["optimizer_steps"]
                 else "at optimizer step %d of %d" % (g["optimizer_steps_done"] + 1, g["optimizer_steps"]))
        measured = "ran out of memory %s; after the first optimizer step %s, peak before it ran out %s, limit %s" % (
            where, gb(g["peak_gb_after_first_step"]), gb(g["peak_gb"]), gb(g["max_gb"]))
    else:
        measured = "after the first optimizer step %s, peak over %d steps %s, limit %s" % (
            gb(g["peak_gb_after_first_step"]), g["optimizer_steps"], gb(g["peak_gb"]), gb(g["max_gb"]))
    out.append("[gate] longest batch: %s; %d calls of %.0f to %.0f s; %s; %d trainable parameters in %s"
               % ("PASS" if g["pass"] else "FAIL", g["batch"], g["shortest_in_batch_seconds"], g["longest_seconds"], measured,
                  g["trainable_parameters"], g["weights_dtype"]))
    g = report["overfit"]
    if "not_run" in g:
        out.append("[gate] ten-call overfit: not run: %s" % g["not_run"])
    else:
        out.append("[gate] ten-call overfit: %s; %d calls, %d steps at %g; loss %.3f to %.3f; label tokens ranked first %.1f %% to %.1f %%"
                   % ("PASS" if g["pass"] else "FAIL", g["calls"], g["steps"], g["learning_rate"], g["loss_before"], g["loss_after"],
                      100 * g["token_accuracy_before"], 100 * g["token_accuracy_after"]))
    out.append(ALL_PASSED if all(report[k]["pass"] for k in ("padding", "memory", "overfit")) else ONE_FAILED)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog="rehearsal_gates.py", description="Three gates on the real model before training.")
    p.add_argument("--script", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--freeze", required=True, choices=LAUNCHER.FREEZES)
    p.add_argument("--weights", required=True, choices=("bf16", "fp32"))
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--memory-share", type=_share, default=MEMORY_SHARE,
                   help="the share of this card the longest batch may use (default: %(default)s)")
    p.add_argument("--max-gb", type=float, help="the most the longest batch may use (default: %d %%%% of this card)" % (100 * MEMORY_SHARE))
    p.add_argument("--memory-steps", type=int, default=MEMORY_STEPS, help="optimizer steps on the longest batch (default: %(default)s)")
    p.add_argument("--loss-tolerance", type=float, default=0.03)
    p.add_argument("--padding-min-tokens", type=int, default=PADDING_MIN_TOKENS,
                   help="label tokens a row needs for gate 1 to judge it (default: %(default)s)")
    p.add_argument("--overfit-steps", type=int, default=200)
    p.add_argument("--overfit-lr", type=float, default=1e-4)
    p.add_argument("--overfit-loss", type=float, default=0.1)
    p.add_argument("--overfit-accuracy", type=float, default=0.98)
    p.add_argument("--no-gpu-ok", action="store_true", help="let gate 2 pass unmeasured without a GPU (code path only)")
    p.add_argument("--json")
    a = p.parse_args(argv)
    rows = rows_by_length(os.path.expanduser(a.train))
    if len(rows) < max(10, a.batch):
        raise SystemExit("the gates need at least %d training calls, got %d" % (max(10, a.batch), len(rows)))
    bench = Bench(a)
    report = {"model": a.model, "freeze": a.freeze, "frozen": bench.frozen, "weights": a.weights, "gpu": bench.cuda,
              "training_calls": len(rows)}
    report["padding"] = gate_padding(bench, rows, a.loss_tolerance, a.padding_min_tokens)
    report["memory"] = gate_memory(bench, rows, a.batch, memory_limit_gb(a.max_gb, card_gb(bench), a.memory_share), a.no_gpu_ok,
                                   a.memory_steps)
    report["overfit"] = overfit_unless_out_of_memory(report["memory"], lambda: gate_overfit(
        bench, rows, a.overfit_steps, a.overfit_lr, a.overfit_loss, a.overfit_accuracy))
    if a.json:
        with open(os.path.expanduser(a.json), "w") as f:
            json.dump(report, f, indent=1)
    said = lines(report)
    print("\n".join(said))
    passed = said[-1] == ALL_PASSED
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
