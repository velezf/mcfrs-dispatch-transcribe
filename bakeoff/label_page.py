"""python3 -m bakeoff label: the correction page (ADR 0009 decision 5).

Play each clip, edit the best guess, save it as a gold label record (bakeoff/labels.py).
It opens each unlabeled clip with the merged guess (the clip's silver label) as the draft,
shows each engine's transcript beside it, and has a key for each of the style guide's
fields. The queue takes turns across shift days and day and night (bakeoff/dataset.py), so
one busy day shift does not crowd out the other crews' voices. Given a splits file (the
dataset build's, bakeoff/dataset.py), the test and dev shift days are served first: those
are the labels the 99 % bar is measured on (ADR 0009 decision 2). The file is read on every
listing, so a day added to it needs no restart.

**A held-out day from DRAWN_FROM on is drawn at random** (ADR 0015 action 1): its calls take
turns across the eight three-hour bins of the shift day, and within a bin they come in an
order fixed by a hash of DRAW_SEED and the call's ID, not by the clock. A bin's gold calls
count as its first turns, so the bins with less gold are served first. Oldest first, the
earlier held-out days got their gold from the first hours of each band only.

`--first FILE` names a list of clip IDs, one per line, to serve before all of that, in the
file's order: the calls whose correction is worth most now, by whatever count made the
list. Lines that are empty, start with # or name no clip are passed over, a call already
gold keeps its usual place, and a missing file means no list. It too is read on every
listing.

`--review FILE` names saved calls somebody should hear once more, one JSON object per line:
`{"id": clip ID, "rev": the gold revision in question, "note": what to check}`. Each comes
back with its note, spread evenly through the `--first` calls, until the call has a later
gold revision; saving it unchanged is an answer too, and is recorded as one. A call that is
not here or not gold is passed over, a missing file means none, and a damaged line is an
error, so that no question is lost quietly. Read on every listing as well.

`--hints FILE`, in the same form, holds what a check says about drafts (the streets:
`mcfrs_transcribe/street_check.py`). A hint is shown beside the draft it is about, while that
revision is the label in force, and does not move the call.

**A call on a test or dev day is unmarked** (ADR 0015 actions 15 and 16): it shows no hint,
and when its gold is in the `--review` file it comes back to be heard without the note. A
note steers a label toward the list it came from, and these are the days every system is
scored on. So whoever writes the `--review` file can bring back as many held-out calls that
agree with a list as calls that do not, and the page does not tell them apart.

The clips are real calls, so it listens on loopback only and refuses a request that names
another host or comes from another origin, like the reference page it grew from
(bakeoff/refs_page.py, whose guards it reuses). From another machine, use an SSH tunnel:

    ssh -N -L 8096:127.0.0.1:8096 <the box>      # then open http://127.0.0.1:8096/

(8096 is refs_page.DEFAULT_PORT, listed in ~/code/CLAUDE.md "Shared hardware: the Pis".)
A call that sends units to a tactical talkgroup opens with "tactical" ticked, by the rule in
`bakeoff/tactical.py` until someone answers; every save records the answer, yes or no. The
"tactical only" box lists just those calls.
"open mic" marks a radio keyed by accident. It ticks "no speech" as well, so such a call is
trained on and scored like any other without speech, unless words were typed. "box alarm
tone" and "attention tone" do the same for the dispatcher's tones (`bakeoff/tones.py`). A draft opens with the
fields it was saved with, so a rule can tick a box for a person to confirm.

The manifest is read on every listing, so clips selected while the page is up appear on
the next reload.
"""
import hashlib
import http.server
import json
import pathlib
import sys
import threading

from bakeoff import corpus, dataset, labels, refs_page, tactical

DEFAULT_PORT = refs_page.DEFAULT_PORT
_BANDS = {"day": 0, "night": 1}
DRAWN_FROM = "2026-12-18"       # the first held-out shift day drawn at random (ADR 0015 action 1)
BIN_HOURS = 3                   # the draw is within each three-hour bin of the shift day
DRAW_SEED = "adr-0015-action-1"


def _by_start(c):
    return (c["start"], c["id"])


def _turns(clips, done=(), drawn_from=None):
    """One clip from each group in turn. A group is a shift day's day or night, oldest call
    first. On the shift days from `drawn_from` on it is one three-hour bin of the day
    instead (ADR 0015 action 1): the calls in `done` first, then the rest in the draw's
    order, so a bin that has gold waits until the others have as much."""
    groups = {}
    for c in clips:
        day = dataset.shift_day(c["start"])
        if drawn_from is not None and day >= drawn_from:
            key = (day, dataset.shift_hour(c["start"]) // BIN_HOURS, True)
        else:
            key = (day, _BANDS[dataset.band(c["start"])], False)
        groups.setdefault(key, []).append(c)
    ordered = []
    for key in sorted(groups):
        if key[2]:
            ordered.append(sorted(groups[key], key=lambda c: (c["id"] not in done, _draw(c["id"]))))
        else:
            ordered.append(sorted(groups[key], key=_by_start))
    out = []
    for n in range(max((len(g) for g in ordered), default=0)):
        out.extend(g[n] for g in ordered if n < len(g))
    return out


def _draw(clip_id):
    """A call's place in the random draw: fixed by DRAW_SEED and its ID, so the order is
    the same on every machine and a call that arrives later moves no other."""
    return hashlib.sha256(("%s:%s" % (DRAW_SEED, clip_id)).encode()).hexdigest()


def queue(clips, first=(), ahead=(), done=()):
    """The clips in labeling order: one from each (shift day, band) in turn, oldest first.
    Clips on the shift days in `first` (the held-out days) come before all others, and the
    clips whose IDs are in `ahead` before those, in that order. A held-out day from
    DRAWN_FROM on is drawn at random within each three-hour bin instead, and `done`, the IDs
    of the calls already gold, says which bins have had their turn."""
    clips, first = list(clips), set(first)
    by_id = {c["id"]: c for c in clips}
    front = [by_id[i] for i in dict.fromkeys(ahead) if i in by_id]
    taken = {c["id"] for c in front}
    clips = [c for c in clips if c["id"] not in taken]
    return front + _queue(clips, first, set(done))


def _spread(*lists):
    """One list, each of the given ones spread evenly over its whole length, in its order."""
    placed = [((n + 0.5) / len(one), k, n, item) for k, one in enumerate(lists) for n, item in enumerate(one)]
    return [item for _, _, _, item in sorted(placed)]


def _queue(clips, first, done=()):
    held = [c for c in clips if dataset.shift_day(c["start"]) in first]
    rest = [c for c in clips if dataset.shift_day(c["start"]) not in first]
    return _turns(held, done, DRAWN_FROM) + _turns(rest)


class Store:
    """The manifest's clips and their label records."""

    def __init__(self, corpus_dir, by, splits=None, first=None, review=None, hints=None):
        self.dir = pathlib.Path(corpus_dir)
        self.by = by
        self.splits_path = splits
        self.first_path = None if first is None else pathlib.Path(first)
        self.review_path = None if review is None else pathlib.Path(review)
        self.hints_path = None if hints is None else pathlib.Path(hints)
        self.split_of = {}                       # shift day -> "test" or "dev"
        self._lock = threading.Lock()
        self.by_id = {}
        self.reload()

    def reload(self):
        self.by_id = {c["id"]: c for c in corpus.load_manifest(self.dir)}
        if self.splits_path is not None:
            splits = dataset.load_splits(self.splits_path)
            self.split_of = {day: name for name, days in splits.items() for day in days}

    def questions(self):
        """{clip ID: (gold revision, note)} from the --review file, in its order."""
        return self._notes(self.review_path)

    @staticmethod
    def _notes(path):
        if path is None or not path.is_file():
            return {}
        out = {}
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                q = json.loads(line)
                clip_id, rev, note = q["id"], q["rev"], q["note"]
                good = isinstance(clip_id, str) and isinstance(rev, int) and isinstance(note, str)
            except (ValueError, KeyError, TypeError):
                good = False
            if not good:
                raise labels.LabelError("%s line %d: not a note on a call (id, rev, note)" % (path, n))
            out[clip_id] = (rev, note)
        return out

    def entry(self, clip, questions=None, hints=None):
        hint = (self._notes(self.hints_path) if hints is None else hints).get(clip["id"])
        asked = (self.questions() if questions is None else questions).get(clip["id"])
        history = labels.history(self.dir, clip["id"])
        gold = silver = None
        engines = {}
        for h in history:
            if h["kind"] == "transcript":
                engines[h["engine"]] = h["text"]
            elif h["tier"] == "gold":
                gold = h
            else:
                silver = h
        split = self.split_of.get(dataset.shift_day(clip["start"]), "train")
        held_out = split != "train"              # unmarked: no hint, and no word on what to check
        return {"id": clip["id"], "tag": clip.get("tag"), "start": clip.get("start"),
                "duration_s": clip.get("duration_s"),
                "shift_day": dataset.shift_day(clip["start"]), "band": dataset.band(clip["start"]),
                "split": split,
                "gold": gold is not None, "text": gold["text"] if gold else "",
                "fields": gold["fields"] if gold else {},
                "review": ("" if held_out else asked[1]) if asked and gold and gold["rev"] <= asked[0] else None,
                "hint": hint[1] if hint and not held_out and silver and not gold and silver["rev"] == hint[0] else None,
                "draft": None if gold or not silver else silver["text"],
                "draft_fields": {} if gold or not silver else silver["fields"],
                "tactical": tactical.flag(gold or silver),
                "engines": engines}

    def ahead(self):
        """The IDs in the --first file that are not gold yet, in its order."""
        if self.first_path is None or not self.first_path.is_file():
            return []
        ids = [line.strip() for line in self.first_path.read_text().splitlines()]
        out = []
        for i in ids:
            if i and not i.startswith("#") and i in self.by_id:
                current = labels.current(self.dir, i)
                if current is None or current["tier"] != "gold":
                    out.append(i)
        return out

    def listing(self):
        self.reload()
        questions, hints = self.questions(), self._notes(self.hints_path)
        entries = {i: self.entry(c, questions, hints) for i, c in self.by_id.items()}
        again = [i for i in questions if i in entries and entries[i]["review"] is not None]
        order = queue(self.by_id.values(), first=self.split_of, ahead=_spread(self.ahead(), again),
                      done={i for i, e in entries.items() if e["gold"]})
        return [entries[c["id"]] for c in order]

    def wav(self, clip_id):
        return self.dir / self.by_id[clip_id]["wav"]

    def save(self, clip_id, text, fields):
        """Append a gold revision, unless it would repeat the gold label in force and nobody
        asked for that label to be checked."""
        with self._lock:
            asked = self.entry(self.by_id[clip_id])["review"] is not None
            current = labels.current(self.dir, clip_id)
            same = (current is not None and current["tier"] == "gold"
                    and current["text"] == text.strip() and current["fields"] == fields)
            if asked or not same:
                labels.add_label(self.dir, clip_id, text, tier="gold", by=self.by, fields=fields)
        return self.entry(self.by_id[clip_id])


class Handler(refs_page.Handler):
    server_version = "bakeoff-label"
    refs: Store    # set by make_server; the name the inherited guards use

    def _known(self, prefix, suffix=""):
        clip_id = self._clip_id(prefix, suffix)
        if clip_id is None and self.path.startswith(prefix):
            self.refs.reload()                    # selected since the last listing
            clip_id = self._clip_id(prefix, suffix)
        return clip_id

    def do_GET(self):
        if not self._trusted():
            return self._fail(403, "loopback only")
        path = self.path.split("?", 1)[0]
        if path == "/":
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8",
                              [("Content-Security-Policy", refs_page.CSP)])
        if path == "/api/clips":
            try:
                return self._json(self.refs.listing())
            except (labels.LabelError, corpus.SelectionError, dataset.DatasetError) as e:
                return self._fail(500, str(e))
        clip_id = self._known("/clips/", ".wav")
        if clip_id is None:
            return self._fail(404, "not found")
        self._send(200, self.refs.wav(clip_id).read_bytes(), "audio/wav")

    def do_PUT(self):
        if not self._trusted():
            return self._fail(403, "loopback only")
        clip_id = self._known("/labels/")
        if clip_id is None:
            return self._fail(404, "no such clip")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._fail(411, "length required")
        if length > refs_page.MAX_REF_BYTES:
            return self._fail(413, "label too long")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:                        # UnicodeDecodeError is one
            return self._fail(400, "the body must be JSON")
        if not (isinstance(body, dict) and isinstance(body.get("text"), str)
                and isinstance(body.get("fields"), dict)):
            return self._fail(400, 'the body must be {"text": ..., "fields": {...}}')
        try:
            entry = self.refs.save(clip_id, body["text"], body["fields"])
        except labels.LabelError as e:
            return self._fail(400, str(e))
        print("saved %s (%s)" % (clip_id, "%d words" % len(entry["text"].split()) if entry["text"] else "empty"),
              flush=True)
        self._json(entry)

    def log_message(self, format, *args):
        sys.stderr.write("label page: %s\n" % (format % args))


def make_server(corpus_dir, port=DEFAULT_PORT, by="frank", splits=None, first=None, review=None, hints=None):
    """The page's server on 127.0.0.1:port (port 0 picks a free one); raises SelectionError
    if the corpus has no manifest, DatasetError if the splits file cannot be used and
    OSError if the port is taken. `by` names the labeler in every gold record; `splits` is
    the path of a splits file whose days are served first; `first` the path of a list of
    clip IDs served before those; `review` the path of the saved calls to check again;
    `hints` the path of a check's notes on drafts."""
    handler = type("BoundHandler", (Handler,), {"refs": Store(corpus_dir, by, splits, first, review, hints)})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dispatch labels</title>
<style>
  :root { color-scheme: light dark; --line: #8884; --dim: #888; --ok: #2a8a4a; --accent: #3b6fd8; --draft: #c98a00; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.45 system-ui, sans-serif; display: grid;
         grid-template-columns: 18rem 1fr; height: 100vh; }
  nav { border-right: 1px solid var(--line); overflow-y: auto; }
  nav h1 { font-size: 15px; margin: 0; padding: .8rem 1rem; position: sticky; top: 0;
           background: Canvas; border-bottom: 1px solid var(--line); }
  nav button[hidden] { display: none; }
  nav button { display: flex; gap: .5rem; width: 100%; padding: .35rem 1rem; border: 0;
               background: none; color: inherit; font: inherit; text-align: left; cursor: pointer; }
  nav button:hover { background: #8881; }
  nav button.cur { background: #3b6fd822; }
  nav .mark { width: 1rem; color: var(--dim); }
  nav .gold .mark { color: var(--ok); }
  nav .has .mark { color: var(--draft); }
  nav .again .mark { color: var(--draft); font-weight: 700; }
  #note { margin: 1rem 0 0; padding: .5rem .8rem; border-left: 3px solid var(--draft); background: #c98a0018; }
  nav .tac { color: var(--accent); font-weight: 600; }
  nav h1 label { display: block; font-weight: 400; margin-top: .3rem; }
  nav .dur { margin-left: auto; color: var(--dim); font-variant-numeric: tabular-nums; }
  main { padding: 1.5rem 2rem; max-width: 56rem; overflow-y: auto; }
  h2 { font-size: 18px; margin: 0 0 .2rem; font-variant-numeric: tabular-nums; }
  .meta { color: var(--dim); margin-bottom: 1rem; }
  .player { display: flex; gap: .5rem; align-items: center; flex-wrap: wrap; }
  audio { width: 26rem; max-width: 100%; }
  textarea { width: 100%; min-height: 8rem; margin: 1rem 0 .5rem; padding: .7rem; font: 17px/1.5 system-ui, sans-serif;
             border: 1px solid var(--line); border-radius: 6px; background: Field; color: FieldText; resize: vertical; }
  textarea.draft { border-color: var(--draft); border-width: 2px; }
  .fields { display: flex; gap: 1rem; flex-wrap: wrap; align-items: center; margin: .2rem 0 .8rem; }
  .fields label { white-space: nowrap; }
  .row { display: flex; gap: .5rem; align-items: center; }
  button.act { font: inherit; padding: .35rem .8rem; border-radius: 6px; border: 1px solid var(--line);
               background: ButtonFace; color: ButtonText; cursor: pointer; }
  button.primary { background: var(--accent); border-color: var(--accent); color: white; }
  #status { margin-left: auto; color: var(--dim); }
  #status.err { color: #d33; }
  #status.draft { color: var(--draft); }
  #engines { margin-top: 1.2rem; border-top: 1px solid var(--line); padding-top: .8rem; }
  #engines div { margin-bottom: .6rem; }
  #engines b { display: block; font-size: 12px; color: var(--dim); font-weight: 600; }
  .help { color: var(--dim); margin-top: 1.2rem; font-size: 14px; }
  kbd { font: 12px ui-monospace, monospace; border: 1px solid var(--line); border-radius: 4px; padding: 0 .3rem; }
</style>
</head>
<body>
<nav><h1><span id="progress">Loading…</span><label><input type="checkbox" id="only"> tactical only <span id="ntac"></span></label></h1><div id="list"></div></nav>
<main>
  <h2 id="title"></h2>
  <div class="meta" id="meta"></div>
  <div class="player">
    <audio id="audio" controls></audio>
    <button class="act" id="back" title="Back 3 seconds">−3 s</button>
    <label>Speed <select id="rate"><option>0.75</option><option selected>1</option><option>1.25</option><option>1.5</option></select></label>
  </div>
  <div id="note" hidden></div>
  <textarea id="box" spellcheck="false" placeholder="Type what you hear…"></textarea>
  <div class="fields" id="fields">
    <span>Audio:</span>
    <label><input type="radio" name="quality" value="clear"> clear <kbd>⌃1</kbd></label>
    <label><input type="radio" name="quality" value="rough"> rough <kbd>⌃2</kbd></label>
    <label><input type="radio" name="quality" value="poor"> poor <kbd>⌃3</kbd></label>
    <label><input type="checkbox" value="clipped"> clipped <kbd>⌃4</kbd></label>
    <label><input type="checkbox" value="overlap"> overlap <kbd>⌃5</kbd></label>
    <label><input type="checkbox" value="unsure"> unsure <kbd>⌃6</kbd></label>
    <label title="The dispatcher left out part of the dispatch, most often the time"><input type="checkbox" value="incomplete"> incomplete <kbd>⌃7</kbd></label>
    <label title="Units are sent to operate on a tactical talkgroup, such as 7 Alpha 4"><input type="checkbox" value="tactical"> tactical <kbd>⌃8</kbd></label>
    <label title="A radio keyed by accident: background noise, no message"><input type="checkbox" value="open_mic"> open mic <kbd>⌃9</kbd></label>
    <label title="Three beeps before a fire or rescue dispatch"><input type="checkbox" value="alarm_tone"> box alarm tone <kbd>⌃-</kbd></label>
    <label title="One steady tone of about 2 seconds before a dispatch"><input type="checkbox" value="attention_tone"> attention tone <kbd>⌃=</kbd></label>
    <label><input type="checkbox" value="no_speech"> no speech <kbd>⌃0</kbd></label>
  </div>
  <div class="row">
    <button class="act" id="prev">← Previous</button>
    <button class="act primary" id="next">Save &amp; next →</button>
    <button class="act" id="skip" title="Leave this call for later">Skip →</button>
    <span id="status"></span>
  </div>
  <div id="engines"></div>
  <div class="help">
    <kbd>⌘</kbd>/<kbd>Ctrl</kbd>+<kbd>Enter</kbd> save &amp; next (accepts the guess as it stands) ·
    <kbd>Esc</kbd> replay from the start · <kbd>Ctrl</kbd>+<kbd>0</kbd>…<kbd>9</kbd>, <kbd>-</kbd>, <kbd>=</kbd> set the fields ·
    Previous or the list saves only what you edited.<br>
    The box opens with the machine's best guess: correct it to what you hear, in the style guide's form
    (digits, "7 Alpha 1", "ALS 1", four-digit times). Write <b>[?]</b> for a stretch you cannot make out;
    never guess. No speech: tick it and leave the box empty. Incomplete: tick it when the dispatcher
    left out part of a dispatch, most often the time at the end; never type what was not said.
    Tactical: ticked for you when units are sent to operate on a talkgroup such as 7 Alpha 4; correct it
    if it is wrong. Open mic: a radio keyed by accident, background noise and no message; it ticks
    no speech too, and so do box alarm tone (three beeps before a fire or rescue dispatch) and
    attention tone (one steady tone before a dispatch). If you can make out words as well, untick no speech and type them.
  </div>
</main>
<script>
const $ = id => document.getElementById(id);
const audio = $("audio"), box = $("box");
let clips = [], cur = -1, dirty = false;

const when = c => c.start ? new Date(c.start).toLocaleString([], {month: "short", day: "numeric",
  hour: "2-digit", minute: "2-digit", second: "2-digit"}) : c.id;
const secs = c => c.duration_s == null ? "" : c.duration_s.toFixed(1) + " s";
function status(msg, cls) { $("status").textContent = msg; $("status").className = cls || ""; }
const inputs = () => [...$("fields").querySelectorAll("input")];

function readFields() {
  const f = {};
  for (const i of inputs()) {
    if (i.type === "radio") { if (i.checked) f.quality = i.value; }
    else if (i.value === "tactical") f.tactical = i.checked;    // a no is an answer too
    else if (i.checked) f[i.value] = true;
  }
  return f;
}
function showFields(f) {
  for (const i of inputs()) i.checked = i.type === "radio" ? f.quality === i.value : !!f[i.value];
}

// With "tactical only" ticked, the list and every move keep to the tactical calls.
const listed = c => !$("only").checked || c.tactical;
// Still to do: not saved yet, or saved and asked to be checked again.
const todo = c => !c.gold || c.review != null;

function render() {
  $("ntac").textContent = "(" + clips.filter(c => c.tactical).length + ")";
  const n = clips.filter(c => c.gold).length, d = clips.filter(c => !c.gold && c.draft != null).length;
  const held = ["test", "dev"].map(s => [s, clips.filter(c => c.split === s)]).filter(x => x[1].length)
    .map(x => x[0] + " " + x[1].filter(c => c.gold).length + " of " + x[1].length).join(" · ");
  const again = clips.filter(c => c.review != null).length;
  $("progress").textContent = n + " of " + clips.length + " done · " + (held ? held + " · " : "") + d + " with a guess waiting"
    + (again ? " · " + again + " to check again" : "");
  const list = $("list");
  list.replaceChildren(...clips.map((c, i) => {
    const b = document.createElement("button");
    b.className = (c.review != null ? "again " : c.gold ? "gold " : c.draft != null ? "has " : "") + (i === cur ? "cur" : "");
    const mark = c.review != null ? "?" : c.gold ? "✓" : c.draft != null ? "◦" : "·";
    for (const [cls, txt] of [["mark", mark], ["when", when(c)], ["tac", c.tactical ? "T" : ""], ["dur", secs(c)]]) {
      const s = document.createElement("span"); s.className = cls; s.textContent = txt; b.append(s);
    }
    b.onclick = () => go(i);
    b.hidden = !listed(c);
    return b;
  }));
  list.children[cur]?.scrollIntoView({block: "nearest"});
}

// commit: Save & next, which also saves an untouched guess. Other moves save only edits.
async function save(commit) {
  if (cur < 0) return true;
  const c = clips[cur];
  if (!dirty && !(commit && todo(c))) return true;
  try {
    const r = await fetch("labels/" + encodeURIComponent(c.id), {method: "PUT",
      headers: {"Content-Type": "application/json"}, body: JSON.stringify({text: box.value, fields: readFields()})});
    if (!r.ok) throw new Error((await r.text()).trim());
    Object.assign(c, await r.json());
    dirty = false; box.classList.remove("draft"); showNote(c); status("Saved"); render();
    return true;
  } catch (e) { status("Not saved: " + e.message, "err"); return false; }
}

function showNote(c) {
  const text = c.review != null ? (c.review ? "Check again: " + c.review : "Check again.") + " Save & next keeps the text as it stands."
    : c.hint != null ? "Listen for the street: " + c.hint : "";
  $("note").hidden = !text;
  $("note").textContent = text;
}

function show(c) {
  const draft = !c.gold && c.draft != null;
  box.value = c.gold ? c.text : (c.draft || "");
  box.classList.toggle("draft", draft);
  showNote(c);
  showFields({...(c.gold ? c.fields : draft ? {...c.draft_fields, ...(c.draft === "" ? {no_speech: true} : {})} : {}), tactical: c.tactical});
  if (draft) status("The machine's best guess: correct it to what you hear", "draft");
  else if (c.review != null) status("Saved before, to check again", "draft");
  else status(c.gold ? "Saved" : "No guess yet for this call");
  $("engines").replaceChildren(...Object.entries(c.engines || {}).map(([name, text]) => {
    const d = document.createElement("div"), b = document.createElement("b");
    b.textContent = name; d.append(b, document.createTextNode(text || "(nothing)"));
    return d;
  }));
}

async function go(i, commit) {
  if (i < 0 || i >= clips.length || !(await save(commit))) return;
  cur = i;
  const c = clips[i];
  $("title").textContent = when(c);
  $("meta").textContent = [c.tag, secs(c), "shift " + c.shift_day + " " + c.band, c.split, c.id].filter(Boolean).join(" · ");
  dirty = false; show(c); render();
  try {
    const r = await fetch("clips/" + encodeURIComponent(c.id) + ".wav");
    if (!r.ok) throw new Error(r.status);
    if (audio.src) URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(await r.blob());
    audio.playbackRate = audio.defaultPlaybackRate = +$("rate").value;
    audio.play().catch(() => status("Press Esc or ▶ to play"));
  } catch (e) { status("Audio failed: " + e.message, "err"); }
  box.focus();
}

// The next call to work on: after this one, not done, one with a guess before one without.
function following() {
  const rest = clips.map((c, i) => i).filter(i => i > cur && todo(clips[i]) && listed(clips[i]));
  const withGuess = rest.find(i => clips[i].draft != null || clips[i].review != null);
  return withGuess ?? rest[0] ?? -1;
}
function replay() { audio.currentTime = 0; audio.play(); }
function touched() { dirty = true; box.classList.remove("draft"); status("Unsaved"); }
box.addEventListener("input", touched);
$("fields").addEventListener("change", e => {
  if (e.target.value === "no_speech" && e.target.checked) box.value = "";
  // Neither an open mic nor a tone has speech, unless somebody has typed words heard with it.
  const c = clips[cur], typed = box.value.trim() && (c.gold || box.value !== (c.draft || ""));
  if (["open_mic", "alarm_tone", "attention_tone"].includes(e.target.value) && e.target.checked && !typed) {
    box.value = "";
    inputs().find(x => x.value === "no_speech").checked = true;
  }
  touched();
});
async function next() {
  const i = following();
  if (i >= 0) return go(i, true);
  if (await save(true)) status("Saved · nothing left after this one");
}
const KEYS = {"1": "clear", "2": "rough", "3": "poor", "4": "clipped", "5": "overlap", "6": "unsure", "7": "incomplete", "8": "tactical", "9": "open_mic", "-": "alarm_tone", "=": "attention_tone", "0": "no_speech"};
document.addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); next(); }
  else if (e.key === "Escape") { e.preventDefault(); replay(); }
  else if (e.ctrlKey && !e.metaKey && !e.altKey && KEYS[e.key]) {
    e.preventDefault();
    const i = inputs().find(x => x.value === KEYS[e.key]);
    i.checked = i.type === "radio" ? true : !i.checked;
    i.dispatchEvent(new Event("change", {bubbles: true}));
  }
});
$("next").onclick = next;
$("prev").onclick = () => go(clips.findLastIndex((c, i) => i < cur && listed(c)));
$("only").onchange = () => {              // a tactical call is open already, or go to the first one
  render();
  if (cur >= 0 && listed(clips[cur])) return;
  const open = clips.findIndex(c => listed(c) && todo(c)), any = clips.findIndex(listed);
  go(open >= 0 ? open : any);
};
$("skip").onclick = () => { const i = following(); if (i >= 0) go(i); };
$("back").onclick = () => { audio.currentTime = Math.max(0, audio.currentTime - 3); audio.play(); box.focus(); };
$("rate").onchange = () => { audio.playbackRate = audio.defaultPlaybackRate = +$("rate").value; box.focus(); };
window.addEventListener("beforeunload", e => { if (dirty) e.preventDefault(); });

fetch("api/clips").then(r => { if (!r.ok) return r.text().then(t => { throw new Error(t.trim()); }); return r.json(); })
.then(list => {
  clips = list;
  cur = -1;
  const first = following();
  go(first < 0 ? 0 : first);
}).catch(e => status("Could not load the clip list: " + e.message, "err"));
</script>
</body>
</html>
"""
