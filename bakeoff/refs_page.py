"""python3 -m bakeoff refs: a page to play each clip and type its reference transcript.

Step 3 of bakeoff/README.md. It serves the corpus's clips and writes `refs/<clip>.txt`,
nothing else: the clips are real calls, so it listens on loopback only and refuses a
request that names another host or comes from another origin (a web page in the same
browser could otherwise reach it). From another machine, use an SSH tunnel:

    ssh -N -L 8096:127.0.0.1:8096 <the box>      # then open http://127.0.0.1:8096/

(8096 is DEFAULT_PORT below, listed in ~/code/CLAUDE.md "Shared hardware: the Pis".)
An untyped clip opens with one engine's transcript as a draft to correct. Engines take
turns by manifest position, the page is not told which one drafted, and saving records
it (`corpus.draft_record`) so the report can leave each engine out of scoring on its own
drafts (Frank's choice, 2026-12-02: drafts save typing, rotation keeps the comparison fair).
"""
import http.server
import json
import os
import pathlib
import sys
import threading
import urllib.parse

from bakeoff import corpus

DEFAULT_PORT = 8096
MAX_REF_BYTES = 64 * 1024
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
CSP = "default-src 'self'; media-src 'self' blob:; script-src 'unsafe-inline'; style-src 'unsafe-inline'"


class Refs:
    """The manifest's clips and their reference files."""

    def __init__(self, corpus_dir):
        self.dir = pathlib.Path(corpus_dir)
        self.clips = corpus.load_manifest(self.dir)
        self.by_id = {c["id"]: c for c in self.clips}
        self.position = {c["id"]: i for i, c in enumerate(self.clips)}
        self._lock = threading.Lock()

    def _ref(self, clip_id):
        return self.dir / "refs" / (clip_id + ".txt")

    def text(self, clip_id):
        return _read(self._ref(clip_id))

    def draft(self, clip_id):
        """(engine, transcript) to offer as the draft, or (None, "") when no engine has one.

        Engines take turns by the clip's manifest position; one without a transcript of the
        clip passes its turn to the next.
        """
        runs = self.dir / "runs"     # read each time: a run that finishes while the page is up counts
        engines = sorted(p.parent.name for p in runs.glob("*/results.json")) if runs.is_dir() else []
        for k in range(len(engines)):
            engine = engines[(self.position[clip_id] + k) % len(engines)]
            text = _read(self.dir / "runs" / engine / (clip_id + ".txt"))
            if text:
                return engine, text
        return None, ""

    def listing(self):
        out = []
        for c in self.clips:
            text = self.text(c["id"])
            saved = corpus.draft_record(self.dir, c["id"]) is not None
            draft = None if text or saved else (self.draft(c["id"])[1] or None)
            out.append({"id": c["id"], "tag": c.get("tag"), "start": c.get("start"),
                        "duration_s": c.get("duration_s"), "text": text, "typed": bool(text),
                        "skipped": saved and not text, "draft": draft})
        return out

    def wav(self, clip_id):
        return self.dir / self.by_id[clip_id]["wav"]

    def save(self, clip_id, text):
        """Write the reference; a changed one drops its matched fields, which no longer fit it.

        The first save also records the draft the page was showing: the rotation's engine
        if the reference was empty, none if it already held text typed from scratch. The
        record goes first, so a crash between the two never leaves a drafted reference
        looking undrafted.
        """
        text = text.strip()
        ref = self._ref(clip_id)
        with self._lock:
            old = self.text(clip_id)
            if corpus.draft_record(self.dir, clip_id) is None:
                ref.parent.mkdir(mode=0o750, exist_ok=True)
                corpus.write_draft_record(self.dir, clip_id, None if old else self.draft(clip_id)[0])
            if text != old:
                ref.with_name(clip_id + ".fields.json").unlink(missing_ok=True)
            ref.parent.mkdir(mode=0o750, exist_ok=True)
            tmp = ref.with_name("." + ref.name + ".tmp")
            # 0640 like everything from real calls (corpus_match._write); a stricter umask still wins
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o640)
            with os.fdopen(fd, "w") as f:
                f.write(text + "\n" if text else "")
            os.replace(tmp, ref)
        return text


def _read(path):
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return ""


def _host(value):
    """The host part of a Host header or an origin's netloc, lower-cased; None if malformed."""
    try:
        return urllib.parse.urlsplit("//" + value).hostname
    except ValueError:
        return None


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = "bakeoff-refs"
    refs: Refs    # set by make_server

    def _send(self, status, body, ctype, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj):
        self._send(200, json.dumps(obj).encode(), "application/json")

    def _fail(self, status, why):
        self._send(status, ("%d %s\n" % (status, why)).encode(), "text/plain; charset=utf-8")

    def _trusted(self):
        if _host(self.headers.get("Host", "")) not in LOOPBACK:
            return False
        origin = self.headers.get("Origin")
        return origin is None or _host(urllib.parse.urlsplit(origin).netloc) in LOOPBACK

    def _clip_id(self, prefix, suffix=""):
        """The manifest clip a path like /clips/<id>.wav names, else None (no decoding: IDs are plain)."""
        path = self.path.split("?", 1)[0]
        if not (path.startswith(prefix) and path.endswith(suffix)):
            return None
        clip_id = path[len(prefix):len(path) - len(suffix)]
        return clip_id if clip_id in self.refs.by_id else None

    def do_GET(self):
        if not self._trusted():
            return self._fail(403, "loopback only")
        path = self.path.split("?", 1)[0]
        if path == "/":
            return self._send(200, PAGE.encode(), "text/html; charset=utf-8",
                              [("Content-Security-Policy", CSP)])
        if path == "/api/clips":
            return self._json(self.refs.listing())
        clip_id = self._clip_id("/clips/", ".wav")
        if clip_id is None:
            return self._fail(404, "not found")
        self._send(200, self.refs.wav(clip_id).read_bytes(), "audio/wav")

    def do_PUT(self):
        if not self._trusted():
            return self._fail(403, "loopback only")
        clip_id = self._clip_id("/refs/")
        if clip_id is None:
            return self._fail(404, "no such clip")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._fail(411, "length required")
        if length > MAX_REF_BYTES:
            return self._fail(413, "reference too long")
        try:
            text = self.rfile.read(length).decode("utf-8")
        except UnicodeDecodeError:
            return self._fail(400, "not UTF-8")
        text = self.refs.save(clip_id, text)
        print("saved %s (%s)" % (clip_id, "%d words" % len(text.split()) if text else "empty"), flush=True)
        self._json({"text": text, "typed": bool(text), "skipped": not text})

    def log_request(self, code="-", size="-"):
        if isinstance(code, int) and code >= 400:          # successes are the "saved" lines
            super().log_request(code, size)

    def log_message(self, format, *args):
        sys.stderr.write("refs page: %s\n" % (format % args))


def make_server(corpus_dir, port=DEFAULT_PORT):
    """The page's server on 127.0.0.1:port (port 0 picks a free one); raises SelectionError
    if the corpus has no manifest and OSError if the port is taken."""
    handler = type("BoundHandler", (Handler,), {"refs": Refs(corpus_dir)})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    server.daemon_threads = True
    return server


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reference transcripts</title>
<style>
  :root { color-scheme: light dark; --line: #8884; --dim: #888; --ok: #2a8a4a; --accent: #3b6fd8; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.45 system-ui, sans-serif; display: grid;
         grid-template-columns: 17rem 1fr; height: 100vh; }
  nav { border-right: 1px solid var(--line); overflow-y: auto; }
  nav h1 { font-size: 15px; margin: 0; padding: .8rem 1rem; position: sticky; top: 0;
           background: Canvas; border-bottom: 1px solid var(--line); }
  nav button { display: flex; gap: .6rem; width: 100%; padding: .35rem 1rem; border: 0;
               background: none; color: inherit; font: inherit; text-align: left; cursor: pointer; }
  nav button:hover { background: #8881; }
  nav button.cur { background: #3b6fd822; }
  nav .mark { width: 1rem; color: var(--dim); }
  nav .typed .mark { color: var(--ok); }
  nav .dur { margin-left: auto; color: var(--dim); font-variant-numeric: tabular-nums; }
  main { padding: 1.5rem 2rem; max-width: 52rem; overflow-y: auto; }
  h2 { font-size: 18px; margin: 0 0 .2rem; font-variant-numeric: tabular-nums; }
  .meta { color: var(--dim); margin-bottom: 1rem; }
  .player { display: flex; gap: .5rem; align-items: center; flex-wrap: wrap; }
  audio { width: 26rem; max-width: 100%; }
  textarea.draft { border-color: #c98a00; border-width: 2px; }
  textarea { width: 100%; min-height: 9rem; margin: 1rem 0 .5rem; padding: .7rem; font: 17px/1.5 system-ui, sans-serif;
             border: 1px solid var(--line); border-radius: 6px; background: Field; color: FieldText; resize: vertical; }
  .row { display: flex; gap: .5rem; align-items: center; }
  button.act { font: inherit; padding: .35rem .8rem; border-radius: 6px; border: 1px solid var(--line);
               background: ButtonFace; color: ButtonText; cursor: pointer; }
  button.primary { background: var(--accent); border-color: var(--accent); color: white; }
  #status { margin-left: auto; color: var(--dim); }
  #status.err { color: #d33; }
  #status.draft { color: #c98a00; }
  .help { color: var(--dim); margin-top: 1.5rem; font-size: 14px; }
  kbd { font: 12px ui-monospace, monospace; border: 1px solid var(--line); border-radius: 4px; padding: 0 .3rem; }
</style>
</head>
<body>
<nav><h1 id="progress">Loading…</h1><div id="list"></div></nav>
<main>
  <h2 id="title"></h2>
  <div class="meta" id="meta"></div>
  <div class="player">
    <audio id="audio" controls></audio>
    <button class="act" id="back" title="Back 3 seconds">−3 s</button>
    <label>Speed <select id="rate"><option>0.75</option><option selected>1</option><option>1.25</option></select></label>
  </div>
  <textarea id="box" spellcheck="false" placeholder="Type what you hear…"></textarea>
  <div class="row">
    <button class="act" id="prev">← Previous</button>
    <button class="act primary" id="next">Save &amp; next →</button>
    <span id="status"></span>
  </div>
  <div class="help">
    <kbd>⌘</kbd>/<kbd>Ctrl</kbd>+<kbd>Enter</kbd> save &amp; next (accepts a draft as it is) ·
    <kbd>Esc</kbd> replay from the start · Previous or the list saves only what you edited.<br>
    An untyped clip opens with a speech-to-text draft: correct it to what you hear. Words as
    spoken; numbers either way ("seven fourteen" or "714"); best guess for unclear words.
    Clear the box if it is not a dispatch or you cannot make it out.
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
const fresh = c => !c.typed && !c.skipped;      // never saved: the box shows the draft, if any

function render() {
  const n = clips.filter(c => c.typed).length, k = clips.filter(c => c.skipped).length;
  $("progress").textContent = n + " of " + clips.length + " typed" + (k ? " · " + k + " skipped" : "");
  const list = $("list");
  list.replaceChildren(...clips.map((c, i) => {
    const b = document.createElement("button");
    b.className = (c.typed ? "typed " : "") + (i === cur ? "cur" : "");
    const mark = c.typed ? "✓" : c.skipped ? "–" : "·";
    for (const [cls, txt] of [["mark", mark], ["when", when(c)], ["dur", secs(c)]]) {
      const s = document.createElement("span"); s.className = cls; s.textContent = txt; b.append(s);
    }
    b.onclick = () => go(i);
    return b;
  }));
  list.children[cur]?.scrollIntoView({block: "nearest"});
}

// commit: Save & next, which also saves an untouched draft. Other moves save only edits.
async function save(commit) {
  if (cur < 0) return true;
  const c = clips[cur];
  if (!dirty && !(commit && fresh(c))) return true;
  try {
    const r = await fetch("refs/" + encodeURIComponent(c.id),
      {method: "PUT", headers: {"Content-Type": "text/plain; charset=utf-8"}, body: box.value});
    if (!r.ok) throw new Error(r.status + " " + (await r.text()).trim());
    Object.assign(c, await r.json(), {draft: null});
    dirty = false; box.classList.remove("draft"); status(c.typed ? "Saved" : "Saved empty (skipped)"); render();
    return true;
  } catch (e) { status("Not saved: " + e.message, "err"); return false; }
}

function show(c) {
  const draft = fresh(c) && c.draft;
  box.value = draft ? c.draft : c.text;
  box.classList.toggle("draft", !!draft);
  if (draft) status("Draft from a speech-to-text engine: correct it to what you hear", "draft");
  else status(c.typed ? "Saved" : c.skipped ? "Saved empty (skipped)" : "");
}

async function go(i, commit) {
  if (i < 0 || i >= clips.length || !(await save(commit))) return;
  cur = i;
  const c = clips[i];
  $("title").textContent = when(c);
  $("meta").textContent = [c.tag, secs(c), c.id].filter(Boolean).join(" · ");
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

function replay() { audio.currentTime = 0; audio.play(); }
box.addEventListener("input", () => { dirty = true; box.classList.remove("draft"); status("Unsaved"); });
async function next() {
  if (cur < clips.length - 1) return go(cur + 1, true);
  if (await save(true)) status("Saved · that was the last clip");
}
box.addEventListener("keydown", e => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) { e.preventDefault(); next(); }
});
document.addEventListener("keydown", e => { if (e.key === "Escape") { e.preventDefault(); replay(); } });
$("next").onclick = next;
$("prev").onclick = () => go(cur - 1);
$("back").onclick = () => { audio.currentTime = Math.max(0, audio.currentTime - 3); audio.play(); box.focus(); };
$("rate").onchange = () => { audio.playbackRate = audio.defaultPlaybackRate = +$("rate").value; box.focus(); };
window.addEventListener("beforeunload", e => { if (dirty) e.preventDefault(); });

fetch("api/clips").then(r => r.json()).then(list => {
  clips = list;
  const first = clips.findIndex(fresh);
  go(first < 0 ? 0 : first);
}).catch(e => status("Could not load the clip list: " + e.message, "err"));
</script>
</body>
</html>
"""
