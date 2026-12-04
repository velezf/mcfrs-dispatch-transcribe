"""Download files of a Hugging Face model repository at a pinned revision (stdlib only).

    python3 infra/aws/hf_fetch.py REPO REVISION DEST [FILE ...]

With no FILE, every file of the repository at that revision. A file already in DEST
with the expected size is skipped, so the setup scripts can be run again. Revisions
are pinned in infra/aws/versions.env.
"""
import json
import pathlib
import sys
import urllib.parse
import urllib.request

API = "https://huggingface.co/api/models/%s/tree/%s?recursive=1"
FILE = "https://huggingface.co/%s/resolve/%s/%s"
CHUNK = 8 * 1024 * 1024


def listing(repo, rev):
    """{path: size} of every file in the repository at the revision."""
    with urllib.request.urlopen(API % (repo, rev), timeout=60) as r:
        entries = json.load(r)
    return {e["path"]: (e.get("lfs") or {}).get("size", e.get("size")) for e in entries if e.get("type") == "file"}


def fetch(repo, rev, dest, names=None):
    files = listing(repo, rev)
    wanted = names or sorted(files)
    missing = [n for n in wanted if n not in files]
    if missing:
        raise SystemExit("hf_fetch: not in %s@%s: %s" % (repo, rev[:10], ", ".join(missing)))
    dest = pathlib.Path(dest)
    for name in wanted:
        size, target = files[name], dest / name
        if target.is_file() and target.stat().st_size == size:
            print("hf_fetch: have %s (%d bytes)" % (target, size))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        url = FILE % (repo, rev, urllib.parse.quote(name))
        with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as out:
            while True:
                block = r.read(CHUNK)
                if not block:
                    break
                out.write(block)
        got = part.stat().st_size
        if size is not None and got != size:
            part.unlink()
            raise SystemExit("hf_fetch: %s: got %d bytes, expected %d" % (name, got, size))
        part.replace(target)
        print("hf_fetch: got %s (%d bytes)" % (target, got))


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__.strip())
    repo, rev, dest, names = argv[0], argv[1], argv[2], argv[3:]
    fetch(repo, rev, dest, names or None)


if __name__ == "__main__":
    main(sys.argv[1:])
