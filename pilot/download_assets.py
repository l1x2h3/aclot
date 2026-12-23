#!/usr/bin/env python3
"""Download the pilot's external assets into $ACLOT_ROOT (default ~/aclot-data; data + model kept off the code volume).

  * WiCE dataset   : GitHub repo ryokamoi/wice, fetched file-by-file through raw.githubusercontent.com
                     (github.com itself is unreachable from this server), verified by git blob sha1.
  * Frozen NLI model: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli through hf-mirror.com,
                     verified by the LFS sha256 from the hub API.

Usage:  python download_assets.py wice|model|all
Nothing is re-downloaded when the local file already passes its hash check.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))    # data and model root: override with the environment variable ACLOT_ROOT
WICE_REPO = "ryokamoi/wice"
MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
MIRROR = "https://hf-mirror.com"
WICE_FILES = ["README.md", "LICENSE.md", "data/README.md"] + [
    f"data/entailment_retrieval/{kind}/{split}.jsonl" for kind in ("claim", "subclaim") for split in ("train", "dev", "test")
] + [f"data/non_supported_tokens/{split}.jsonl" for split in ("train", "dev", "test")]
MODEL_FILES = [
    "config.json",
    "model.safetensors",
    "spm.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "added_tokens.json",
]


def http_json(url, tries=6):
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=40) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001 - retry on any transport error
            last = e
            time.sleep(3)
    raise RuntimeError(f"cannot fetch {url}: {last}")


def git_blob_sha1(path):
    data = open(path, "rb").read()
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def curl(url, out, tries=40):
    """Resumable download; returns when the file is complete."""
    part = out + ".part"
    for attempt in range(tries):
        rc = subprocess.call(
            ["curl", "-sS", "-L", "-C", "-", "--connect-timeout", "20",
             "--speed-time", "60", "--speed-limit", "20000", "-o", part, url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if rc == 0:
            return
        time.sleep(min(30, 3 + 3 * attempt))
    raise RuntimeError(f"download failed after {tries} tries: {url}")


def fetch(url, out, digest, kind):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):
        ok = (git_blob_sha1(out) if kind == "git" else sha256(out)) == digest
        print(f"  ok      {os.path.relpath(out, ROOT)} ({os.path.getsize(out)/1e6:.1f} MB, verified)", flush=True)
        return ok
    t0 = time.time()
    curl(url, out)  # curl() itself writes to <out>.part
    part = out + ".part"
    got = git_blob_sha1(part) if kind == "git" else sha256(part)
    if got != digest:
        os.remove(part)
        print(f"  BAD HASH {out}: {got} != {digest}", flush=True)
        return False
    os.rename(part, out)
    mb = os.path.getsize(out) / 1e6
    print(f"  fetched {os.path.relpath(out, ROOT)} ({mb:.1f} MB, {time.time()-t0:.0f}s, verified)", flush=True)
    return True


def download_wice():
    tree = http_json(f"https://api.github.com/repos/{WICE_REPO}/git/trees/HEAD?recursive=1")["tree"]
    shas = {e["path"]: e["sha"] for e in tree if e["type"] == "blob"}
    results = []
    for path in WICE_FILES:
        url = f"https://raw.githubusercontent.com/{WICE_REPO}/main/{path}"
        results.append(fetch(url, os.path.join(ROOT, "data", "wice", path), shas[path], "git"))
    return all(results)


def download_model():
    info = http_json(f"{MIRROR}/api/models/{MODEL_ID}?blobs=true")
    meta = {}
    for f in info["siblings"]:
        name = f["rfilename"]
        if name in MODEL_FILES:
            lfs = f.get("lfs") or {}
            meta[name] = lfs.get("sha256") or ("size=" + str(f.get("size")))
    results = []
    for name in MODEL_FILES:
        if name not in meta:
            print(f"  skip    {name} (not in repo)", flush=True)
            continue
        url = f"{MIRROR}/{MODEL_ID}/resolve/{info['sha']}/{name}"
        out = os.path.join(ROOT, "models", MODEL_ID.split("/")[-1], name)
        if meta[name].startswith("size="):
            # non-LFS file: no published digest, check the size only
            os.makedirs(os.path.dirname(out), exist_ok=True)
            size = int(meta[name][5:])
            if not (os.path.exists(out) and os.path.getsize(out) == size):
                curl(url, out)
                os.replace(out + ".part", out)
            ok = os.path.getsize(out) == size
            print(f"  {'ok' if ok else 'BAD SIZE'}      {os.path.relpath(out, ROOT)} ({size/1e3:.1f} kB)", flush=True)
            results.append(ok)
        else:
            results.append(fetch(url, out, meta[name], "sha256"))
    with open(os.path.join(ROOT, "models", MODEL_ID.split("/")[-1], "SOURCE.json"), "w") as f:
        json.dump({"repo": MODEL_ID, "revision": info["sha"], "mirror": MIRROR,
                   "files": meta, "fetched": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    return all(results)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    for arg in sys.argv[2:]:
        if arg.startswith("--model="):          # e.g. --model=MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
            globals()["MODEL_ID"] = arg.split("=", 1)[1]
    ok = True
    if what in ("wice", "all"):
        print("== WiCE", flush=True)
        ok &= download_wice()
    if what in ("model", "all"):
        print("== NLI model", flush=True)
        ok &= download_model()
    print("ALL DONE" if ok else "FAILED", flush=True)
    sys.exit(0 if ok else 1)
