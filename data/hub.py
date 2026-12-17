"""Share the built dataset through a Hugging Face dataset repo.

Ported idea: modded-nanogpt's data/cached_fineweb10B.py downloads pre-tokenized FineWeb from a Hugging Face
dataset repo, which saves about an hour of startup; nanochat's dataset.py downloads parquet shards on demand.
Here, prepare_data.py builds the data once, `push` uploads it, and every new GPU node runs `pull`, which
downloads the tokens and checks every file against checksums.json.

    hf auth login                                                  # once, on the machine that pushes
    python data/hub.py push --out data/mimir_nano --repo <user>/mimir-nano-data   # private unless --public
    python data/hub.py pull --repo <user>/mimir-nano-data --revision <commit> --out data/mimir_nano

A private repo needs a token on the pulling machine too. Before any --public push, check that every source's
licence allows redistributing it as tokens (see the card's licence table).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

# Hugging Face's high-performance transfer mode (hf_xet): all CPU cores and the full network for push and pull.
# Read when huggingface_hub and hf_xet load, so it is set before their imports below; an explicit setting wins.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

SKIP = {"checksums.json", "README.md", ".gitattributes"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def checksums(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): sha256(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name not in SKIP and ".cache" not in p.parts}


def verify(folder: Path) -> None:
    expected = json.loads((folder / "checksums.json").read_text())
    actual = checksums(folder)
    bad = sorted(k for k in expected if actual.get(k) != expected[k])
    if bad or set(actual) - set(expected):
        raise SystemExit(f"checksum mismatch: {bad or sorted(set(actual) - set(expected))}")
    print(f"verified {len(expected)} files in {folder}")


def card(manifest: dict) -> str:
    src = manifest["sources"]
    counts = json.dumps(manifest["counts"], indent=1)
    return f"""---
license: other
language: [da, en]
task_categories: [text-generation]
---
# mimir-nano-speedrun data

Tokenized training and validation data for mimir-nano-speedrun, built by `data/prepare_data.py`
(seed {manifest["seed"]}). Tokens are {manifest.get("token_dtype", "uint16")} ids of the Mimir v1.5-Micro tokenizer
in the HRM-Text data layout: `tokens.npy` plus `epoch_0/{{inst,resp}}_{{start,len}}.npy` per split.

| Source | Revision | Licence |
|---|---|---|
| Tokenizer: `{src["tokenizer"][0]}` | `{src["tokenizer"][1]}` | see its model card |
| Danish: `{src["da"][0]}` | `{src["da"][1]}` | mixed per subset, some CC BY-SA; see its card |
| English: `{src["en"][0]}` | `{src["en"][1]}` | ODC-By |

Chat format: Micro's `chat_template.jinja`, applied as DFM's `{src["format_code"][2]}` does (`{src["format_code"][0]}` at
`{src["format_code"][1]}`): an English row whose Sapient `condition` is not `direct` gets a system turn
`Task condition: <condition>`, and every Danish assistant turn is one example.

English files excluded, following DFM's Sapient policy: {", ".join(f"`{e}`" for e in manifest.get("english_excluded", []))}.

Counts:
```
{counts}
```
`checksums.json` holds the SHA-256 of every file; `python data/hub.py pull` checks them after download.
"""


def push(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    out = Path(args.out)
    manifest = json.loads((out / "manifest.json").read_text())
    (out / "checksums.json").write_text(json.dumps(checksums(out), indent=1))
    (out / "README.md").write_text(card(manifest), encoding="utf-8")
    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    info = api.upload_folder(folder_path=str(out), repo_id=args.repo, repo_type="dataset",
                             commit_message="mimir-nano-speedrun data", ignore_patterns=[".cache/*"])
    print(f"pushed to {args.repo} at commit {info.oid}. Pin this commit in `pull --revision`.")


def pull(args: argparse.Namespace) -> None:
    from huggingface_hub import snapshot_download

    out = Path(args.out)
    snapshot_download(args.repo, repo_type="dataset", revision=args.revision, local_dir=str(out))
    verify(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("push")
    p.add_argument("--out", default="data/mimir_nano")
    p.add_argument("--repo", required=True)
    p.add_argument("--public", action="store_true", help="only after checking every source's licence")
    q = sub.add_parser("pull")
    q.add_argument("--repo", required=True)
    q.add_argument("--revision", required=True, help="the commit printed by push; pins the exact data")
    q.add_argument("--out", default="data/mimir_nano")
    args = parser.parse_args()
    push(args) if args.cmd == "push" else pull(args)


if __name__ == "__main__":
    main()
