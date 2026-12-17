"""Build the fixed speedrun dataset from public sources at pinned revisions.

Writes the HRM-Text / data_io layout that train_hrm.py reads:
    <out>/train/tokens.npy, <out>/train/epoch_0/{inst_start,inst_len,resp_start,resp_len}.npy, metadata.json
    <out>/val/   (same layout)
    <out>/manifest.json   sources, revisions, seed, counts
    <out>/ids_train.txt, <out>/ids_val.txt   document IDs, so the split can be published without the text

Sources (mixed about 50/50 by tokens):
    Danish:  danish-foundation-models/danish-dyna-instruct   (mixed open licences, some CC BY-SA)
    English: sapientinc/HRM-Text-data-io-cleaned-20260515     (ODC-By), after DFM's source exclusions
Tokenizer: Mimir v1.5-Micro's 65,536-entry tokenizer. Tokens are stored as uint16, which holds every id of a
65,536-entry vocabulary.

Format: DFM's chat-template tokenizer (HRM-Text scripts/tokenize_chat_template.py at DFM_FORMAT, the path DFM
documents for its Gemma-format data since DFM6), with the chat template shipped in Micro's repo. Each example is
rendered twice: the prompt with the generation prompt, and the whole conversation. Both are tokenized, and the
reply is the whole conversation's tokens after the prompt's. An English row whose `condition` is not "direct"
gets a system turn "Task condition: <condition>" before the user turn, as in DFM's training data; a direct row
has no system turn, so a plain chat prompt reads as "direct". A Danish conversation gives one example per
assistant turn with content, with the turns before it as the prompt.

English exclusions follow DFM's Sapient policy (HRM-Text wiki, data-mix-policy/sapient-cleaned-policy.md and
source-filtering.md): ReClor, SciBench, ScienceQA, FLAN and Tasksource. DFM drops "most" FLAN and Tasksource
and allows a few families back; we drop both families whole, which is simpler and stricter. The remaining
source families are interleaved with probabilities proportional to their file sizes at the pinned revision,
a rough proxy for tokens (JSONL files are uncompressed, Parquet files compressed).

Build once, then share it with data/hub.py so new GPU nodes download the tokens instead of rebuilding.
Memory: five English families store Parquet row groups of 0.9-2.4 GB uncompressed (acereason, ampsmathematica,
openmathinstruct2, openthoughts2, textbookreasoning); the streams decode 1,024 rows at a time instead. The full build
peaked at 13.2 GB of working set (sampled every 30 s) and took 83 minutes (one run, 11 Dec 2026, a 31.5 GB Windows PC on Wi-Fi), most of it in the
shuffle buffers of 10,000 rows for each of about 30 sources.

Every example becomes (prefix, target): the prefix is the rendered prompt; the target is the model reply, its
end-of-turn token and the newline after it. Loss is on the target only.

    python data/prepare_data.py --out data/mimir_nano --tokens-per-language 750000000
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

MICRO = ("danish-foundation-models/DFM-Mimir-v1.5-Micro", "8a6ff8b0d786be9b65370191090709411bde5d33")
DANISH = ("danish-foundation-models/danish-dyna-instruct", "9904a618908ffd1ebe986c46d2a2fdf459f83d75")
ENGLISH = ("sapientinc/HRM-Text-data-io-cleaned-20260515", "f033bc0e1a81634385093afc60445a52a7ade64a")
ENGLISH_EXCLUDE = ("data_clustered/flan/", "data_clustered/tasksource/",
                   "data/Platypus/reclor.jsonl", "data/Platypus/scibench.jsonl", "data/Platypus/scienceqa.jsonl")
DFM_FORMAT = ("schneiderkamplab/HRM-Text", "f9b588f8c25586a6f5e80ef8242a1d6dd5e881d3",
              "scripts/tokenize_chat_template.py")  # the DFM code this format follows; last changed 5 Sep 2026
MAX_SEQ_LEN = 4096  # inputs per example after the shift must be <= MAX_SEQ_LEN - 1, as in HRM-Text

Example = tuple[str, list[dict], dict]  # (document id, prompt messages, assistant message)


def english_examples(row: dict) -> list[Example]:
    """DFM's hrm_row_to_messages: a non-direct condition becomes a system turn."""
    condition, instruction = str(row.get("condition") or "direct"), str(row.get("instruction") or "")
    response = str(row.get("response") or "")
    messages = [{"role": "system", "content": f"Task condition: {condition.strip()}"}] \
        if condition.strip() and condition != "direct" else []
    key = hashlib.sha1((instruction + "\x00" + response).encode("utf-8")).hexdigest()
    return [(f"sapient-{key}", messages + [{"role": "user", "content": instruction}],
             {"role": "assistant", "content": response})]


def danish_examples(row: dict) -> list[Example]:
    """DFM's examples_from_messages: one example per assistant turn with content. All turns of a conversation
    share its document id, so the train/val split keeps them together."""
    history, examples = [], []
    for m in row["messages"]:
        message = {"role": m["role"] or "user", "content": m.get("content") or ""}
        if message["role"] == "assistant" and message["content"].strip():
            examples.append((row["id"], list(history), message))
        history.append(message)
    return examples


def render(template, messages: list[dict], add_generation_prompt: bool) -> str:
    return template.render(messages=messages, tools=[], add_generation_prompt=add_generation_prompt,
                           enable_thinking=False, bos_token="<bos>", eos_token="<eos>")


def tokenize_examples(tokenizer, template, batch: list[Example]) -> list[tuple[list[int], list[int]] | None]:
    """DFM's tokenize_example: the reply is the whole conversation's tokens after the prompt's. None where the
    prompt is empty, the prompt's tokens are not a prefix of the whole, or the reply has fewer than 2 tokens."""
    texts = [render(template, prompt, True) for _, prompt, _ in batch]
    texts += [render(template, prompt + [reply], False) for _, prompt, reply in batch]
    encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
    out = []
    for (_, prompt, _), pre, full in zip(batch, encoded[: len(batch)], encoded[len(batch):]):
        pre, full = pre.ids, full.ids
        ok = prompt and pre and full[: len(pre)] == pre and len(full) - len(pre) >= 2
        out.append((pre, full[len(pre):]) if ok else None)
    return out


def english_families(listing: list[tuple[str, int]]) -> dict[str, list[tuple[str, int]]]:
    """Group the English repo's data files into source families, after the exclusions. A family is a folder
    under data_clustered/, data/Platypus, or one top-level data/*.jsonl file."""
    families: dict[str, list[tuple[str, int]]] = {}
    for path, size in listing:
        if not path.endswith((".jsonl", ".parquet")) or path.startswith(ENGLISH_EXCLUDE):
            continue
        parts = path.split("/")
        family = "/".join(parts[:2]) if len(parts) > 2 else path
        families.setdefault(family, []).append((path, size))
    return families


def english_stream(seed: int, buffer: int):
    """One stream over the allowed English families, each shuffled, interleaved by file size."""
    from datasets import interleave_datasets, load_dataset
    from huggingface_hub import HfApi

    repo, revision = ENGLISH
    listing = [(f.path, f.size) for f in HfApi().list_repo_tree(repo, repo_type="dataset", revision=revision,
                                                                 recursive=True) if getattr(f, "size", None)]
    families = english_families(listing)
    streams, sizes = [], []
    for name, files in sorted(families.items()):
        fmt = "json" if files[0][0].endswith(".jsonl") else "parquet"
        urls = [f"hf://datasets/{repo}@{revision}/{path}" for path, _ in files]
        # Parquet: decode 1,024 rows at a time, not a whole row group (up to 2.4 GB); the rows and their order stay the same
        stream = load_dataset(fmt, data_files=urls, split="train", streaming=True,
                              **({"batch_size": 1024} if fmt == "parquet" else {}))
        stream = stream.map(lambda r: {"condition": r.get("condition"), "instruction": r["instruction"],
                                       "response": r["response"]}, remove_columns=list(stream.column_names or []))
        streams.append(stream.shuffle(seed=seed, buffer_size=buffer))
        sizes.append(sum(size for _, size in files))
    weights = [s / sum(sizes) for s in sizes]
    mix = {name: round(w, 5) for name, w in zip(sorted(families), weights)}
    return interleave_datasets(streams, probabilities=weights, seed=seed), mix


def is_val(doc_id: str, val_permille: int) -> bool:
    return int(hashlib.sha1(doc_id.encode("utf-8")).hexdigest()[:8], 16) % 1000 < val_permille


class SplitWriter:
    """Appends tokens to a raw file and keeps the index arrays; converts to .npy at the end."""

    def __init__(self, directory: Path):
        self.dir = directory
        (directory / "epoch_0").mkdir(parents=True, exist_ok=True)
        self.raw = open(directory / "tokens.raw", "wb")
        self.offset = 0
        self.index = {k: [] for k in ("inst_start", "inst_len", "resp_start", "resp_len")}
        self.ids: list[str] = []

    def add(self, doc_id: str, prefix: list[int], target: list[int]) -> None:
        self.raw.write(np.asarray(prefix + target, dtype=np.uint16).tobytes())
        self.index["inst_start"].append(self.offset)
        self.index["inst_len"].append(len(prefix))
        self.index["resp_start"].append(self.offset + len(prefix))
        self.index["resp_len"].append(len(target))
        self.offset += len(prefix) + len(target)
        self.ids.append(doc_id)

    def close(self, tokenizer_info: dict) -> None:
        self.raw.close()
        raw_path = self.dir / "tokens.raw"
        tokens = np.lib.format.open_memmap(self.dir / "tokens.npy", mode="w+", dtype=np.uint16, shape=(self.offset,))
        source = np.memmap(raw_path, dtype=np.uint16, mode="r", shape=(self.offset,))
        for start in range(0, self.offset, 1 << 26):
            tokens[start: start + (1 << 26)] = source[start: start + (1 << 26)]
        tokens.flush()
        del tokens, source
        raw_path.unlink()
        for k, v in self.index.items():
            np.save(self.dir / "epoch_0" / f"{k}.npy", np.asarray(v, dtype=np.int64))
        meta = dict(tokenizer_info=tokenizer_info, max_seq_len=MAX_SEQ_LEN, total_length=self.offset)
        (self.dir / "metadata.json").write_text(json.dumps(meta, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/mimir_nano")
    parser.add_argument("--tokens-per-language", type=int, default=750_000_000, help="training tokens per language")
    parser.add_argument("--val-permille", type=int, default=5, help="share of documents held out, per thousand")
    parser.add_argument("--val-tokens-per-language", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shuffle-buffer", type=int, default=10_000)
    args = parser.parse_args()

    import jinja2
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(hf_hub_download(MICRO[0], "tokenizer.json", revision=MICRO[1]))
    template_text = Path(hf_hub_download(MICRO[0], "chat_template.jinja", revision=MICRO[1])).read_text(encoding="utf-8")
    template = jinja2.Environment().from_string(template_text)
    tokenizer_info = dict(vocab_size=tokenizer.get_vocab_size(), tokenizer=MICRO[0], revision=MICRO[1],
                          template="dfm-chat-template-v1", chat_template="chat_template.jinja",
                          chat_template_sha256=hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
                          enable_thinking=False, format_code=dict(zip(("repo", "commit", "path"), DFM_FORMAT)))
    if tokenizer_info["vocab_size"] > 1 << 16:
        raise SystemExit("token ids would not fit in uint16")

    out = Path(args.out)
    writers = {"train": SplitWriter(out / "train"), "val": SplitWriter(out / "val")}
    counts = {}
    english, english_mix = english_stream(args.seed, args.shuffle_buffer)
    danish = load_dataset(DANISH[0], split="train", streaming=True, revision=DANISH[1])
    danish = danish.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer)
    for language, stream, to_examples in (("da", danish, danish_examples), ("en", english, english_examples)):
        quota = {"train": args.tokens_per_language, "val": args.val_tokens_per_language}
        tokens = {"train": 0, "val": 0}
        stats = dict(examples={"train": 0, "val": 0}, skipped_format=0, skipped_length=0, conditions={},
                     replies_with_think_tag=0)
        batch: list[Example] = []

        def flush() -> None:
            for (doc_id, _, _), pair in zip(batch, tokenize_examples(tokenizer, template, batch)):
                split = "val" if is_val(doc_id, args.val_permille) else "train"
                if tokens[split] >= quota[split]:
                    continue
                if pair is None:
                    stats["skipped_format"] += 1
                    continue
                pre, tgt = pair
                if len(pre) + len(tgt) - 1 > MAX_SEQ_LEN - 1:
                    stats["skipped_length"] += 1
                    continue
                writers[split].add(doc_id, pre, tgt)
                tokens[split] += len(pre) + len(tgt)
                stats["examples"][split] += 1
            batch.clear()

        for row in stream:
            examples = to_examples(row)
            if not examples:
                stats["skipped_format"] += 1
                continue
            split = "val" if is_val(examples[0][0], args.val_permille) else "train"
            if tokens[split] >= quota[split]:
                continue  # this split is full; skip without tokenizing
            if language == "en":
                condition = str(row.get("condition") or "direct")
                stats["conditions"][condition] = stats["conditions"].get(condition, 0) + 1
            stats["replies_with_think_tag"] += sum("<think>" in reply["content"] for _, _, reply in examples)
            batch.extend(examples)
            if len(batch) >= 1024:
                flush()
                if all(tokens[s] >= quota[s] for s in tokens):
                    break
        if batch:
            flush()
        counts[language] = dict(tokens=tokens, **stats)
        print(language, json.dumps(counts[language]), flush=True)

    for split, writer in writers.items():
        writer.close(tokenizer_info)
        (out / f"ids_{split}.txt").write_text("\n".join(writer.ids) + "\n", encoding="utf-8")
    manifest = dict(sources=dict(tokenizer=MICRO, da=DANISH, en=ENGLISH, format_code=DFM_FORMAT), seed=args.seed,
                    english_excluded=list(ENGLISH_EXCLUDE), english_family_weights=english_mix, token_dtype="uint16",
                    shuffle_buffer=args.shuffle_buffer, val_permille=args.val_permille,
                    tokens_per_language=args.tokens_per_language,
                    val_tokens_per_language=args.val_tokens_per_language, counts=counts)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
