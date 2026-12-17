import importlib.util
import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, DATA / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = load("prepare_data")
hub = load("hub")


def test_english_exclusions_and_families():
    listing = [
        ("README.md", 1),
        ("data/gsm8k_train.jsonl", 10),
        ("data/Platypus/reclor.jsonl", 5),
        ("data/Platypus/scibench.jsonl", 5),
        ("data/Platypus/scienceqa.jsonl", 5),
        ("data/Platypus/theoremqa.jsonl", 7),
        ("data_clustered/flan/cot_fsopt_data__cot_gsm8k.parquet", 100),
        ("data_clustered/tasksource/CONDAQA.parquet", 50),
        ("data_clustered/SYNTH/part-0.parquet", 20),
        ("data_clustered/SYNTH/part-1.parquet", 30),
    ]
    families = prep.english_families(listing)
    assert families == {
        "data/gsm8k_train.jsonl": [("data/gsm8k_train.jsonl", 10)],
        "data/Platypus": [("data/Platypus/theoremqa.jsonl", 7)],
        "data_clustered/SYNTH": [("data_clustered/SYNTH/part-0.parquet", 20), ("data_clustered/SYNTH/part-1.parquet", 30)],
    }


def test_chat_format_follows_dfm():
    """Micro's template and tokenizer (downloaded once, then cached): a non-direct condition becomes a system turn,
    content is trimmed, the reply ends with <turn|> and a newline, and each Danish assistant turn is an example."""
    jinja2 = pytest.importorskip("jinja2")
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    try:
        tok = Tokenizer.from_file(hf_hub_download(prep.MICRO[0], "tokenizer.json", revision=prep.MICRO[1]))
        tpl = Path(hf_hub_download(prep.MICRO[0], "chat_template.jinja", revision=prep.MICRO[1])).read_text(encoding="utf-8")
    except Exception as e:  # offline and not cached
        pytest.skip(f"Micro's tokenizer is not available: {e}")
    template = jinja2.Environment().from_string(tpl)

    cot = prep.english_examples({"condition": "noisy,cot", "instruction": " Q? ", "response": " A. "})
    direct = prep.english_examples({"condition": "direct", "instruction": "Q?", "response": "A."})
    assert prep.render(template, cot[0][1], True) == \
        "<bos><|turn>system\nTask condition: noisy,cot<turn|>\n<|turn>user\nQ?<turn|>\n<|turn>model\n"
    assert prep.render(template, direct[0][1], True) == "<bos><|turn>user\nQ?<turn|>\n<|turn>model\n"
    (pre, reply), = prep.tokenize_examples(tok, template, direct)
    assert tok.decode(pre + reply, skip_special_tokens=False) == "<bos><|turn>user\nQ?<turn|>\n<|turn>model\nA.<turn|>\n"
    assert tok.decode(reply, skip_special_tokens=False) == "A.<turn|>\n"

    talk = {"id": "d1", "messages": [{"role": "user", "content": "Hej"}, {"role": "assistant", "content": "Hej!"},
                                     {"role": "user", "content": "Mere"}, {"role": "assistant", "content": "Ja."}]}
    turns = prep.danish_examples(talk)
    assert [(doc, len(prompt), reply["content"]) for doc, prompt, reply in turns] == [("d1", 1, "Hej!"), ("d1", 3, "Ja.")]


def test_checksums_catch_changed_and_extra_files(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train" / "tokens.npy").write_bytes(b"abc")
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / "checksums.json").write_text(json.dumps(hub.checksums(tmp_path)))
    hub.verify(tmp_path)
    (tmp_path / "train" / "tokens.npy").write_bytes(b"abd")
    with pytest.raises(SystemExit):
        hub.verify(tmp_path)
    (tmp_path / "train" / "tokens.npy").write_bytes(b"abc")
    (tmp_path / "extra.bin").write_bytes(b"x")
    with pytest.raises(SystemExit):
        hub.verify(tmp_path)
