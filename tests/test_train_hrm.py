"""CPU tests for train_hrm.py and tools/pvalue.py:  python -m pytest tests -q"""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_hrm as th  # noqa: E402
from tools import pvalue  # noqa: E402

TINY = dict(vocab_size=256, hidden_size=64, num_heads=2, layers_per_stack=2, H_cycles=2, L_cycles=2,
            max_seq_len=128, pack_tokens=128, micro_batch_tokens=128, global_batch_tokens=128, compile=False,
            attn_backend="dense", val_every=0, min_warmup_steps=1)


def tiny(**overrides) -> th.Hyperparameters:
    return replace(th.Hyperparameters(), **(TINY | overrides))


def write_dataset(path: Path, examples: list[tuple[list[int], list[int]]]) -> None:
    (path / "epoch_0").mkdir(parents=True)
    tokens, index = [], {k: [] for k in ("inst_start", "inst_len", "resp_start", "resp_len")}
    for prefix, target in examples:
        index["inst_start"].append(len(tokens))
        index["inst_len"].append(len(prefix))
        index["resp_start"].append(len(tokens) + len(prefix))
        index["resp_len"].append(len(target))
        tokens += prefix + target
    np.save(path / "tokens.npy", np.asarray(tokens, dtype=np.int32))
    for k, v in index.items():
        np.save(path / "epoch_0" / f"{k}.npy", np.asarray(v, dtype=np.int64))
    (path / "metadata.json").write_text(json.dumps(dict(max_seq_len=128, total_length=len(tokens))))


def random_examples(n: int, seed: int) -> list[tuple[list[int], list[int]]]:
    rng = np.random.default_rng(seed)
    return [(rng.integers(3, 256, rng.integers(2, 20)).tolist(), rng.integers(3, 256, rng.integers(2, 20)).tolist())
            for _ in range(n)]


def test_prefixlm_mask_rule():
    # doc 0: prefix 2 + target 2, doc 1: prefix 1 + target 1
    doc = torch.tensor([0, 0, 0, 0, 1, 1])
    pre = torch.tensor([True, True, False, False, True, False])
    m = th.prefixlm_mask(doc, pre, "dense").int().tolist()
    assert m == [[1, 1, 0, 0, 0, 0],   # prefix sees the whole prefix (bidirectional), not the target
                 [1, 1, 0, 0, 0, 0],
                 [1, 1, 1, 0, 0, 0],   # targets are causal over everything before them
                 [1, 1, 1, 1, 0, 0],
                 [0, 0, 0, 0, 1, 0],   # documents never see each other
                 [0, 0, 0, 0, 1, 1]]


def test_packing_shift_and_labels(tmp_path):
    write_dataset(tmp_path, [([10, 11, 12], [20, 21]), ([30], [40, 41, 42])])
    ds = th.PackedDataset(str(tmp_path), pack_tokens=16, seed=0, shuffle=False)
    mb = ds.materialize(ds.pack(0)[:1])
    n0, n1 = 3 + 2 - 1, 1 + 3 - 1
    assert mb.inputs[:n0].tolist() == [10, 11, 12, 20]
    assert mb.labels[:n0].tolist() == [th.IGNORE, th.IGNORE, 20, 21]  # last prefix token predicts first target
    assert mb.inputs[n0:n0 + n1].tolist() == [30, 40, 41]
    assert mb.labels[n0:n0 + n1].tolist() == [40, 41, 42]
    assert mb.position_ids[:n0 + n1].tolist() == [0, 1, 2, 3, 0, 1, 2]
    assert mb.is_prefix[:n0 + n1].tolist() == [True, True, True, False, True, False, False]
    assert (mb.labels[n0 + n1:] == th.IGNORE).all() and (mb.doc_ids[n0 + n1:] == 2).all()
    assert (mb.is_prefix | mb.position_ids.gt(0)).sum() == n0 + n1  # real tokens, as counted in main()
    assert mb.labels.ne(th.IGNORE).sum() == 5  # target tokens


def test_fa3_lengths_describe_the_same_mask(tmp_path):
    # FlashAttention 3 gets document lengths instead of a mask: they must give the PrefixLM rule exactly
    write_dataset(tmp_path, random_examples(40, seed=8))
    ds = th.PackedDataset(str(tmp_path), pack_tokens=64, seed=0, shuffle=True)
    mb = ds.materialize(ds.pack(0)[:3])
    total, n, max_prompt, max_reply, max_doc = mb.seq_scalars.tolist()
    prompt, reply, cu = mb.seqs[0, :n], mb.seqs[1, :n], mb.seqs[2, :n + 1]
    assert total == int((mb.is_prefix | mb.position_ids.gt(0)).sum()) == int(cu[-1])  # padding all at the end
    assert (max_prompt, max_reply, max_doc) == (int(prompt.max()), int(reply.max()), int((prompt + reply).max()))
    rule = torch.zeros(total, total, dtype=torch.bool)
    for start, p, r in zip(cu[:-1].tolist(), prompt.tolist(), reply.tolist()):
        for j in range(p + r):
            keys = range(p) if j < p else range(j + 1)  # prompt: the whole prompt; reply: causal over the document
            rule[start + j, [start + key for key in keys]] = True
    mask = th.prefixlm_mask(mb.doc_ids, mb.is_prefix, "dense")
    assert torch.equal(mask[:total, :total], rule)


@pytest.mark.skipif(not torch.cuda.is_available() or th.maybe_contiguous is None, reason="needs a GPU with FlashAttention 3")
def test_fa3_matches_dense_attention(tmp_path):
    # Through the model's own attention layer, so FlashAttention 3 sees what training feeds it: q and k after
    # RoPE, v a strided view of the fused projection (DFM's layers.py passes the same layout)
    write_dataset(tmp_path, random_examples(40, seed=8))
    ds = th.PackedDataset(str(tmp_path), pack_tokens=128, seed=0, shuffle=True)
    mb, meta = th.to_device(ds.materialize(ds.pack(0)[:2]), torch.device("cuda"), "fa3")
    total, T, d = int(mb.seq_scalars[0]), mb.inputs.shape[0], 256
    torch.manual_seed(0)
    attn = th.Attention(d, 2, d ** -0.5, d ** -0.5).cuda().to(torch.bfloat16)  # head size 128, as in the model
    rotary = th.Rotary(128, 128, 10000.0).cuda()
    cos, sin = rotary.cos[mb.position_ids], rotary.sin[mb.position_ids]
    x = torch.randn(T, d, device="cuda", dtype=torch.bfloat16)
    dout = torch.randn_like(x)
    dout[total:] = 0  # padding rows take no gradient in either path
    runs = []
    for mask in (meta, th.prefixlm_mask(mb.doc_ids, mb.is_prefix, "dense")):
        xi = x.clone().requires_grad_()
        y = attn(xi, cos, sin, mask)
        dx, *weight_grads = torch.autograd.grad(y, [xi, *attn.parameters()], dout)
        runs.append([y[:total], dx[:total], *weight_grads])
    errors = [float((a - b).float().abs().max() / b.float().abs().max()) for a, b in zip(*(map(torch.Tensor.detach, r) for r in runs))]
    print("fa3 against dense, relative max error (output, dx, weight grads):", errors)  # read in fa3_parity.txt
    assert max(errors) < 3e-2, errors


def test_prepacked_epoch_matches_lazy_packing(tmp_path):
    write_dataset(tmp_path, random_examples(200, seed=5))
    lazy = th.PackedDataset(str(tmp_path), pack_tokens=64, seed=0, shuffle=True)
    eager = th.PackedDataset(str(tmp_path), pack_tokens=64, seed=0, shuffle=True)
    eager.prepacked[0] = eager.pack(0)
    n = len(lazy.pack(0)) + 5  # runs into the second epoch
    a, b = lazy.global_packs(), eager.global_packs()
    assert [next(a) for _ in range(n)] == [next(b) for _ in range(n)]


def test_background_loader_gives_the_same_batches(tmp_path):
    # The background worker (used on GPUs) must not change the data or its order, into the second epoch
    write_dataset(tmp_path, random_examples(120, seed=7))
    ds = th.PackedDataset(str(tmp_path), pack_tokens=64, seed=0, shuffle=True)
    ds.prepacked[0] = ds.pack(0)
    n = len(ds.pack(0)) // 2 + 3
    direct = ds.stream(1, 2, 4, 2)
    loader = th.batch_loader(ds, 1, 2, 4, 2, background=True, pin=False)
    for _ in range(n):
        a, b = next(direct), next(loader)
        assert all(torch.equal(x, y) for x, y in zip((a.inputs, a.labels, a.position_ids, a.doc_ids, a.is_prefix),
                                                     (b.inputs, b.labels, b.position_ids, b.doc_ids, b.is_prefix)))


def test_step_data_independent_of_gpus_and_micro_batches(tmp_path):
    # The packs an optimizer step trains on must not depend on GPU count or micro-batch size
    write_dataset(tmp_path, random_examples(300, seed=4))
    ds = th.PackedDataset(str(tmp_path), pack_tokens=64, seed=0, shuffle=True)
    packs_per_step, steps = 8, 3

    def step_examples(world: int, packs_per_micro: int) -> list[list[int]]:
        per_step = []
        streams = [ds.rank_micro_packs(r, world, packs_per_step, packs_per_micro) for r in range(world)]
        accum = packs_per_step // (world * packs_per_micro)
        for _ in range(steps):
            examples = [i for s in streams for _ in range(accum) for pack in next(s) for i in pack]
            per_step.append(sorted(examples))
        return per_step

    reference = step_examples(1, 8)
    for world, packs_per_micro in ((1, 1), (2, 2), (4, 1), (8, 1)):
        assert step_examples(world, packs_per_micro) == reference


def test_lr_rule_and_schedules():
    hp = th.Hyperparameters()
    assert th.backward_call_counts(3, 5, 2) == (1, 1)
    assert th.backward_call_counts(3, 5, 18) == (3, 15)
    sqrt, linear = th.group_lr_scales(hp, 18), th.group_lr_scales(replace(hp, lr_auto_scaling="linear"), 18)
    assert math.isclose(sqrt["L"], 15 ** -0.5) and math.isclose(linear["L"], 1 / 15)
    assert sqrt["embed"] == sqrt["head"] == 1.0
    total = 3814  # steps count from 1 to total, as in DFM: the last update lands exactly on the floor
    assert th.bp_steps_at(hp, 1, total) == 2 and th.bp_steps_at(hp, total, total) == 18
    assert math.isclose(th.lr_at(hp, 0, total), hp.lr * hp.lr_min_ratio)
    assert th.lr_at(hp, 1, total) < hp.lr  # still warming up
    assert math.isclose(th.lr_at(hp, 1000, total), hp.lr)  # flat middle
    assert math.isclose(th.lr_at(hp, total, total), hp.lr * hp.lr_min_ratio)


def test_optimizer_state_exists_before_training_and_keeps_the_ema():
    torch.manual_seed(0)
    model = th.HRM(tiny())
    opt = th.AdamATan2(th.param_groups(model), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1, ema_decay=0.5)
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    assert all(set(opt.state[p]) == {"step", "m", "v", "ema"} for p in model.parameters())  # nothing left for step 1
    T = 32
    mask = th.prefixlm_mask(torch.zeros(T, dtype=torch.int32), torch.zeros(T, dtype=torch.bool), "dense")
    loss, _ = model(torch.randint(3, 256, (T,)), torch.randint(3, 256, (T,)), torch.arange(T), mask, bp_steps=2)
    loss.backward()
    opt.step()
    for n, p in model.named_parameters():
        state = opt.state[p]
        if n == "embed":  # no gradient at bp_steps=2: untouched, like DFM's loop
            assert state["step"] == 0 and torch.equal(p, start[n]) and torch.equal(state["ema"], start[n])
        else:
            assert state["step"] == 1 and torch.allclose(state["ema"], 0.5 * start[n] + 0.5 * p)
    after = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt.swap_ema()
    assert torch.allclose(model.head.weight, 0.5 * start["head.weight"] + 0.5 * after["head.weight"])
    opt.swap_ema()
    assert all(torch.equal(p, after[n]) for n, p in model.named_parameters())


def test_param_count_matches_formula():
    from tools.flops import param_count
    for injection in ("add", "cross"):
        hp = tiny(injection=injection)
        assert sum(p.numel() for p in th.HRM(hp).parameters()) == param_count(hp)


def test_truncated_backprop_gradients():
    torch.manual_seed(0)
    hp = tiny()
    model = th.HRM(hp)
    T = 32
    inputs = torch.randint(3, hp.vocab_size, (T,))
    labels = torch.randint(3, hp.vocab_size, (T,))
    mask = th.prefixlm_mask(torch.zeros(T, dtype=torch.int32), torch.zeros(T, dtype=torch.bool), "dense")
    loss, _ = model(inputs, labels, torch.arange(T), mask, bp_steps=2)
    loss.backward()
    # With 2 gradient-carrying calls (the last H and L calls), the embedding gets no gradient,
    # exactly as in HRM-Text; both stacks and the head do.
    assert model.embed.grad is None
    assert all(p.grad is not None for p in model.H.parameters())
    assert all(p.grad is not None for p in model.L.parameters())
    model.zero_grad(set_to_none=True)
    loss, _ = model(inputs, labels, torch.arange(T), mask, bp_steps=hp.H_cycles * (1 + hp.L_cycles))
    loss.backward()
    assert model.embed.grad is not None and model.embed.grad.abs().sum() > 0


def test_fixed_head_matches_selected_rows(tmp_path):
    # fixed_head pads the head's rows with IGNORE labels: same loss, count and gradients as selecting rows
    torch.manual_seed(0)
    hp = tiny()
    write_dataset(tmp_path, random_examples(8, seed=1))
    ds = th.PackedDataset(str(tmp_path), hp.pack_tokens, seed=0, shuffle=False)
    plain = ds.materialize(ds.pack(0)[:1])
    ds.head_rows = 128
    fixed = ds.materialize(ds.pack(0)[:1])
    assert plain.head_idx is None and len(fixed.head_idx) == 128
    mask = th.prefixlm_mask(plain.doc_ids, plain.is_prefix, "dense")
    model = th.HRM(hp)
    full = hp.H_cycles * (1 + hp.L_cycles)
    results = []
    for mb in (plain, fixed):
        model.zero_grad(set_to_none=True)
        loss, count = model(mb.inputs, mb.labels, mb.position_ids, mask, full, mb.head_idx, mb.head_labels)
        loss.backward()
        results.append((loss.detach(), count, {n: p.grad.clone() for n, p in model.named_parameters()}))
    (l0, c0, g0), (l1, c1, g1) = results
    assert c0 == c1 == plain.labels.ne(th.IGNORE).sum()
    assert torch.allclose(l0, l1, rtol=1e-5)
    # equal up to fp32 summation order: differences far below each gradient's own scale
    assert all((g0[n] - g1[n]).abs().max() <= 1e-5 * g0[n].abs().max() for n in g0)


def test_fixed_head_rows_is_the_run_maximum(tmp_path):
    write_dataset(tmp_path, random_examples(300, seed=6))
    ds = th.PackedDataset(str(tmp_path), pack_tokens=64, seed=0, shuffle=True)
    world, packs_per_step, packs_per_micro = 2, 4, 2
    steps = len(ds.pack(0)) // packs_per_step + 3  # runs into the second epoch
    rows = th.fixed_head_rows(ds, steps * packs_per_step, packs_per_micro, multiple=8)
    # Independent count: every micro-batch each rank would train on, through the real stream
    streams = [ds.rank_micro_packs(r, world, packs_per_step, packs_per_micro) for r in range(world)]
    micro = [next(s) for _ in range(steps * packs_per_step // (world * packs_per_micro)) for s in streams]
    most = max(int(ds.materialize(m).labels.ne(th.IGNORE).sum()) for m in micro)
    assert rows == -(-most // 8) * 8
    ds.head_rows = rows
    assert all(len(ds.materialize(m).head_idx) == rows for m in micro)
    ds.head_rows = most - 1
    with pytest.raises(ValueError):
        [ds.materialize(m) for m in micro]


@pytest.mark.parametrize("injection", ["add", "cross"])
def test_overfits_one_batch(tmp_path, injection):
    torch.manual_seed(0)
    hp = tiny(injection=injection)
    write_dataset(tmp_path, random_examples(8, seed=1))
    ds = th.PackedDataset(str(tmp_path), hp.pack_tokens, seed=0, shuffle=False)
    mb = ds.materialize(ds.pack(0)[:1])
    mask = th.prefixlm_mask(mb.doc_ids, mb.is_prefix, "dense")
    model = th.HRM(hp)
    opt = th.AdamATan2(th.param_groups(model), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
    losses = []
    for _ in range(60):
        loss_sum, count = model(mb.inputs, mb.labels, mb.position_ids, mask, bp_steps=6)
        (loss_sum / count).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append((loss_sum / count).item())
    assert losses[-1] < 0.3 * losses[0], losses[::10]


def test_end_to_end_cli(tmp_path):
    write_dataset(tmp_path / "train", random_examples(200, seed=2))
    write_dataset(tmp_path / "val", random_examples(20, seed=3))
    args = [f"{k}={v}" for k, v in (TINY | dict(train_tokens=128 * 12, val_every=4)).items()]
    args += [f"train_path={tmp_path / 'train'}", f"val_path={tmp_path / 'val'}", f"log_dir={tmp_path / 'logs'}"]
    out = subprocess.run([sys.executable, str(ROOT / "train_hrm.py"), *args], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    log = next((tmp_path / "logs").glob("*.txt")).read_text(encoding="utf-8")
    assert log.startswith('"""mimir-nano-speedrun')  # the run log starts with the source code
    result = json.loads(log.strip().splitlines()[-1][len("RESULT "):])
    assert result["complete"] and result["steps"] == 12 and math.isfinite(result["val_loss"])
    assert 0 < result["target_tokens"] < result["real_tokens"] <= result["tokens"]
    # Steps count from 1: the first update already runs at the full rate here, the last on the floor
    assert "step:1/12 bp:18 lr:3.00e-04" in log and "step:12/12 bp:18 lr:1.00e-05" in log
    stats = pvalue.read_results([str(next((tmp_path / "logs").glob("*.txt")))])
    assert stats[0]["run_id"] == result["run_id"]


def test_two_process_run_like_micro(tmp_path):
    # The torchrun path (FSDP2, bf16 compute over fp32 weights) on 2 CPU processes over gloo. The processes
    # are started by hand: torchrun's own rendezvous does not run on every OS.
    write_dataset(tmp_path / "train", random_examples(200, seed=2))
    write_dataset(tmp_path / "val", random_examples(20, seed=3))
    args = [f"{k}={v}" for k, v in (TINY | dict(train_tokens=256 * 12, global_batch_tokens=256, val_every=4,
                                                 ema_frac=0.5)).items()]
    args += [f"train_path={tmp_path / 'train'}", f"val_path={tmp_path / 'val'}", f"log_dir={tmp_path / 'logs'}"]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    procs = [subprocess.Popen([sys.executable, str(ROOT / "train_hrm.py"), *args], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True,
                              env=os.environ | dict(RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE="2",
                                                    MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port)))
             for r in range(2)]
    errors = [p.communicate(timeout=600)[1] for p in procs]
    assert all(p.returncode == 0 for p in procs), errors[0][-3000:] + errors[1][-3000:]
    log = next((tmp_path / "logs").glob("*.txt")).read_text(encoding="utf-8")
    result = json.loads(log.strip().splitlines()[-1][len("RESULT "):])
    assert result["complete"] and result["steps"] == 12 and math.isfinite(result["val_loss"])
    assert 0 < result["target_tokens"] < result["real_tokens"] <= result["tokens"]
    # The EMA evaluation must see the EMA weights, not the bf16 copy FSDP gathered for the evaluation before it
    assert result["val_loss"] != result["raw_val_loss"]


def _sharded_step(rank: int, port: int) -> None:
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    torch.manual_seed(0)
    model = th.HRM(tiny())
    th.shard_model(model)
    opt = th.AdamATan2(th.param_groups(model), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.1)
    T = 32
    mask = th.prefixlm_mask(torch.zeros(T, dtype=torch.int32), torch.zeros(T, dtype=torch.bool), "dense")
    batch = (torch.randint(3, 256, (T,)), torch.randint(3, 256, (T,)), torch.arange(T), mask)
    loss, _ = model(*batch, bp_steps=6)
    loss.backward()
    opt.step()
    # fp32 weights and optimizer state, split over the processes (DFM saw bf16 state cost 0.8-1.2 loss)
    for p in model.parameters():
        assert type(p).__name__ == "DTensor" and p.dtype == torch.float32
        assert all(opt.state[p][k].dtype == torch.float32 for k in ("m", "v", "ema"))
    with torch.no_grad():
        model(*batch, bp_steps=6)
    assert model.head.weight.dtype == torch.bfloat16  # the gathered compute copy
    model.reshard()
    assert type(model.head.weight).__name__ == "DTensor" and model.head.weight.dtype == torch.float32
    dist.destroy_process_group()


def test_sharded_weights_and_state_stay_fp32(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # gloo on CPU, also on a GPU machine
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    torch.multiprocessing.spawn(_sharded_step, args=(port,), nprocs=2)


def test_t_distribution():
    assert math.isclose(pvalue.t_sf(2.0, 10), 0.03669, abs_tol=2e-5)  # one-sided p for t=2, df=10
    assert math.isclose(pvalue.t_sf(0.0, 5), 0.5, abs_tol=1e-12)
    m, sd, p = pvalue.below_target([3.00, 3.01, 2.99, 3.00, 3.01], target=3.10)
    assert p < 0.001
