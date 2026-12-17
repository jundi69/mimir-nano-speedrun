"""mimir-nano-speedrun: train a small hierarchical recurrent language model (HRM-Text, the
architecture behind Danish Foundation Models' Mimir) to a target validation loss, as fast as possible.

One self-contained file, in the style of modded-nanogpt: every run log starts with this file's
source code, so any record can be reproduced from its log alone.

The baseline is DFM's published Mimir v1.5-Micro recipe (Hugging Face repo
danish-foundation-models/DFM-Mimir-v1.5-Micro, branch `training-state`) at a smaller width.
Ported from schneiderkamplab/HRM-Text (Apache-2.0). Anything not taken verbatim from a public
source is marked ASSUMED and explained in docs/assumptions.md.

Run on one 8xH100 node (the record hardware, see README):
    torchrun --standalone --nproc_per_node=8 train_hrm.py
Override any hyperparameter with key=value:
    torchrun --standalone --nproc_per_node=8 train_hrm.py seed=1 lr=4e-4
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

IGNORE = -100


# -----------------------------------------------------------------------------------------------
# Hyperparameters. Fields marked FIXED define the fixed track: a run that changes them is not
# eligible for a record (see README, Rules). Everything else is free.

@dataclass
class Hyperparameters:
    # Data (FIXED): produced by data/prepare_data.py, packed into fixed-size packs
    train_path: str = "data/mimir_nano/train"
    val_path: str = "data/mimir_nano/val"
    pack_tokens: int = 4096  # examples are packed into packs of this many token slots
    # Model (FIXED): Micro's architecture at width 512
    vocab_size: int = 65536
    hidden_size: int = 512
    num_heads: int = 4
    layers_per_stack: int = 6
    expansion: float = 4.0
    H_cycles: int = 3
    L_cycles: int = 5
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    injection: str = "add"  # "add": public HRM-Text. "cross": ASSUMED reading of Micro (assumption A2)
    # Batch and budget (FIXED). Both count token slots, padding included; runs also log real tokens.
    global_batch_tokens: int = 262144
    train_tokens: int = 1_000_000_000
    # Systems (free): which packs a step trains on never depends on these
    micro_batch_tokens: int = 32768  # tokens per GPU per forward pass, a multiple of pack_tokens
    fixed_head: bool = False  # give the output head the same row count every micro-batch (set before the timer)
    # Training recipe (free). Defaults are Micro's all_config.yaml, scaled to the run length.
    bp_min_steps: int = 2
    bp_max_steps: int = 18
    bp_warmup_frac: float = 0.043887020764705006
    lr: float = 3e-4
    lr_auto_scaling: str = "sqrt"  # "linear": public rule. "sqrt": ASSUMED meaning of Micro's setting (A1)
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    warmup_frac: float = 5000 / 1139963
    min_warmup_steps: int = 50
    decay_start_frac: float = 759981 / 1139963
    lr_min_ratio: float = 1 / 30
    ema_frac: float = 10000 / 1139963  # EMA time constant as a fraction of the run (Micro: 0.9999 over 1.14M steps)
    eval_ema: bool = True
    # Run control
    seed: int = 0
    val_every: int = 250
    val_max_tokens: int = 0  # 0 = the whole validation set
    compile: bool = True
    attn_backend: str = "auto"  # "fa3" (DFM's H100 kernel), "flex", "dense" (CPU and tests); "auto": fa3 on GPU
    log_dir: str = "logs"
    max_steps: int = 0  # 0 = full budget. >0 stops early; only for smoke tests


def parse_args(argv: list[str]) -> Hyperparameters:
    hp = Hyperparameters()
    for arg in argv:
        key, sep, value = arg.partition("=")
        if not sep or not hasattr(hp, key):
            raise SystemExit(f"unknown argument {arg!r}; use key=value with a Hyperparameters field")
        current = getattr(hp, key)
        if isinstance(current, bool):
            parsed = value.lower() in ("1", "true", "yes")
        elif isinstance(current, int):
            parsed = int(float(value))
        elif isinstance(current, float):
            parsed = float(value)
        else:
            parsed = value
        setattr(hp, key, parsed)
    return hp


# -----------------------------------------------------------------------------------------------
# Model: HRM-Text as used by Mimir (`hrm_nocarry_bp_warmup`), ported from schneiderkamplab/HRM-Text

def find_multiple(a: int, b: int) -> int:
    return -(a // -b) * b


def trunc_normal_(t: Tensor, std: float) -> Tensor:
    # DFM's fast approximate truncated normal (models/common.py)
    return t.normal_().fmod_(3.0).mul_(1.014762601732121 * std)


def rms_norm(x: Tensor, eps: float) -> Tensor:
    return F.rms_norm(x, (x.shape[-1],), eps=eps)


def intermediate_size(hp: Hyperparameters) -> int:
    # SwiGLU width matching a vanilla MLP's parameter count, rounded up to 256 (models/transformer.py)
    return find_multiple(round(hp.expansion * hp.hidden_size * 2 / 3), 256)


def backward_call_counts(h_cycles: int, l_cycles: int, bp_steps: int) -> tuple[int, int]:
    # How many H and L calls carry gradients (truncated backprop through the recurrence).
    # Prioritise H; at least one L call. Same as HRM-Text models/module_learning_rates.py.
    h = min(h_cycles, bp_steps - 1)
    return h, min(h_cycles * l_cycles, bp_steps - h)


class Linear(nn.Module):
    def __init__(self, d_in: int, d_out: int, std: float):
        super().__init__()
        self.weight = nn.Parameter(trunc_normal_(torch.empty(d_out, d_in), std))

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight)


class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [T, heads, head_dim]; cos, sin: [T, head_dim]. Computed in fp32, as in HRM-Text.
    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos.unsqueeze(-2) + rotated * sin.unsqueeze(-2)).to(x.dtype)


try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
except ImportError:  # older PyTorch: dense attention only
    create_block_mask = flex_attention = None

# FlashAttention 3 PrefixLM: the attention DFM's code runs on H100 (accelerator_type sm90), ported from
# HRM-Text models/flash_attention_prefixlm_v2.py (Apache-2.0). Two varlen passes write one output: the
# prompt tokens of each document attend to the whole prompt, the reply tokens attend causally to the
# whole document. Micro itself trained on B200 with FlashAttention 4, and DFM never timed this path on H100.
# Install: pip install flash-attn-3 --no-deps --index-url https://download.pytorch.org/whl/cuXYZ
try:
    from flash_attn_interface import _flash_attn_backward, maybe_contiguous
except ImportError:
    _flash_attn_backward = maybe_contiguous = None


def _fa3_forward(out, q, k, v, cu_q, cu_k, used_q, used_k, max_q: int, max_k: int, causal: bool) -> Tensor:
    # DFM's _custom_flash_attn_forward: every argument by name (FlashAttention issue #2073)
    q, k = maybe_contiguous(q), maybe_contiguous(k)
    v = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v
    _, lse, *_ = torch.ops.flash_attn_3.fwd(
        q=q, k=k, v=v, k_new=None, v_new=None, q_v=None, out=out, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        cu_seqlens_k_new=None, seqused_q=used_q, seqused_k=used_k, max_seqlen_q=max_q, max_seqlen_k=max_k,
        page_table=None, kv_batch_idx=None, leftpad_k=None, rotary_cos=None, rotary_sin=None, seqlens_rotary=None,
        q_descale=None, k_descale=None, v_descale=None, softmax_scale=None, is_causal=causal, window_size_left=-1,
        window_size_right=-1, attention_chunk=0, softcap=0.0, is_rotary_interleaved=True, scheduler_metadata=None,
        num_splits=1, pack_gqa=None, sm_margin=0)
    return lse


def _fa3_lengths(seqs: Tensor, scalars: Tensor):
    total, n, max_prefix, max_reply, max_all = scalars.tolist()  # CPU tensor: no GPU wait
    cu = seqs[2, :n + 1]
    return total, n, cu, cu + seqs[0, :n + 1], seqs[0, :n], seqs[1, :n], max_prefix, max_reply, max_all


@torch.library.custom_op("mimir::fa3_prefixlm_fwd", mutates_args=())
def fa3_prefixlm_fwd(q: Tensor, k: Tensor, v: Tensor, seqs: Tensor, scalars: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    total, n, cu, cu_reply, prefix, reply, max_prefix, max_reply, max_all = _fa3_lengths(seqs, scalars)
    out = torch.empty_like(q)
    lse_prompt = _fa3_forward(out, q, k, v, cu, cu, prefix, prefix, max_prefix, max_prefix, False)
    lse_reply = _fa3_forward(out, q, k, v, cu_reply, cu, reply, None, max_reply, max_all, True)
    out[total:] = 0  # padding
    return out, lse_prompt, lse_reply


@fa3_prefixlm_fwd.register_fake
def _(q, k, v, seqs, scalars):
    # Two distinct log-sum-exp buffers: a fake that returns one tensor twice makes them alias (DFM's wiki)
    return torch.empty_like(q), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32), \
        q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


@torch.library.custom_op("mimir::fa3_prefixlm_bwd", mutates_args=())
def fa3_prefixlm_bwd(dout: Tensor, q: Tensor, k: Tensor, v: Tensor, out: Tensor, lse_prompt: Tensor, lse_reply: Tensor,
                     seqs: Tensor, scalars: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    total, n, cu, cu_reply, prefix, reply, max_prefix, max_reply, max_all = _fa3_lengths(seqs, scalars)
    dq = torch.empty_like(q)
    dk1, dv1 = torch.zeros_like(k), torch.zeros_like(v)  # the prompt pass writes only prompt keys
    dk2, dv2 = torch.empty_like(k), torch.empty_like(v)
    _flash_attn_backward(dout=dout, q=q, k=k, v=v, out=out, softmax_lse=lse_prompt, cu_seqlens_q=cu, cu_seqlens_k=cu,
                         max_seqlen_q=max_prefix, max_seqlen_k=max_prefix, sequed_q=prefix, sequed_k=prefix,
                         dq=dq, dk=dk1, dv=dv1, is_causal=False)
    _flash_attn_backward(dout=dout, q=q, k=k, v=v, out=out, softmax_lse=lse_reply, cu_seqlens_q=cu_reply,
                         cu_seqlens_k=cu, max_seqlen_q=max_reply, max_seqlen_k=max_all, sequed_q=reply,
                         dq=dq, dk=dk2, dv=dv2, is_causal=True)
    dq[total:] = 0
    dk2[total:] = 0
    dv2[total:] = 0
    return dq, dk1.add_(dk2), dv1.add_(dv2)


@fa3_prefixlm_bwd.register_fake
def _(dout, q, k, v, out, lse_prompt, lse_reply, seqs, scalars):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


class FA3PrefixLM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, seqs, scalars):
        out, lse_prompt, lse_reply = fa3_prefixlm_fwd(q, k, v, seqs, scalars)
        ctx.save_for_backward(q, k, v, out, lse_prompt, lse_reply, seqs, scalars)
        return out

    @staticmethod
    def backward(ctx, dout):
        return *fa3_prefixlm_bwd(dout, *ctx.saved_tensors), None, None


def attend(q: Tensor, k: Tensor, v: Tensor, mask) -> Tensor:
    # q, k, v: [T, heads, head_dim] for one packed micro-batch. `mask` is a dense bool matrix
    # (True = may attend), a FlexAttention BlockMask built from the same rule, or the (seqs, scalars)
    # document lengths for FlashAttention 3.
    if isinstance(mask, tuple):
        return FA3PrefixLM.apply(q, k, v, *mask)
    q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    if isinstance(mask, Tensor):
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    else:
        y = flex_attention(q, k, v, block_mask=mask)
    return y.squeeze(0).transpose(0, 1)


class Attention(nn.Module):
    """Self-attention with a per-head elementwise sigmoid output gate (Qiu et al. 2025), as in HRM-Text."""

    def __init__(self, d: int, n_heads: int, std_in: float, std_out: float):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d // n_heads
        self.gqkv = Linear(d, 4 * d, std_in)  # gate, query, key, value
        self.o = Linear(d, d, std_out)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask) -> Tensor:
        T = x.shape[0]
        g, q, k, v = self.gqkv(x).view(T, 4 * self.n_heads, self.head_dim).split(self.n_heads, dim=1)
        y = attend(apply_rope(q, cos, sin), apply_rope(k, cos, sin), v, mask)
        return self.o((torch.sigmoid(g) * y).reshape(T, -1))


class MLP(nn.Module):
    def __init__(self, d: int, inter: int, std_in: float, std_out: float):
        super().__init__()
        self.gate_up = Linear(d, 2 * inter, std_in)
        self.down = Linear(inter, d, std_out)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, hp: Hyperparameters):
        super().__init__()
        d, inter = hp.hidden_size, intermediate_size(hp)
        std_in = d ** -0.5  # LeCun normal, as in HRM-Text's `lecun_normal` init
        self.attn = Attention(d, hp.num_heads, std_in, std_in)
        self.mlp = MLP(d, inter, std_in, inter ** -0.5)
        self.eps = hp.norm_eps

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, mask) -> Tensor:
        x = x + self.attn(rms_norm(x, self.eps), cos, sin, mask)
        return x + self.mlp(rms_norm(x, self.eps))


class CrossInjection(nn.Module):
    """ASSUMED (docs/assumptions.md, A2). Micro sets `recurrent_cross_attention: true`, but its code
    (models/cross_state_injection.py) is not public. Micro's checkpoint shows one module per stack with
    q, k, v, o and gate projections of shape [d, d]. Our guess at the wiring: this level's state
    queries the other level's state with the same PrefixLM mask, through a sigmoid-gated output."""

    def __init__(self, hp: Hyperparameters):
        super().__init__()
        d = hp.hidden_size
        std = d ** -0.5
        self.n_heads, self.head_dim, self.eps = hp.num_heads, d // hp.num_heads, hp.norm_eps
        self.q, self.k, self.v = Linear(d, d, std), Linear(d, d, std), Linear(d, d, std)
        self.gate, self.o = Linear(d, d, std), Linear(d, d, std)

    def forward(self, hidden: Tensor, injection: Tensor, cos: Tensor, sin: Tensor, mask) -> Tensor:
        T = hidden.shape[0]
        shape = (T, self.n_heads, self.head_dim)
        h, s = rms_norm(hidden, self.eps), rms_norm(injection, self.eps)
        q = apply_rope(self.q(h).view(shape), cos, sin)
        k = apply_rope(self.k(s).view(shape), cos, sin)
        y = attend(q, k, self.v(s).view(shape), mask)
        return self.o((torch.sigmoid(self.gate(h).view(shape)) * y).reshape(T, -1))


class Stack(nn.Module):
    """One recurrent level (H or L): inject the other level's state, run the blocks, apply a final RMSNorm."""

    def __init__(self, hp: Hyperparameters):
        super().__init__()
        self.blocks = nn.ModuleList(Block(hp) for _ in range(hp.layers_per_stack))
        self.cross = CrossInjection(hp) if hp.injection == "cross" else None
        self.eps = hp.norm_eps

    def forward(self, hidden: Tensor, injection: Tensor, cos: Tensor, sin: Tensor, mask) -> Tensor:
        if self.cross is None:
            x = hidden + injection  # additive input injection, as in public HRM-Text
        else:
            x = hidden + self.cross(hidden, injection, cos, sin, mask)
        for block in self.blocks:
            x = block(x, cos, sin, mask)
        return rms_norm(x, self.eps)


class HRM(nn.Module):
    """Embedding -> interleaved H/L recurrence -> target-only LM head with summed cross-entropy."""

    def __init__(self, hp: Hyperparameters):
        super().__init__()
        if hp.injection not in ("add", "cross"):
            raise ValueError("injection must be 'add' or 'cross'")
        d = hp.hidden_size
        std = d ** -0.5
        self.hp = hp
        self.embed = nn.Parameter(trunc_normal_(torch.empty(hp.vocab_size, d), std))
        self.embed_scale = 1.0 / std  # ScaledEmbeddingInit: unit-scale token embeddings
        self.H = Stack(hp)
        self.L = Stack(hp)
        self.head = Linear(d, hp.vocab_size, std)  # untied
        # Fixed, not trained. Stored in bf16, as in Micro's model file (dtype=fwd_bwd_dtype).
        self.register_buffer("zL_init", trunc_normal_(torch.empty(d, dtype=torch.bfloat16), 1.0))
        self.rotary = Rotary(d // hp.num_heads, hp.max_seq_len, hp.rope_theta)
        self.run_H, self.run_L, self.head_loss = self.H.forward, self.L.forward, head_loss

    def compile_parts(self) -> None:
        # Compile per stack, so that changing how many recurrent calls carry gradients does not
        # trigger recompilation. The head and its loss compile on their own with dynamic shapes, as in
        # DFM's models/lm_head.py, because the number of labelled rows changes every micro-batch.
        self.run_H, self.run_L = torch.compile(self.H.forward), torch.compile(self.L.forward)
        self.head_loss = torch.compile(head_loss, dynamic=True)

    def forward(self, inputs: Tensor, labels: Tensor, position_ids: Tensor, mask, bp_steps: int,
                head_idx: Tensor | None = None, head_labels: Tensor | None = None):
        hp = self.hp
        x = F.embedding(inputs, self.embed) * self.embed_scale
        cos, sin = self.rotary.cos[position_ids], self.rotary.sin[position_ids]
        h_bp, l_bp = backward_call_counts(hp.H_cycles, hp.L_cycles, bp_steps)
        z_H, z_L = x, self.zL_init.to(x.dtype).expand_as(x)  # bf16 values; fp32 when nothing is wrapped
        grad = torch.is_grad_enabled()
        for i in range(hp.H_cycles):
            for k in range(i * hp.L_cycles, (i + 1) * hp.L_cycles):
                with torch.set_grad_enabled(grad and k >= hp.H_cycles * hp.L_cycles - l_bp):
                    z_L = self.run_L(z_L, z_H, cos, sin, mask)
            with torch.set_grad_enabled(grad and i >= hp.H_cycles - h_bp):
                z_H = self.run_H(z_H, z_L, cos, sin, mask)
        # Target-only head: project and score only the positions that carry a label
        if head_idx is None:
            selected = labels != IGNORE
            rows, targets = z_H[selected], labels[selected]
        else:  # fixed_head: the same row count every time; padding rows carry IGNORE and add nothing
            rows, targets = z_H[head_idx], head_labels
        return self.head_loss(rows, self.head.weight, targets), targets.ne(IGNORE).sum()


def head_loss(rows: Tensor, weight: Tensor, targets: Tensor) -> Tensor:
    # Summed cross-entropy over the selected rows, logits in fp32 (DFM's lm_head.py `_selected_projection_loss`)
    return F.cross_entropy(F.linear(rows, weight).float(), targets, ignore_index=IGNORE, reduction="sum")


def prefixlm_mask(doc_ids: Tensor, is_prefix: Tensor, backend: str):
    """PrefixLM over packed documents, as in HRM-Text: prefix tokens attend to every prefix token of
    their document; target tokens attend causally to everything before them in their document."""
    if backend == "flex":
        def mask_mod(b, h, q, kv):
            same_doc = doc_ids[q] == doc_ids[kv]
            return same_doc & ((is_prefix[q] & is_prefix[kv]) | (~is_prefix[q] & (kv <= q)))
        T = doc_ids.shape[0]
        return create_block_mask(mask_mod, None, None, T, T, device=doc_ids.device, _compile=True)
    pos = torch.arange(doc_ids.shape[0], device=doc_ids.device)
    same_doc = doc_ids[:, None] == doc_ids[None, :]
    return same_doc & ((is_prefix[:, None] & is_prefix[None, :]) | (~is_prefix[:, None] & (pos[None, :] <= pos[:, None])))


# -----------------------------------------------------------------------------------------------
# Optimizer: Adam-atan2 (Everett et al. 2024, arXiv 2407.05872), ported from HRM-Text models/adam_atan2.py

class AdamATan2(torch.optim.Optimizer):
    """Adam with atan2(m_hat, sqrt(v_hat)) in place of m_hat / (sqrt(v_hat) + eps): bounded,
    scale-invariant, no epsilon. Decoupled weight decay scaled by the (per-group) learning rate.
    As in DFM's adam_atan2.py, the same loop keeps an fp32 EMA of the weights (Micro exports the EMA
    weights), and all state exists from the constructor on, so none is allocated on the clock."""

    def __init__(self, params, lr: float, betas: tuple[float, float], weight_decay: float, ema_decay: float = 0.9999):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))
        self.ema_decay = ema_decay
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p].update(step=0, m=torch.zeros_like(p), v=torch.zeros_like(p), ema=p.detach().float().clone())

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                state["step"] += 1
                t = state["step"]
                p.mul_(1 - lr * wd)
                state["m"].lerp_(p.grad, 1 - b1)
                state["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                denom = state["v"].sqrt() / math.sqrt(1 - b2 ** t)
                p.add_(torch.atan2(state["m"], denom), alpha=-lr / (1 - b1 ** t))
                state["ema"].lerp_(p.float(), 1 - self.ema_decay)

    @torch.no_grad()
    def swap_ema(self) -> None:
        """Swap the weights with their EMA; a second call swaps back."""
        for group in self.param_groups:
            for p in group["params"]:
                ema, current = self.state[p]["ema"], p.detach().clone()
                p.copy_(ema)
                ema.copy_(current)


def param_groups(model: HRM) -> list[dict]:
    return [dict(name="embed", params=[model.embed]),
            dict(name="head", params=[model.head.weight]),
            dict(name="H", params=list(model.H.parameters())),
            dict(name="L", params=list(model.L.parameters()))]


def group_lr_scales(hp: Hyperparameters, bp_steps: int) -> dict[str, float]:
    """DFM's `lr_auto`: each stack's learning rate is divided by how many of its recurrent calls carry
    gradients. "linear" divides by the count (public HRM-Text code). "sqrt" divides by its square root:
    ASSUMED meaning of Micro's `lr_auto_scaling: sqrt` (A1). Embeddings and head keep the base rate."""
    h, l = backward_call_counts(hp.H_cycles, hp.L_cycles, bp_steps)
    power = {"linear": 1.0, "sqrt": 0.5}[hp.lr_auto_scaling]
    return dict(embed=1.0, head=1.0, H=h ** -power, L=l ** -power)


def lr_at(hp: Hyperparameters, step: int, total: int) -> float:
    # Micro's schedule: linear warmup from the floor, flat, then cosine decay to lr_min_ratio over the
    # last third (HRM-Text windowed cosine). Fractions are Micro's, applied to this run's length.
    warmup = max(hp.min_warmup_steps, round(hp.warmup_frac * total))
    if step < warmup:
        return hp.lr * (hp.lr_min_ratio + (1 - hp.lr_min_ratio) * step / warmup)
    start = round(hp.decay_start_frac * total)
    progress = min(1.0, max(0.0, (step - start) / max(1, total - start)))
    return hp.lr * (hp.lr_min_ratio + (1 - hp.lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def bp_steps_at(hp: Hyperparameters, step: int, total: int) -> int:
    # "Warmup deep credit assignment": gradients flow through more recurrent calls as training goes on
    if hp.bp_warmup_frac == 0:
        return hp.bp_max_steps
    frac = min(1.0, step / (total * hp.bp_warmup_frac))
    return hp.bp_min_steps + int(frac * (hp.bp_max_steps - hp.bp_min_steps))


# -----------------------------------------------------------------------------------------------
# Data: the HRM-Text / data_io layout (tokens.npy plus prefix and target index arrays)

@dataclass
class MicroBatch:
    inputs: Tensor
    labels: Tensor
    position_ids: Tensor
    doc_ids: Tensor
    is_prefix: Tensor
    head_idx: Tensor | None = None  # fixed_head: the labelled positions, padded to a fixed count
    head_labels: Tensor | None = None  # their labels; padding rows carry IGNORE
    seqs: Tensor | None = None  # FlashAttention 3: prompt lengths, reply lengths, document starts (int32 rows)
    seq_scalars: Tensor | None = None  # real tokens, documents, longest prompt, reply and document (stays on the CPU)

    def tensors(self) -> tuple:
        return (self.inputs, self.labels, self.position_ids, self.doc_ids, self.is_prefix, self.head_idx,
                self.head_labels, self.seqs, self.seq_scalars)

    def pin_memory(self) -> MicroBatch:
        """Called by DataLoader(pin_memory=True): page-locked copies, so the copy to the GPU runs in the background."""
        return MicroBatch(*(None if t is None else t.pin_memory() for t in self.tensors()))


class PackedDataset:
    """Packs prefix/target examples greedily, in a seeded shuffled order, into packs of exactly
    `pack_tokens` token slots, the rest being padding without labels. Optimizer step s always
    trains on global packs [s*P, (s+1)*P), P = global_batch_tokens / pack_tokens, however those packs
    are split over GPUs and micro-batches. The data is therefore a pure function of (dataset, seed,
    pack_tokens, global_batch_tokens), all FIXED by the rules; GPU count and micro-batch size are free."""

    def __init__(self, path: str, pack_tokens: int, seed: int, shuffle: bool):
        self.tokens = np.load(os.path.join(path, "tokens.npy"), mmap_mode="r")
        idx = {k: np.load(os.path.join(path, "epoch_0", f"{k}.npy"))
               for k in ("inst_start", "inst_len", "resp_start", "resp_len")}
        self.inst_start, self.inst_len = idx["inst_start"], idx["inst_len"]
        self.resp_start, self.resp_len = idx["resp_start"], idx["resp_len"]
        self.T = pack_tokens
        self.seed, self.shuffle = seed, shuffle
        self.prepacked: dict[int, list[list[int]]] = {}  # epochs packed ahead of time, used once
        self.head_rows = 0  # fixed_head: >0 makes materialize() add padded head rows
        self.lengths = self.inst_len + self.resp_len - 1  # inputs per example after the shift
        if (self.lengths > self.T).any():
            raise ValueError("an example is longer than pack_tokens")

    def pack(self, epoch: int) -> list[list[int]]:
        n = len(self.lengths)
        order = np.random.default_rng(self.seed + epoch).permutation(n) if self.shuffle else np.arange(n)
        packs, current, used = [], [], 0
        for i in order.tolist():
            length = int(self.lengths[i])
            if used + length > self.T:
                packs.append(current)
                current, used = [], 0
            current.append(i)
            used += length
        if current:
            packs.append(current)
        return packs

    def materialize(self, packs: list[list[int]]) -> MicroBatch:
        """Concatenate packs into one micro-batch: each example is its own document, and all padding goes to
        the end as one more document, as in DFM's packed batches (the packs' examples are unchanged)."""
        T = self.T * len(packs)
        inputs = np.zeros(T, np.int64)
        labels = np.full(T, IGNORE, np.int64)
        position_ids = np.zeros(T, np.int64)
        doc_ids = np.zeros(T, np.int32)
        is_prefix = np.zeros(T, bool)
        prompt_lens, reply_lens = [], []
        doc = o = 0
        for examples in packs:
            for i in examples:
                inst = self.tokens[self.inst_start[i]: self.inst_start[i] + self.inst_len[i]]
                resp = self.tokens[self.resp_start[i]: self.resp_start[i] + self.resp_len[i]]
                n = len(inst) + len(resp) - 1
                inputs[o: o + len(inst)] = inst
                inputs[o + len(inst): o + n] = resp[:-1]
                labels[o + len(inst) - 1: o + n] = resp  # the last prefix token predicts the first target token
                position_ids[o: o + n] = np.arange(n)
                doc_ids[o: o + n] = doc
                is_prefix[o: o + len(inst)] = True
                prompt_lens.append(len(inst))
                reply_lens.append(n - len(inst))
                o += n
                doc += 1
        doc_ids[o:] = doc  # padding
        mb = MicroBatch(*(torch.from_numpy(a) for a in (inputs, labels, position_ids, doc_ids, is_prefix)))
        # FlashAttention 3's document lengths, built here on the CPU (DFM: compute_aux_seq_tensors_scalars)
        seqs = np.zeros((3, T + 1), np.int32)
        seqs[0, :doc], seqs[1, :doc] = prompt_lens, reply_lens
        seqs[2, 1:doc + 1] = np.cumsum(seqs[0, :doc] + seqs[1, :doc])
        mb.seqs = torch.from_numpy(seqs)
        mb.seq_scalars = torch.tensor([o, doc, max(prompt_lens), max(reply_lens), int((seqs[0] + seqs[1]).max())])
        if self.head_rows:
            idx = np.flatnonzero(labels != IGNORE)
            if len(idx) > self.head_rows:
                raise ValueError(f"{len(idx)} labelled positions exceed fixed_head's {self.head_rows} rows")
            head_idx = np.zeros(self.head_rows, np.int64)
            head_labels = np.full(self.head_rows, IGNORE, np.int64)
            head_idx[: len(idx)], head_labels[: len(idx)] = idx, labels[idx]
            mb.head_idx, mb.head_labels = torch.from_numpy(head_idx), torch.from_numpy(head_labels)
        return mb

    def target_counts(self, packs: list[list[int]]) -> np.ndarray:
        """Labelled positions per pack: one per target token of each example."""
        return np.array([int(self.resp_len[p].sum()) for p in packs], np.int64)

    def global_packs(self):
        epoch = 0
        while True:
            yield from self.prepacked.pop(epoch, None) or self.pack(epoch)
            epoch += 1

    def rank_micro_packs(self, rank: int, world: int, packs_per_step: int, packs_per_micro: int):
        """Endless micro-batches (as lists of packs) for one rank. Each step's packs are split into equal
        contiguous shares per rank, and each share into micro-batches."""
        per_rank = packs_per_step // world
        if per_rank * world != packs_per_step or per_rank % packs_per_micro:
            raise ValueError("packs per step must split evenly over GPUs and micro-batches")
        source = self.global_packs()
        while True:
            step_packs = [next(source) for _ in range(packs_per_step)]
            share = step_packs[rank * per_rank: (rank + 1) * per_rank]
            for j in range(0, per_rank, packs_per_micro):
                yield share[j: j + packs_per_micro]

    def stream(self, rank: int, world: int, packs_per_step: int, packs_per_micro: int):
        for packs in self.rank_micro_packs(rank, world, packs_per_step, packs_per_micro):
            yield self.materialize(packs)


class MicroBatches(torch.utils.data.IterableDataset):
    """One rank's endless micro-batches, as a dataset a DataLoader worker can iterate."""

    def __init__(self, ds: PackedDataset, rank: int, world: int, packs_per_step: int, packs_per_micro: int):
        super().__init__()
        self.ds, self.args = ds, (rank, world, packs_per_step, packs_per_micro)

    def __iter__(self):
        return self.ds.stream(*self.args)


def batch_loader(ds: PackedDataset, rank: int, world: int, packs_per_step: int, packs_per_micro: int,
                 background: bool, pin: bool):
    """As DFM's pretrain.py does on GPUs: one background worker process builds the next 8 micro-batches while
    the GPU trains, and with `pin` they land in pinned memory. Same batches in the same order as ds.stream.
    The worker starts here, so call this before the timer."""
    extra = {"prefetch_factor": 8, "persistent_workers": True} if background else {}
    return iter(torch.utils.data.DataLoader(MicroBatches(ds, rank, world, packs_per_step, packs_per_micro),
                                            batch_size=None, num_workers=int(background), pin_memory=pin, **extra))


def fixed_head_rows(ds: PackedDataset, n_packs: int, packs_per_micro: int, multiple: int = 128) -> int:
    """fixed_head: the most labelled positions any micro-batch of the run holds, rounded up to `multiple`.
    Micro-batches are aligned runs of packs_per_micro packs in the global pack order (rank_micro_packs),
    and the rules fix the packs, so this is known before training starts."""
    counts, epoch = [], 0
    while sum(map(len, counts)) < n_packs:
        counts.append(ds.target_counts(ds.prepacked.get(epoch) or ds.pack(epoch)))
        epoch += 1
    per_pack = np.concatenate(counts)[:n_packs]
    per_micro = per_pack[: len(per_pack) // packs_per_micro * packs_per_micro].reshape(-1, packs_per_micro).sum(1)
    return int(-(-int(per_micro.max()) // multiple) * multiple)


def to_device(mb: MicroBatch, device: torch.device, backend: str):
    scalars = mb.seq_scalars
    mb = MicroBatch(*(None if t is None else t.to(device, non_blocking=True) for t in mb.tensors()[:-1]), scalars)
    return mb, (mb.seqs, scalars) if backend == "fa3" else prefixlm_mask(mb.doc_ids, mb.is_prefix, backend)


# -----------------------------------------------------------------------------------------------
# Accounting

def shard_model(model: HRM) -> None:
    """As Micro trained (distributed_strategy fsdp, fsdp_wrap_policy single_unit, fsdp_params_precision fp32,
    fwd_bwd_dtype bfloat16, fsdp_reshard_after_forward false): FSDP2 keeps the fp32 weights split over the GPUs,
    gathers one bf16 copy per step for the forward and backward, reduces gradients in fp32, and each GPU updates
    only its own slice. Gradients are summed over GPUs, not averaged, as in DFM's pretrain.py `apply_fsdp`.
    Build the optimizer after this call, so its state is fp32 and split too."""
    fully_shard(model, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
                reshard_after_forward=False)
    # As DFM: the FSDP2 API for this was renamed across torch versions, so support both names
    if hasattr(model, "set_gradient_divide_factor"):
        model.set_gradient_divide_factor(1.0)
    else:
        model.set_reduce_scatter_divide_factor(1.0)
    if hasattr(model, "set_force_sum_reduction_for_comms"):
        model.set_force_sum_reduction_for_comms(True)


def flops_per_token(hp: Hyperparameters, bp_steps: int) -> float:
    """Training FLOPs per input token, matrix work only, HRM-Text's recurrence-aware formula:
    every recurrent call runs forward; calls that carry gradients also run backward (2x forward).
    The head is counted for every token (an upper bound under the target-only head). Attention excluded."""
    d, inter = hp.hidden_size, intermediate_size(hp)
    per_layer = 5 * d * d + 3 * d * inter + (5 * d * d / hp.layers_per_stack if hp.injection == "cross" else 0)
    calls = hp.H_cycles * (1 + hp.L_cycles)
    grad_calls = sum(backward_call_counts(hp.H_cycles, hp.L_cycles, bp_steps))
    return 2 * per_layer * hp.layers_per_stack * (calls + 2 * grad_calls) + 6 * hp.vocab_size * d


PEAK_BF16_FLOPS = {"H100": 989.4e12, "H200": 989.4e12, "B200": 2250e12, "A100": 312e12}


def peak_flops(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    name = torch.cuda.get_device_name(device)
    return next((v for k, v in PEAK_BF16_FLOPS.items() if k in name), None)


def git_commit() -> str:
    try:
        here = Path(__file__).resolve().parent
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True).stdout.strip()
        return (commit or "no-git") + ("-dirty" if dirty else "")
    except OSError:
        return "no-git"


# -----------------------------------------------------------------------------------------------
# Training

def main() -> None:
    hp = parse_args(sys.argv[1:])
    distributed = "RANK" in os.environ
    if distributed:  # gloo on CPU: the multi-process tests
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    master = rank == 0
    backend = hp.attn_backend if hp.attn_backend != "auto" else ("fa3" if device.type == "cuda" else "dense")
    if backend == "flex" and flex_attention is None:
        raise SystemExit("FlexAttention needs PyTorch >= 2.5")
    if backend == "fa3" and maybe_contiguous is None:
        raise SystemExit("attn_backend=fa3, DFM's H100 attention, needs FlashAttention 3: pip install flash-attn-3 "
                         "--no-deps --index-url https://download.pytorch.org/whl/cuXYZ (XYZ: torch.version.cuda)")
    packs_per_step = hp.global_batch_tokens // hp.pack_tokens
    packs_per_micro = hp.micro_batch_tokens // hp.pack_tokens
    if (packs_per_step * hp.pack_tokens != hp.global_batch_tokens or packs_per_micro == 0
            or packs_per_micro * hp.pack_tokens != hp.micro_batch_tokens or packs_per_step % (world * packs_per_micro)):
        raise SystemExit("global_batch_tokens and micro_batch_tokens must be multiples of pack_tokens, and each "
                         "step's packs must split evenly over GPUs and micro-batches")
    accum = packs_per_step // (world * packs_per_micro)
    total_steps = hp.train_tokens // hp.global_batch_tokens
    run_steps = min(total_steps, hp.max_steps) if hp.max_steps else total_steps

    run_id = str(uuid.uuid4())
    log_path = Path(hp.log_dir) / f"{run_id}.txt"

    def log(msg: str, console: bool = True) -> None:
        if master:
            if console:
                print(msg, flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    if master:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log(Path(__file__).read_text(encoding="utf-8"), console=False)
        log("=" * 100, console=False)
        env = dict(torch=torch.__version__, cuda=torch.version.cuda, world=world, device=str(device),
                   gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", commit=git_commit())
        log("config " + json.dumps(asdict(hp)))
        log("env " + json.dumps(env))

    torch.manual_seed(hp.seed)
    np.random.seed(hp.seed)
    model = HRM(hp).to(device)  # same seed on every rank: identical weights and buffers everywhere
    if hp.compile and device.type == "cuda":
        model.compile_parts()
    # Under torchrun the model trains as Micro did: FSDP2, bf16 compute over fp32 weights (shard_model).
    # Without torchrun nothing is wrapped and everything runs in fp32, as DFM's pretrain.py does then.
    if distributed:
        shard_model(model)
    optimizer = AdamATan2(param_groups(model), lr=hp.lr, betas=(hp.beta1, hp.beta2), weight_decay=hp.weight_decay,
                          ema_decay=1 - 1 / max(1.0, hp.ema_frac * total_steps))

    train_set = PackedDataset(hp.train_path, hp.pack_tokens, hp.seed, shuffle=True)
    train_set.prepacked[0] = train_set.pack(0)  # pack before the timer starts, not inside step 0
    if hp.fixed_head:
        train_set.head_rows = fixed_head_rows(train_set, run_steps * packs_per_step, packs_per_micro)
        log(f"fixed_head: {train_set.head_rows} head rows per micro-batch")
    cuda = device.type == "cuda"
    train = batch_loader(train_set, rank, world, packs_per_step, packs_per_micro, background=cuda, pin=cuda)
    val_set = PackedDataset(hp.val_path, hp.pack_tokens, hp.seed, shuffle=False)
    val_packs = val_set.pack(0)
    if hp.val_max_tokens:
        val_packs = val_packs[: max(1, hp.val_max_tokens // hp.pack_tokens)]
    my_val_packs = val_packs[rank::world]
    val_micro = [my_val_packs[j: j + packs_per_micro] for j in range(0, len(my_val_packs), packs_per_micro)]
    seen = torch.zeros(2, device=device, dtype=torch.float64)  # target tokens, real tokens; read at the end
    n_params = sum(p.numel() for p in model.parameters())
    log(f"params {n_params:,} | accumulation {accum} | steps {total_steps} (running {run_steps}) | attention {backend}")

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        loss = torch.zeros((), device=device, dtype=torch.float64)
        count = torch.zeros((), device=device, dtype=torch.float64)
        for packs in val_micro:
            mb, mask = to_device(val_set.materialize(packs), device, backend)
            l, c = model(mb.inputs, mb.labels, mb.position_ids, mask, hp.bp_max_steps)
            loss += l.double()
            count += c.double()
        if distributed:
            dist.all_reduce(loss)
            dist.all_reduce(count)
            # Without a backward pass FSDP keeps the gathered bf16 copy; drop it, so the next forward
            # gathers the current weights (after an optimizer step or an EMA swap)
            model.reshard()
        model.train()
        return (loss / count).item()

    def train_step(step: int) -> tuple[Tensor, Tensor]:
        """One optimizer step. `step` counts from 1, as in DFM's pretrain.py. Returns this rank's summed loss
        and the global target count as GPU tensors: nothing here waits for the GPU."""
        bp = bp_steps_at(hp, step, total_steps)
        scales = group_lr_scales(hp, bp)
        lr = lr_at(hp, step, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr * scales[group["name"]]
        micro = [to_device(next(train), device, backend) for _ in range(accum)]
        counts = torch.stack([sum(mb.labels.ne(IGNORE).sum() for mb, _ in micro),
                              sum((mb.is_prefix | mb.position_ids.gt(0)).sum() for mb, _ in micro)]).double()
        if distributed:
            dist.all_reduce(counts)
        seen.add_(counts)  # real tokens: token slots that are not padding
        global_targets = counts[0]
        step_loss = torch.zeros((), device=device, dtype=torch.float64)
        for j, (mb, mask) in enumerate(micro):
            if distributed:  # reduce gradients only after the last micro-batch (Micro: no_sync)
                model.set_requires_gradient_sync(j == accum - 1)
            loss_sum, _ = model(mb.inputs, mb.labels, mb.position_ids, mask, bp, mb.head_idx, mb.head_labels)
            # As DFM's lm_head.py: divide by the mean target count per rank. FSDP sums over ranks, so the gradient
            # is world size x the mean over all targets (AdamATan2's update is the same for any positive scale)
            (loss_sum * world / global_targets).backward()
            step_loss += loss_sum.detach().double()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return step_loss, global_targets

    # Compile warmup outside the timed region (as modded-nanogpt does): run the bp_min and bp_max
    # graph variants once, then restore the initial weights and optimizer state.
    if hp.compile and device.type == "cuda":
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        warm = PackedDataset(hp.train_path, hp.pack_tokens, hp.seed + 10_000, shuffle=True).stream(
            rank, world, packs_per_step, packs_per_micro)
        for bp in (hp.bp_min_steps, hp.bp_max_steps):
            mb, mask = to_device(next(warm), device, backend)
            loss_sum, _ = model(mb.inputs, mb.labels, mb.position_ids, mask, bp)
            loss_sum.backward()
            model.zero_grad(set_to_none=True)
        model.load_state_dict(initial)
        log("compile warmup done")

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = 0.0
    t0 = time.perf_counter()
    val_loss = float("nan")
    for step in range(run_steps + 1):
        last = step == run_steps
        if last or (hp.val_every and step % hp.val_every == 0 and step > 0):
            if device.type == "cuda":
                torch.cuda.synchronize()
            train_time += time.perf_counter() - t0
            val_loss = evaluate()
            log(f"step:{step}/{total_steps} val_loss:{val_loss:.4f} train_time:{train_time:.1f}s")
            t0 = time.perf_counter()
        if last:
            break
        step_loss, global_targets = train_step(step + 1)
        if step % 5 == 0 or step == run_steps - 1:  # Micro's log_interval: the only GPU wait between validations
            if distributed:
                dist.all_reduce(step_loss)
            loss = (step_loss / global_targets).item()
            elapsed = train_time + time.perf_counter() - t0
            log(f"step:{step + 1}/{total_steps} bp:{bp_steps_at(hp, step + 1, total_steps)} "
                f"lr:{lr_at(hp, step + 1, total_steps):.2e} train_loss:{loss:.4f} train_time:{elapsed:.1f}s")

    raw_val_loss = val_loss
    if hp.eval_ema:
        optimizer.swap_ema()
        val_loss = evaluate()
        optimizer.swap_ema()
    target_tokens, real_tokens = seen.tolist()
    tokens = run_steps * hp.global_batch_tokens
    flops = sum(flops_per_token(hp, bp_steps_at(hp, s, total_steps)) for s in range(1, run_steps + 1)) * hp.global_batch_tokens
    peak = peak_flops(device)
    result = dict(run_id=run_id, val_loss=val_loss, raw_val_loss=raw_val_loss, eval_ema=hp.eval_ema,
                  train_time_s=train_time, steps=run_steps, total_steps=total_steps, tokens=tokens,
                  real_tokens=int(real_tokens), target_tokens=int(target_tokens), seed=hp.seed,
                  est_flops=flops, est_mfu=(flops / (train_time * world * peak)) if peak and train_time > 0 else None,
                  peak_mem_gib=round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None,
                  commit=git_commit(), complete=run_steps == total_steps)
    log("RESULT " + json.dumps(result))
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
