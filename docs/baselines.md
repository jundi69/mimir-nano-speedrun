# Baselines

## Published training recipes on Hugging Face

The primary source. Each Mimir repo under `danish-foundation-models` has a `training-state` branch with `all_config.yaml`, training metadata, the model file and the sharded optimizer state.

| Model | Size | Recurrence | Gradient depth | Tokenizer | Run |
|---|---|---|---|---|---|
| DFM-Mimir-v1.5-Micro | B halved: 2×6 layers, width 1024 | H3/L5, recurrent cross-attention | 2 → 18 over 4.4% of training | 65,536 | 1,139,963 steps, 3 epochs |
| DFM-Mimir-v1.8-Mini | B halved | H2/L3 | up to 8 over 9.7% | 262,144 (Gemma 4) | 1,538,769 steps, 3 epochs |
| DFM-Mimir-v1.5 | XL halved: 2×16 layers, width 1536 | H2/L3 | up to 8 | DFM11 tokenizer | 2,875,816 total steps (config) |
| DFM-Mimir-v1.8 | XL halved | H2/L3 | 8 | 262,144 (Gemma 4) | to 3,768,319 steps (config) |

**Shared by all four:** AdamATan2, β 0.9/0.95, weight decay 0.1, EMA 0.9999, global batch 262,144 tokens, sequence length 4096, `lr_auto`, target-only loss, 8×B200.

## DFM's public HRM-Text wiki

**Source:** github.com/schneiderkamplab/HRM-Text, folder `wiki/`. We read a snapshot on 2026-12-09; the repo was last pushed on 2026-11-17.

**Limit:** these numbers come from B200 GPUs, DFM's private data and mostly single seeds, and some pages predate `mimir2`. They guide the recipe and serve as sanity checks. The baseline that counts is re-run here, on public data and 8×H100.

| Page | What it gives | How we use it |
|---|---|---|
| `model-architecture/hrm-xl-training-flops.md` | Recurrence-aware FLOP formula: 5D² + 3DI matrix parameters per layer, backward counted as 2× forward, every recurrent call counted | MFU and cost accounting |
| `model-architecture/dfm8-xxl-mfu-baseline.md` | 4B XXL model on 8×B200: 3.56 s/step, about 25–29% MFU, before DFM's fixes; about 2.63 s/step after them (same page). The usual 6 × parameters × tokens rule would show 9.8% MFU because it ignores the recurrence. Also lists estimated gains: FP8 15–30%, CUDA graphs 2–8%, fused optimizer 1–4% | Efficiency reference; record ideas (README, "Ideas to try") |
| `current-state/dfm5-xxs-runtime-observation.md` | XXS on 8×B200: about 22 steps/s and 4.3M tokens/s at batch 196,608, 60–72% SM utilisation, 8–10 GiB used. DFM suspects Python, loader, FSDP and checkpoint overhead, and suggests DDP vs FSDP, fewer checkpoints and a larger per-rank batch | Our baseline already has all three; a warning against too-small widths |
| `current-state/2026-11-14-dfm11-objective-ablation.md` | Controlled ablation: B-size HRM vs a 48-layer transformer, PrefixLM vs causal attention, target-only vs all-token loss. Seed 0, batch 262,144, base LR 3e-4, 5K warmup, then a flat rate with no decay, so not our recipe defaults. Epoch-end scores: transformer PrefixLM 40.48, HRM PrefixLM 40.06, transformer causal 31.71. Warns that PrefixLM with all-token loss leaks labels | The transformer track and the objective question; shows where multi-seed statistics add value |
| `model-architecture/biased-expert-pilots-20261020.md` | Pilot comparison with circular-block bootstrap and Holm correction. A Muon-only continuation of XL from step 3.8M was queued on 22 October: untuned, base LR 1e-5, 20K steps. No Muon outcome appears in the snapshot | Statistics method; from-scratch Muon is open |
| `model-architecture/hrm-text-v2-implementation.md` | Muon implementation: Nesterov momentum, quintic Newton–Schulz, FP32 iteration, full-matrix gather under FSDP, described as "NOT an efficient distributed-Muon claim". Embeddings, head and routers use AdamW | Muon setup; expect overhead |
| `model-architecture/embla-hrm-efficiency.md` | Grouped-query attention, local/global attention and KV bridges for HRM, unmeasured on HRM. Embla itself was measured later (16 Nov 2026): about 12–14 s per step against 0.3–0.4 s for the other architectures, so equal matrix FLOPs did not mean equal time | Architecture changes, so outside the fixed track; candidates for the open track |
| `current-state/dfm5-xxs-step-50k-full-eval.md` | An index of XXS evaluation logs, also covering larger models. Its chronology pages hold DFM's DDP-vs-FSDP test and the bf16-parameter finding (0.78–1.22 higher loss) | Baseline hygiene; it does not say DFM uses small models as proxies |

## Further DFM pages

Read in a snapshot of the wiki taken on 2026-12-09.

| Page | What it gives | How we use it |
|---|---|---|
| `model-architecture/supervised-output-head.md` | On 8×B200, Transformer48 PrefixLM ran 0.2572 s per step and B at full gradient depth 0.2684 s, both with the reply-only output head. 34.74% of positions carry a label in DFM's sample | Equal compute per token gave near-equal time per step; our trainer uses the same head trick |
| `model-architecture/xl-bp-depth-memory-benchmark.md` | XL at gradient depth 6, 7 and 8: 1.008, 1.113 and 1.211 s per step | The measured cost of gradient depth, our biggest free knob |
| `model-architecture/training-stability-jacobian-and-residual-scaling.md` | Each added gradient-carrying L call adds an amplification site; XXL at depth 5 became "actively unstable" | Stability risk when records shorten or lengthen gradient depth |
| `model-architecture/gradient-clipping.md` | Clipping is off by default. Global clipping alone did not stop a blow-up, because AdamATan2 is largely scale-invariant | Clipping alone is not a fix |
| `current-state/2026-08-26-dfm8-xxl-loss-excursion.md` | XXL loss spiked from about 1.1 to 7.29 at step 150,685 and recovered with no change to learning rate or depth | Logs should flag spikes |
| `model-architecture/module-learning-rates.md` | Defines `lr_auto` by the linear rule and calls it "an explicit LR heuristic, not a proof" | Assumption A1 |
| `data-mix-policy/sapient-cleaned-policy.md` | DFM drops ReClor, SciBench, ScienceQA, most FLAN and most Tasksource from Sapient's cleaned data | Followed by `data/prepare_data.py` |
| `data-mix-policy/sampling-shape.md` | DFM's target mix for 40B tokens: 35–45% math and STEM, 25–35% Danish instruction, 10–20% general instruction, 5–15% code, 0–10% raw Danish text | A starting point for the data track |
| `model-architecture/cycle-variant-recursion.md`, `sandwich-looped-model.md`, `ouro-fixed-loop.md` | Other looped designs DFM built; no quality results in the snapshot | Candidates for the open track only |

