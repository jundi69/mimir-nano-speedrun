# Related work

For each source: what it says, how this speedrun uses it, and how much of it we read. "Checked" means read in the primary source on 2026-12-09.

## modded-nanogpt

Keller Jordan and contributors. github.com/KellerJordan/modded-nanogpt.

- The main track trains to 3.28 FineWeb validation loss on 8×H100. That target comes from Andrej Karpathy's llm.c GPT-2 small reproduction, which reached it in 45 minutes.
- Records need p<0.01.
- Track 3 fixes architecture, data and batch size, and minimises steps. Our fixed-shape design follows the same principle.
- Checked: README.

## Porting small-track wins up one size: PR #188

modded-nanogpt PR #188, "Bulk transfer short track features", by ClassicLarry, merged 2026-01-01.

- The author copied the whole 124M-track `train.py` to the 350M track.
- That set a 350M record of 17.35 minutes, 5.63 minutes faster than the previous 22.98.
- It needed retuning:
  - layers 11 → 16, width 768 → 1024;
  - steps 1845 → 4740, plus longer cooldown and sequence length;
  - Muon LR 0.023 → 0.015, Adam β1 0.6 → 0.8.
- The author says some features are "probably detrimental", but "on the whole the impact is strongly positive", and that he has "no scaling intuition yet".
- Checked: PR description.
- Use: evidence that small-model wins can carry one size up with retuning. It is one data point.

## Wen et al.

Wen, Hall, Ma, Liang. *Fantastic Pretraining Optimizers and Where to Find Them.* arXiv 2509.02046.

- Claimed optimizer speedups shrink under equal tuning.
- Matrix-based optimizers such as Muon go from 1.4× over AdamW at 0.1B to 1.1× at 1.2B.
- Rankings can flip before training ends.
- Checked: abstract only.
- Use: the transfer check at width 1024, equal learning-rate sweeps per optimizer, and judging at the end of the schedule.

## nanochat

Andrej Karpathy. github.com/karpathy/nanochat (MIT).

- One `--depth` dial gives a series of models, with model_dim = depth × 64. Run length comes from a data-to-parameter ratio or a `--target-flops` budget.
- Changes have to "work for all settings of depth".
- The speedrun script trains its own tokenizer.
- It keeps a time-to-GPT-2 leaderboard.
- Checked: README, `scripts/base_train.py`, `runs/speedrun.sh`.
- Use: the size dial, a FLOP budget for run length, and the cross-size rule. Training our own tokenizer is the fallback if Micro's tokenizer cannot be used.

## HRM-Text

Sapient Intelligence, and the Danish Foundation Models fork at github.com/schneiderkamplab/HRM-Text (Apache-2.0).

- The code targets Hopper GPUs because attention depends on FlashAttention 3.
- `half_layers: true` halves the layers per recurrent block.
- Data is prepared with the companion `data_io` pipeline.
- The reference L-size run takes about 50 hours on 8×H100.
- Checked: README and configs.

## Mimir v1.5-Micro

danish-foundation-models/DFM-Mimir-v1.5-Micro.

- From `config.json`: width 1024, intermediate size 2816, 6 layers per stack, H_cycles 3, L_cycles 5, bp_steps 18, PrefixLM, 65,536-entry vocabulary, untied head. 311M parameters.
- Trained for 1,139,963 steps, 3 epochs, on DFM15.
- The model card has no licence field.
- **The full training recipe is published** in the repo's `training-state` branch:
  - `all_config.yaml`, the model file `hrm_nocarry_bp_warmup.py` (with recurrent cross-attention), `train_metadata.yaml`, and the FSDP optimizer state (5.0 GB);
  - optimizer AdamATan2, β 0.9/0.95, weight decay 0.1, EMA 0.9999;
  - base LR 3e-4 with `lr_auto` (`lr_auto_scaling: sqrt`), 5,000 warmup steps, then flat, then decay from step 759,981 to 1,139,963 down to 1/30;
  - gradient depth warms from 2 to 18 recurrent calls over the first 4.4% of training;
  - global batch 262,144 tokens, sequence length 4096, bf16 compute with fp32 parameters, FSDP on 8×B200, seed 0;
  - about 99.6B tokens per epoch with a 65,536-entry tokenizer.
- Two pieces have no public code (see `docs/assumptions.md`):
  - **The square-root `lr_auto` variant.**
  - **Recurrent cross-attention.** Micro's model file imports `models.cross_state_injection`, which is in no public repo we found. Micro's checkpoint shows one gated cross-attention module per stack.
- The other sizes publish the same kind of branch:
  - Mimir v1.8-Mini: B size, H2/L3, gradient depth up to 8, Gemma 4's 262,144-entry tokenizer;
  - v1.5 and v1.8: XL size, 1536 wide, H2/L3, gradient depth up to 8.
- Checked: all four `all_config.yaml` files and both metadata files, read 2026-12-09.
- **Tokenizer (our check, not a DFM statement):** all 65,536 tokens, all 162,159 merges and all 24 special tokens appear in Gemma 4's tokenizer (google/gemma-4-E2B, Apache-2.0), with ids renumbered. So it is a re-indexed subset of an Apache-2.0 tokenizer.

## Muon

Keller Jordan's Muon optimizer; the core of the modded-nanogpt records.

- DFM implemented Muon as an option and queued one untuned 20K-step continuation of its XL model. No outcome is published.
- Open question: Muon from scratch on a recurrent HRM.
- The recurrent stacks reuse the same matrices up to 18 times per token, so each matrix's gradient sums over those calls. As far as we found, nobody has tested how Muon's orthogonalised update interacts with that.

## Templar Crusades

github.com/one-covenant/crusades. No licence. The validator API is offline.

- A throughput contest on Qwen2.5-7B with 4×A100 80GB and 20 training steps.
- MFU is computed as 6 × parameters × tokens / (312 TFLOPS × GPUs × wall time).
- The team's own optimization prompt reports a best of about 54% median MFU, and a 59.37% outlier it attributes to lucky compile autotuning.
- Bottlenecks were recomputation from activation checkpointing and memory headroom, with about a third of runs running out of memory.
- Exploits the team caught: deferred computation, timer tampering, and rogue evaluation requests.
- Use: measurement and validity rules only. Take medians over runs, pin compile autotuning, and check weights and loss. No code is used.
