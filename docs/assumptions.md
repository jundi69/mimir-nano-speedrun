# Assumptions and deviations

The baseline follows Mimir v1.5-Micro's published training configuration
(`danish-foundation-models/DFM-Mimir-v1.5-Micro`, branch `training-state`, `all_config.yaml`).

- **Assumptions (A1, A2):** two pieces of that recipe have no public code, so `train_hrm.py` uses our reading of them.
- **Deviations (A3):** choices we made on purpose.
- **Not in the public files (A5):** settings and history only DFM can confirm.

Each item says what is known, what we assume, why, and how to settle it.

## A1. The square-root learning-rate rule (`lr_auto_scaling: sqrt`)

**Known.** Micro's config sets `lr_auto: true` and `lr_auto_scaling: sqrt`; the W&B run id ends in `lrauto-sqrt-bpwarmup-3epochs`.

**DFM's wiki does not settle it.** `model-architecture/module-learning-rates.md` defines `lr_auto` as the base rate divided by the count of gradient-carrying calls (the linear rule) and calls it "an explicit LR heuristic, not a proof". The wiki snapshot of 9 Dec 2026 never mentions a square-root variant.

**The Mimir paper does not settle it either** (arXiv 2608.13517 v3, read in full 10 Dec 2026). Sec. 3 gives the linear rule, η_M = η/k_M with k_M counted inside the current gradient window, and says this scaling was critical to stabilise training once gradients reached all 8 recurrent calls. That describes the 1.78B Mimir v1.5; the paper never mentions Micro, `lr_auto_scaling` or a square root. Mimir v1 trained with AdamW, a 2,000-step warmup and a constant rate. The HRM-Text paper (arXiv 2605.20613) has no per-stack rates.

The public HRM-Text code (`models/module_learning_rates.py`) implements `lr_auto` this way:
- each recurrent stack's learning rate is divided by the number of its calls that carry gradients;
- embeddings and head keep the base rate.

The `lr_auto_scaling` option itself appears nowhere in the public code (snapshot of 2026-11-17).

**Assumed.** "sqrt" divides by the square root of that count instead. With Micro's settings at full gradient depth (3 H calls, 15 L calls, base LR 3e-4), the two rules give:

| Stack | Linear rule (public) | Square-root rule (assumed) |
|---|---|---|
| L | 2.0e-5 | 7.7e-5 |
| H | 1.0e-4 | 1.7e-4 |

**Why this reading.** A weight matrix applied in L recurrent calls receives the sum of L gradient contributions, and its update changes the output in L places.
- If those contributions are coherent, the change grows like L, which argues for dividing by L. That is the public rule.
- If they are closer to independent, it grows like √L, which argues for dividing by √L.
- The same √depth pattern is the established answer for depth scaling:
  - Depth-μP (Yang et al., *Tensor Programs VI*, arXiv 2310.02244) sets each block's Adam learning rate to η/√L. Its stated reason is that Adam is scale-invariant to the gradient.
  - Bordelon et al. (arXiv 2309.16620) scale residual branches by 1/√depth to get hyperparameter transfer across depth.

**Caveats.** This is an analogy, not a derivation:
- Depth-μP pairs η/√L with a 1/√L branch multiplier, which HRM-Text does not use.
- Both papers study distinct layers, not one matrix reused across recurrent calls.

**How to settle it.**
- DFM could confirm it.
- Independently, run both rules at width 512 as one of the first experiments (`lr_auto_scaling=linear` vs `sqrt`).

## A2. Recurrent cross-attention (`recurrent_cross_attention: true`)

Neither the Mimir paper nor the HRM-Text paper mentions cross-attention between the states; Mimir's equations (Sec. 3) use plain addition, which matches `injection="add"` on the fixed track.

**Known.**
- Micro's config enables it.
- Micro's model file in the `training-state` branch imports `models.cross_state_injection.CrossStateRecurrentBlock`. That file is in no public repo we found: we checked HRM-Text `main` and its ten other branches, and `schneiderkamplab/mimir`.
- Micro's checkpoint (`model.safetensors` header) shows exactly one `cross_injection` module per stack, each with `q_proj`, `k_proj`, `v_proj`, `o_proj` and `gate_proj` of shape 1024×1024, beside the usual self-attention and MLP weights.

**Assumed** (`CrossInjection` in `train_hrm.py`). The parameter shapes match the checkpoint; the wiring is our guess:
- queries come from this level's state, keys and values from the other level's state;
- token-aligned, under the same PrefixLM mask;
- RoPE on queries and keys, RMSNorm on both inputs;
- a sigmoid output gate, as in the self-attention;
- the result is added to the hidden state in place of HRM-Text's plain additive injection.

**Unknowns:** whether it replaces or supplements the additive injection, where the norms sit, whether RoPE is applied, which mask is used, and the initialisation.

**Why this reading.** Gated cross-attention into a residual stream is a well-tested pattern:
- Flamingo (arXiv 2204.14198) inserts tanh-gated cross-attention layers into a language model.
- Block-Recurrent Transformers (arXiv 2203.07852) cross-attend between a recurrent state and the token stream.
- The sigmoid gate is the one HRM-Text already uses in every attention layer (Qiu et al., arXiv 2505.06708).

**Consequence.**
- The fixed-track baseline uses additive injection (`injection=add`). That is public code, and it is what Mimir v1.8-Mini and the XL models use.
- `injection=cross` is available as an option, but it is not part of the fixed track until DFM publishes the module or confirms the wiring.

## A3. Deliberate deviations from Micro's recipe

These are our choices, not claims about DFM:

| Item | Micro | Here | Why |
|---|---|---|---|
| Width | 1024, 8 heads | 512, 4 heads | Cheap runs; 1024 is the transfer check |
| Schedule | 1,139,963 steps; warmup 5,000; decay over the last third | Same fractions of this run's length; warmup at least 50 steps | A speedrun is about 4K steps |
| Gradient-depth warmup | 2 → 18 over 4.4% of training | Same fraction | Same |
| EMA | 0.9999 (time constant about 0.9% of the run) | Same fraction of this run's length | 0.9999 would barely move in 4K steps |
| Attention kernel | FlashAttention 4 on B200 (`accelerator_type: sm100`). On H100 DFM's code runs FlashAttention 3 in two passes, prompt then reply (`models/flash_attention_prefixlm_v2.py`); no DFM page times it on H100 | DFM's H100 path, ported (`attn_backend=fa3`, the GPU default since 11 Dec 2026). Not yet run: the smoke test checks it against plain attention first. FlexAttention with the same mask stays available | Our hardware is H100, so DFM's H100 path is the closest match |
| Packing and data order | Multipack: rows in the order stored on disk for each epoch, binned into one 32,768-token batch per GPU, padding at each batch's end | Greedy packing into fixed 4,096-slot packs in a seeded shuffled order; step s trains on the same 64 packs whatever the GPU count or micro-batch size; a micro-batch's padding sits at its end, as in DFM's batches | Simple and deterministic; systems changes cannot change the data; fixed by the rules |
| Compile scope | One `torch.compile(dynamic=False)` over the forward and backward of the whole step (`compile_train_batch: true`), broken at every attention call on B200 | Each recurrent stack compiled once, plus the head and its loss | Under `dynamic=False` every gradient depth from 2 to 18 is its own graph: harmless over 1.14M steps, but 17 compiles inside a 3,814-step run. DFM measured compile against no compile (1.47x at B size), never one scope against another. A record may try it |
| Starting weights | Seed + rank on each GPU, so each GPU's slice of a matrix comes from its own random stream | One seed on every GPU | Same distribution; ours does not depend on the GPU count |
| Bookkeeping | A temporary checkpoint every 500 steps, W&B logging, a pause check every 10 steps, a memory reading every 100 steps, accuracy from an argmax over every reply row's logits | None of these | Excluded by the rules, as in modded-nanogpt; each makes DFM's own step slower than ours |
| Parallelism and precision | FSDP2 as one unit (`fsdp_wrap_policy: single_unit`), fp32 parameters (`fsdp_params_precision: fp32`), bf16 forward and backward (`fwd_bwd_dtype: bfloat16`), no autocast, gradients summed over GPUs | The same, in `shard_model` (since 11 Dec 2026) | Not a deviation. Without torchrun nothing is wrapped and everything runs in fp32, as DFM's `pretrain.py` does then; records always run under torchrun |
| Data | DFM15 (private) | danish-dyna-instruct and Sapient's cleaned English data, about 50/50 | Public, pinned revisions. The Mimir paper's v1 list uses `dfm-dyna-instruct`, a different, gated dataset |
| Chat formatting | DFM's chat-template tokenizer (HRM-Text `scripts/tokenize_chat_template.py`) | The same rules, ported into `data/prepare_data.py` with the chat template from Micro's repo: a Sapient `condition` other than `direct` becomes a system turn `Task condition: <condition>`; each Danish assistant turn is one example; the reply is the whole conversation's tokens after the prompt's, ending `<turn|>` and a newline | Not a deviation. DFM's wiki (`dfm6-plan/main-challenges.md`) names this path for its Gemma-format data, and DFM15, Micro's mix, records `template_mode: jinja_chat_template`. Micro's own token files are not public, so this matches DFM's rule, not a byte comparison with Micro's data. The full data build found no `<think>` blocks |

## A5. Settings the public files do not show

**Micro's config is a resume config.** `all_config.yaml` sets `resume_checkpoint_tag: step_1000500` and points at a repair run (`micro-mimir-return-20261204`), and `checkpoint_state_epoch_3.json` ends at step 1,139,963. So the file describes the last segment, steps 1,000,500 to 1,139,963. Only the W&B run id (`...-lrauto-sqrt-bpwarmup-3epochs`) suggests the same recipe throughout. DFM could confirm whether the earlier segments used the same learning rate, gradient-depth warmup, `lr_auto_scaling` and cross-attention.

**Micro's launch environment is not published.** DFM's `pretrain.py`, `models/` and `config/` (snapshot of 9 Dec 2026) set no TF32, cuDNN or allocator flags. Its benchmark scripts set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `pretrain.py` reads `TORCH_DYNAMO_CACHE_SIZE`. We do not know which environment variables, PyTorch version or NCCL settings Micro's run used. The baseline sets `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` (run.sh), the two that DFM's launcher for a sibling B-size run sets (`scripts/schedule_B_dfm15_epoch1.py`, run `B-dfm15-gemma4-epoch1`; Micro's own launcher is not public). Only DFM can confirm these.

## A4. Which recurrent calls carry gradients during the warmup

**Known.** The Mimir paper (Sec. 3) counts the last k calls in running order: with LLLHLLLH and a window of five, the gradient-carrying calls are HLLLH, two H and three L; at four calls (LLLH) L gets three and H one. DFM's public HRM-Text code, which `train_hrm.py` follows, gives H priority: h = min(H_cycles, bp − 1) and l = min(H_cycles × L_cycles, bp − h).

**Consequence.** The two rules agree at full depth and differ while the gradient window grows, which for Micro is the first 4.4% of training. We keep the code's rule because the released Micro checkpoint came from that code; this is the paper's prose against the code, not proof DFM ran something else. Only DFM can confirm which rule Micro used.
