# Mimir Nano Speedrun

Speedrunning a hierarchical recurrent language model on 8×H100.

Train HRM-Text, the architecture behind Danish Foundation Models' [Mimir](https://arxiv.org/abs/2608.13517), on public Danish and English data to a fixed validation loss, as fast as you can.

## Why a recurrent model?

Transformer speedruns such as [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) have turned dozens of small training ideas into measured, reproducible wins. Hierarchical recurrent models have had no such treatment. They reuse two small stacks of layers many times per token, a fast L stack inside a slow H stack, and they have knobs a transformer lacks:
- how many recurrent calls carry gradients;
- how each stack's learning rate scales with how often it is reused;
- how the two stacks feed into each other.

Mimir shows the architecture can train a useful open model. This speedrun asks how fast the same recipe can go, and which tricks from transformer speedruns survive the recurrence.

## The challenge

The baseline is DFM's own published Mimir v1.5-Micro recipe at width 512, half of Micro's width. There are two tracks, sharing that baseline, the data, the batch, the budget and the hardware:
- **Fixed track:** the model shape is fixed too, so a record changes how the model is trained, not what it is. Every record is directly usable for training Mimir.
- **Open track:** the model may change, as long as it stays a hierarchical recurrent model: two recurrent stacks running the slow-fast loop.

**Status: the code is ready and passes CPU tests; the baseline has not been run yet.** The target loss is set by the baseline runs, so there are no records yet.

## Leaderboard

**Fixed track**

| # | Time | Val loss | Description | Date | Log | Contributors |
|---|---|---|---|---|---|---|
| 0 | pending | pending | Baseline: Micro's recipe at width 512 | | | |

**Open track**

| # | Time | Val loss | Description | Date | Log | Contributors |
|---|---|---|---|---|---|---|
| 0 | pending | pending | Baseline: the fixed track's baseline | | | |

## Quickstart

```bash
git clone https://github.com/jundi69/mimir-nano-speedrun.git
cd mimir-nano-speedrun
pip install -r requirements.txt
python data/hub.py pull --repo jundi69/mimir-nano-data \
    --revision ef4536460ee7a2069d4069d34b3ab6ba823649f4 --out data/mimir_nano   # ready-built data, no login needed
torchrun --standalone --nproc_per_node=8 train_hrm.py   # one run; writes logs/<run id>.txt
python tools/pvalue.py logs/*.txt --target <target>     # record statistics
python -m pytest tests -q                               # CPU tests, no GPU needed
```

Override any hyperparameter as `key=value`, for example `./run.sh seed=1`. On a fresh 8×H100 node, `bash tools/smoke_test.sh` checks the environment and times short runs.

The ready-built data is [jundi69/mimir-nano-data](https://huggingface.co/datasets/jundi69/mimir-nano-data) on Hugging Face: 1.5B training and 10M validation tokens, checked against SHA-256 checksums on download. Each part keeps its source's licence; see the dataset card. To build it yourself from the pinned sources instead, run `python data/prepare_data.py --out data/mimir_nano`.

## What is fixed and what is free

**Fixed (the fixed track):**
- The data: `data/prepare_data.py` at pinned revisions, plus the packing in `train_hrm.py`:
  - examples are packed into fixed packs of 4,096 token slots (`pack_tokens`);
  - optimizer step s always trains on the same 64 packs, whatever the GPU count or micro-batch size.
- The validation set and metric.
- The tokenizer.
- The model shape:
  - two recurrent stacks of 6 layers, width 512, 4 heads;
  - H_cycles 3, L_cycles 5, PrefixLM attention, additive injection.
- The global batch of 262,144 token slots (64 packs) and the training budget, both counted in slots with padding included. Runs also log real and target tokens.
- The hardware: one node of 8×H100 SXM 80 GB with NVLink, as in modded-nanogpt. Records are timed on Prime Intellect, where modded-nanogpt times its official records. A run on another provider's identical node must also re-time the current record on that node. Development may use any GPU.

**Free:** the micro-batch size, the optimizer and its settings, the learning-rate schedule and per-stack rates, gradient depth through the recurrence, initialisation, number formats, kernels and compilation.

**Open track.** Everything above stays fixed except the model shape. Inside the blocks, at the input and at the output, anything may change: activations, attention pattern, norms, lookup tables, how the stacks inject into each other, cycle counts. Three limits keep it about HRM and comparable:
- **It stays an HRM:** two recurrent stacks, each reused across several calls per token, with the slow stack updated from the fast one.
- **Parameter cap:** total stored parameters, lookup tables included, at most 2× the baseline's. This stops a giant lookup table from buying records with memory.
- **No leaks:** the reply-only loss and the validation metric are fixed. Attention may change, but no position may read a token it is asked to predict.

The 2× cap may be revised once the first open-track records show what it allows.

## Rules

Adapted from modded-nanogpt and Protocol NanoGPT. A new record must:

1. **Keep the track's fixed parts unchanged:** data pipeline, validation, tokenizer, batch and budget, and the reply-only loss; on the fixed track also the model shape, on the open track the three limits above. A loss on prompt tokens would leak labels under PrefixLM, because prompt tokens can read the later prompt tokens they would be asked to predict.
2. **Reach the target:** mean final validation loss at or below the target, with p < 0.01 over enough runs (`tools/pvalue.py --target`). The target is set by the baseline runs.
3. **Be faster:** mean timed training must beat the current record on the same hardware type. Training time excludes the compile warmup and validation, as in modded-nanogpt.
4. **Add no compiler tuning flags** beyond what the current record uses.
5. **Do all the work:**
   - process every token of every batch;
   - train every parameter that the record's recurrence schedule gives gradients;
   - compute the loss on every target token;
   - no deferred computation, no tampering with timers.

   These come from the exploits Templar's Crusades contest had to block.
6. **Publish every run:** all logs, failed runs included. Each log starts with the full source code.

A record is labelled **scales** only if the same change also beats the baseline at width 1024, Micro's own width. On the open track, that means the same changes applied to a width-1024 model.

How to submit a record, with a checklist: [records/README.md](records/README.md).

## Ideas to try

None of these has been measured here. Each names where it comes from.

- **Gradient depth.** The baseline warms gradients up to all 18 recurrent calls. Mimir v1 and v1.5 trained through 5 to 8 calls (Mimir paper), and DFM measured each extra call's cost on its XL model.
- **Per-stack learning rates.** The baseline divides each stack's rate by the square root of its gradient-carrying calls, our reading of Micro's config ([docs/assumptions.md](docs/assumptions.md), A1). The Mimir paper calls the linear rule critical for stability. Try `lr_auto_scaling=linear`.
- **A fixed-size output head** (`fixed_head=true`, new here). The reply-only head sees a row count that changes every micro-batch, which forces a GPU-to-CPU wait and blocks CUDA graphs. Padding it to a fixed size removes both.
- **From DFM's list of estimated gains for its 4B model:** FP8 matrix maths, CUDA graphs over the whole step, fused optimizer and weight-average updates.
- **From modded-nanogpt:** freezing the Python garbage collector in the timed loop; the expandable-segments memory allocator; Muon for the hidden matrices.
- **DDP instead of FSDP**, DFM's own suggestion for its smallest model. It changes the precision setup too, so judge it on time to the target loss.
- **FlexAttention** (`attn_backend=flex`) against DFM's two-pass FlashAttention 3.
- **Stability guards.** DFM saw a large self-recovering loss spike on its 4B model, and found that global gradient clipping alone did not stop a blow-up under AdamATan2.

## Layout

| Path | What |
|---|---|
| `train_hrm.py` | The whole training run in one file: model, Adam-atan2, data packing, schedule, timing, logging |
| `data/prepare_data.py` | Builds the fixed dataset from pinned public sources, with DFM's English exclusions |
| `data/hub.py` | Pushes the built data to a Hugging Face dataset repo and pulls it on new nodes, checked by SHA-256 |
| `tools/smoke_test.sh` | Environment checks and short timed runs on a fresh 8×H100 node |
| `tools/pvalue.py` | Statistics for records: below target, faster than the previous record |
| `tools/flops.py` | Parameters and FLOPs per token for each width |
| `tests/` | CPU tests: mask rule, packing, gradient flow, learning-rate rule, overfitting, end-to-end run |
| `records/` | One folder per record, with every log |
| `docs/assumptions.md` | Where the baseline follows Micro's recipe, where it has to guess, and where it deviates on purpose |
| `docs/baselines.md` | DFM's published recipes and the DFM wiki pages behind the baseline |
| `docs/related-work.md`, `docs/reading-list.md` | Other speedruns and the papers behind each knob |
| `docs/size-dial.md` | Estimated FLOPs and time per width |

## Acknowledgements

Built on [HRM-Text](https://github.com/schneiderkamplab/HRM-Text) by Sapient Intelligence and the Danish Foundation Models team, and on the training recipes DFM publishes with its Mimir models. The rules and record format follow [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) and [Protocol NanoGPT](https://github.com/PluralisResearch/ProtocolNanoGPT).

Not affiliated with Danish Foundation Models, the University of Southern Denmark or Sapient Intelligence. Mimir and HRM-Text belong to their authors.

## Licence

Apache-2.0, matching HRM-Text. See [NOTICE](NOTICE) for what is ported from where.
