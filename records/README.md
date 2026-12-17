# Records

Each record is one folder, `records/YYYY-MM-DD_short-name/`, containing:

- **`README.md`:**
  - what changed and why, and which parts are ported from elsewhere and which are new;
  - mean validation loss with its p-value against the target;
  - mean training time with its p-value against the previous record;
  - the result at width 1024, if the record claims to scale.
- **`train_hrm.py`:** the exact script used.
- **`logs/`:** every run's log, failed runs included. Each log starts with the full source code and the config, and ends with a `RESULT` line.
- **`stats.txt`:** the output of `python tools/pvalue.py logs/*.txt --target <target> --baseline <previous record>/logs/*.txt`.

The first folder will be the baseline: Micro's recipe at width 512. It sets the target loss and the run-to-run spread. Not run yet.

## Before you submit: a checklist

Habits taken from how modded-nanogpt's record-setters work. Each item says where it comes from.

**Measure**
- [ ] **Measure the noise first.** Run the current record several times on your node and report its spread before claiming anything. A record is judged on the mean over runs (`tools/pvalue.py`, p < 0.01), never on the best run. In modded-nanogpt's record #18, 25 of 80 runs missed the target on their own, yet the mean, 3.2791, passed ([README](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_1_short/2025-01-04_SoftCap/README.md)).
- [ ] **Time the current record and your change on the same node, taking turns.** Report the time difference, not two numbers from different machines. Machines of the same type differ enough to fake a record. modded-nanogpt's record #92 interleaved 18 of its runs with 9 baseline runs on one machine in one session ([README](https://github.com/KellerJordan/modded-nanogpt/blob/master/records/track_1_short/2026-08-30_ANVIL2/README.md)).
- [ ] **Pin and log the environment.** PyTorch, CUDA and driver versions, and a rerun from a clean checkout. The same record #92 lists a GPU driver below version 580 slowing every step by about 35% on otherwise identical H100 nodes.

**Attribute**
- [ ] **Turn lower loss into seconds, and show the control.** A change usually first buys a little loss headroom; cut steps until the loss is just back at the target. Then show that cutting the same steps without your change misses the target.
- [ ] **Judge loss per second, not per step.** A change that needs more steps can still win if each step is faster. Gradient depth is the obvious case here.
- [ ] **Pin every second to a change.** Submit one change, or an ablation table that removes each part in turn. In modded-nanogpt, a post-merge ablation of record #53 measured what each part added ([PR #178](https://github.com/KellerJordan/modded-nanogpt/pull/178#issuecomment-3691858854)), and record #69 was claimed at 1.6 s and merged at 0.4 s after re-timing ([PR #217](https://github.com/KellerJordan/modded-nanogpt/pull/217#issuecomment-3906239159)).

**Doubt**
- [ ] **Distrust a surprising win.** Check for leaks before celebrating. When bigram hashing (record #62) gave an unusually big drop, a maintainer trained on random tokens to confirm the loss could not fall without real data ([PR #201](https://github.com/KellerJordan/modded-nanogpt/pull/201#issuecomment-3770678017)). Here, also confirm no position can read a token it must predict.
- [ ] **Start new parts as no-ops.** New gates, tables or layers start at zero, so step 0 matches the current record exactly. The values they learn then show whether the part was worth adding.

**Ideas**
- [ ] **Say what is ported and what is new.** Borrow from papers and other speedruns, adapt the idea, and name the source.
- [ ] **Log what failed, with the code version it failed on.** A failed idea can work after the code around it changes. As a modded-nanogpt contributor put it, "In an execution driven field, negative results are close to meaningless" ([PR #201](https://github.com/KellerJordan/modded-nanogpt/pull/201#issuecomment-3774553127)).
- [ ] **Say if an AI system did part of the work,** as modded-nanogpt's record table does.
