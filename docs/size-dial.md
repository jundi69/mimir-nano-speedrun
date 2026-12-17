# Size dial: estimated cost per width

**Estimates only.** These come from config arithmetic using DFM's recurrence-aware FLOP formula. No run produced them.

**Fixed across widths:**
- two recurrent stacks of 6 layers;
- H_cycles 3 and L_cycles 5, so 18 recurrent calls per token;
- head dimension 128;
- vocabulary 65,536 with an untied head;
- SwiGLU intermediate size of about 8/3 × width, rounded up to 256.

**Why each cost is a range:** the low end assumes gradients flow through 5 recurrent calls; the high end through all 18. Micro's published recipe warms gradient depth from 2 to 18 calls over the first 4.4% of training, so the high end is the relevant cost for most of a run.

**Hardware:** records run on 8×H100 SXM. The smoke test measures the real speed.

**Assumptions:**
- 25% MFU, borrowed from DFM's 4B model on B200. Small widths will likely run lower, so their real cost is higher.

| Width | Parameters (est.) | GFLOP per training token | Minutes per 1B tokens on 8×H100 |
|---|---|---|---|
| 256 | 45M | 0.41–0.70 | 3.5–6 |
| 512 | 111M | 1.43–2.58 | 12–22 |
| 768 | 193M | 2.88–5.27 | 24–44 |
| 1024 (Micro) | 301M (Micro reports 311M) | 5.07–9.40 | 43–79 |

For comparison, GPT-2 124M costs about 0.74 GFLOP per training token.
