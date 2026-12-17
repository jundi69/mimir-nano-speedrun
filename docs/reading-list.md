# Reading list: where Mimir's knobs come from

Ordered so that each group explains a part of `train_hrm.py`. Every link was checked on 2026-12-09.

## Start here: the four that explain Mimir

1. **Mimir:** Schneider-Kamp, Nielsen, Barmina, Namazifard, Brok Pirchert, Enevoldsen, Galke Poech. *Mimir: A Sub-2B Hierarchical Reasoning Model Trained on Permissible Data Punches Above Its Weight Class.* arXiv [2608.13517](https://arxiv.org/abs/2608.13517).
   - What DFM built and how it was trained.
   - Their inference ablation is the most useful knob hint: the number of L-stack calls can change with graceful degradation, while changing the number of H-stack calls breaks the model.
2. **HRM-Text:** Wang et al. *HRM-Text: Efficient Pretraining Beyond Scaling.* arXiv [2605.20613](https://arxiv.org/abs/2605.20613).
   - The architecture and objective `train_hrm.py` implements: training on instruction-response pairs with PrefixLM masking.
   - "Warmup deep credit assignment", which is our `bp_min_steps → bp_max_steps` schedule.
3. **HRM:** Wang et al. *Hierarchical Reasoning Model.* arXiv [2506.21734](https://arxiv.org/abs/2506.21734).
   - The original fast L / slow H recurrence, and why gradients flow only through the last calls.
4. **ARC Prize:** *The Hidden Drivers of HRM's Performance on ARC-AGI* (ARC Prize team, 15 Aug 2025). [arcprize.org/blog/hrm-analysis](https://arcprize.org/blog/hrm-analysis).
   - On ARC puzzles, the hierarchy itself added little over a similarly sized transformer; the outer refinement loop did most of the work.
   - That is a puzzle setting, not text, but it is a reason to test which part of the recurrence earns its cost.

## Recurrence and truncated gradients

Knobs: `bp_min_steps`, `bp_max_steps`, `bp_warmup_frac`.

- Bai, Kolter, Koltun. *Deep Equilibrium Models.* arXiv [1909.01377](https://arxiv.org/abs/1909.01377).
- Wu Fung et al. *JFB: Jacobian-Free Backpropagation for Implicit Networks.* arXiv [2103.12803](https://arxiv.org/abs/2103.12803).
- Geng et al. *On Training Implicit Models.* arXiv [2111.05177](https://arxiv.org/abs/2111.05177).

Why backpropagating through only the last few recurrent calls can still train the whole loop. This is the theory behind HRM's one-step gradient, and behind spending compute on more gradient-carrying calls later in training.

## Looped and recurrent-depth transformers

Knobs: `H_cycles`, `L_cycles`, `injection`.

- Dehghani et al. *Universal Transformers.* arXiv [1807.03819](https://arxiv.org/abs/1807.03819).
- Geiping et al. *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.* arXiv [2502.05171](https://arxiv.org/abs/2502.05171).
- Saunshi et al. *Reasoning with Latent Thoughts: On the Power of Looped Transformers.* arXiv [2502.17416](https://arxiv.org/abs/2502.17416).
- Jolicoeur-Martineau. *Less is More: Recursive Reasoning with Tiny Networks.* arXiv [2510.04871](https://arxiv.org/abs/2510.04871).
  - A simpler single-network recursion that beats HRM on puzzles.

## Optimizer and learning rates

Knobs: the optimizer, `lr`, `lr_auto_scaling`, `beta1`, `beta2`.

- Everett et al. *Scaling Exponents Across Parameterizations and Optimizers.* arXiv [2407.05872](https://arxiv.org/abs/2407.05872).
  - Introduces Adam-atan2, Mimir's optimizer: no epsilon, bounded updates.
  - Also gives per-layer learning-rate prescriptions.
- Yang et al. *Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks* (Depth-μP). arXiv [2310.02244](https://arxiv.org/abs/2310.02244).
- Bordelon et al. *Depthwise Hyperparameter Transfer in Residual Networks.* arXiv [2309.16620](https://arxiv.org/abs/2309.16620).
- The two papers above are the √depth argument behind assumption A1.
- Keller Jordan. *Muon: An optimizer for hidden layers in neural networks.* [kellerjordan.github.io/posts/muon](https://kellerjordan.github.io/posts/muon/).
- Liu et al. *Muon is Scalable for LLM Training.* arXiv [2502.16982](https://arxiv.org/abs/2502.16982).
- Wen et al. *Fantastic Pretraining Optimizers and Where to Find Them.* arXiv [2509.02046](https://arxiv.org/abs/2509.02046).
  - Why optimizer wins must be tuned fairly and re-checked at a larger size.

## Attention and objective

- Qiu et al. *Gated Attention for Large Language Models.* arXiv [2505.06708](https://arxiv.org/abs/2505.06708).
  - The per-head sigmoid output gate in every Mimir attention layer.
- Dong et al. *Unified Language Model Pre-training* (UniLM). arXiv [1905.03197](https://arxiv.org/abs/1905.03197).
  - Prefix language modelling: bidirectional over the prompt, causal over the reply.

## Learning-rate schedule

Knobs: `warmup_frac`, `decay_start_frac`, `lr_min_ratio`.

- Hu et al. *MiniCPM.* arXiv [2404.06395](https://arxiv.org/abs/2404.06395).
- Hägele et al. *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations.* arXiv [2405.18392](https://arxiv.org/abs/2405.18392).

Warmup, a long flat phase, then decay at the end: the shape of Micro's schedule, which decays over the last third.

## Speedrun craft

- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): rules, the p<0.01 test, records with logs that print their own code.
- [nanochat](https://github.com/karpathy/nanochat): a size dial; changes must work at every size.
- [Protocol NanoGPT](https://github.com/PluralisResearch/ProtocolNanoGPT): fixed data, batch and parameter budget; a score defined as steps × steady-state step time.
