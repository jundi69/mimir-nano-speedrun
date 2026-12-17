#!/usr/bin/env bash
# Smoke test on one fresh 8xH100 node. Run from the repo root: bash tools/smoke_test.sh
# Checks the environment, builds a small data slice, then times short runs at full gradient depth
# (bp_min_steps=bp_max_steps=18) at widths 256 and 512 on all 8 GPUs. After the timed runs, so it cannot
# slow them down, it fetches the full data for baseline runs in the background: a download when
# DATA_REPO and DATA_REVISION name a pushed copy (data/hub.py), or a build here with FULL_BUILD=1.
# Writes everything to logs/smoke_<time>/.
set -euo pipefail
OUT="logs/smoke_$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
STEPS="${STEPS:-150}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1  # as run.sh and DFM's B-size launch script
MICRO="${MICRO:-32768}"

echo "== GPUs and other processes (must be none)" | tee "$OUT/env.txt"
nvidia-smi --query-gpu=index,name,memory.total --format=csv | tee -a "$OUT/env.txt"
nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tee -a "$OUT/env.txt"
nvidia-smi topo -m | tee -a "$OUT/env.txt"

python -c "import torch; print('torch before install', torch.__version__)" | tee -a "$OUT/env.txt" || true
pip install -q -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())" | tee -a "$OUT/env.txt"
# A failing test is logged, not fatal: the timed runs still tell us something on a paid node
python -m pytest tests -q -p no:cacheprovider -k "not fa3_matches" 2>&1 | tail -3 | tee "$OUT/tests.txt" || true

# FlashAttention 3, the attention DFM's code runs on H100 (train_hrm.py attn_backend=fa3), never measured
# there by DFM. A probe that cannot stop the script: PyTorch's prebuilt wheel for this torch's CUDA version,
# then the GPU check against plain attention. The fa3 runs below happen only if both pass.
FA3=no
CU=$(python -c "import torch; print(torch.version.cuda.replace('.', ''))")
if pip install -q flash-attn-3 --no-deps --index-url "https://download.pytorch.org/whl/cu$CU" > "$OUT/fa3_install.txt" 2>&1 \
        && python -m pytest tests -q -s -p no:cacheprovider -k fa3_matches > "$OUT/fa3_parity.txt" 2>&1 \
        && grep -q "1 passed" "$OUT/fa3_parity.txt"; then
    FA3=yes
fi
pip show flash-attn-3 2>/dev/null | grep -i "^version" | tee -a "$OUT/env.txt" || true
echo "flash-attn-3 usable: $FA3 (install log $OUT/fa3_install.txt, check $OUT/fa3_parity.txt)" | tee -a "$OUT/env.txt"

echo "== small data slice for timing"
python data/prepare_data.py --out data/smoke --tokens-per-language 50000000 --val-tokens-per-language 2000000 \
    2>&1 | tee "$OUT/data_smoke.txt"

# Widths 256 and 512, then width 512 with one change each: the fixed-size output head (README, "Ideas to try") and,
# when FlashAttention 3 works, FlexAttention in its place. One run each: not a record claim. A failed run is
# logged in failures.txt; a failed FlashAttention 3 run is repeated with FlexAttention; the script goes on.
timed_run() {  # width, fixed_head, attention, log name, then any extra key=value settings
    echo "== 8 GPUs, width $1, fixed_head=$2, attention $3, ${*:5} $STEPS steps at full gradient depth"
    TORCH_LOGS=recompiles torchrun --standalone --nproc_per_node=8 train_hrm.py \
        train_path=data/smoke/train val_path=data/smoke/val val_max_tokens=2000000 attn_backend=$3 \
        hidden_size=$1 num_heads=$(($1 / 128)) bp_min_steps=18 bp_max_steps=18 fixed_head=$2 \
        micro_batch_tokens=$MICRO max_steps=$STEPS val_every=0 log_dir="$OUT" "${@:5}" 2>&1 | tee "$OUT/$4.txt"
}
if [ "$FA3" = yes ]; then RUNS="256:false:fa3 512:false:fa3 512:true:fa3 512:false:flex"
else RUNS="256:false:flex 512:false:flex 512:true:flex"; fi
for RUN in $RUNS; do
    IFS=: read -r W FH ATTN <<< "$RUN"
    NAME="run_w$W"; [ "$FH" = true ] && NAME="${NAME}_fixedhead"; [ "$ATTN" = flex ] && NAME="${NAME}_flex"
    if ! timed_run "$W" "$FH" "$ATTN" "$NAME"; then
        echo "$NAME failed" | tee -a "$OUT/failures.txt"
        if [ "$ATTN" = fa3 ]; then
            timed_run "$W" "$FH" flex "${NAME}_flex_fallback" || echo "${NAME}_flex_fallback failed" | tee -a "$OUT/failures.txt"
        fi
    fi
done
# DFM's XXS shape (width 256, 3 layers per level): the cost of one cheap screening run at DFM's smallest size
ATTN0=flex; [ "$FA3" = yes ] && ATTN0=fa3
timed_run 256 false "$ATTN0" run_xxs layers_per_stack=3 || echo "run_xxs failed" | tee -a "$OUT/failures.txt"

# The first port (commit 513c078: DDP with bf16 autocast over fp32 weights, 3 GPU waits per step, eager
# head) at width 512 on the same data and node: a first look at what the move to DFM's FSDP setup
# changed on our model. Several changes at once, so it does not isolate DDP against FSDP. One run.
echo "== 8 GPUs, width 512, the first port (513c078)"
git worktree remove --force /tmp/mimir_513c078 2> /dev/null || true
git worktree prune
git worktree add -f /tmp/mimir_513c078 513c078 > /dev/null
TORCH_LOGS=recompiles torchrun --standalone --nproc_per_node=8 /tmp/mimir_513c078/train_hrm.py \
    train_path=data/smoke/train val_path=data/smoke/val val_max_tokens=2000000 \
    hidden_size=512 num_heads=4 bp_min_steps=18 bp_max_steps=18 \
    micro_batch_tokens=$MICRO max_steps=$STEPS val_every=0 log_dir="$OUT" \
    2>&1 | tee "$OUT/run_w512_first_port.txt" || echo "run_w512_first_port failed" | tee -a "$OUT/failures.txt"
git worktree remove --force /tmp/mimir_513c078

echo "== results (tokens/s = tokens / train_time_s; peak_mem_gib per GPU)"
grep -H "^params\|RESULT" "$OUT"/run_*.txt || true
cat "$OUT/failures.txt" 2> /dev/null || echo "no failed runs"
echo "== recompilations (TORCH_LOGS=recompiles); any between the warmup and the final validation cost timed seconds"
grep -H "Recompiling" "$OUT"/run_*.txt || echo "none"

# Full data only now: a build or download during the timed runs would compete for CPU, disk and network.
if [ -n "${DATA_REPO:-}" ]; then
    echo "== downloading the full data from $DATA_REPO in the background: $OUT/data_full.txt"
    nohup python data/hub.py pull --repo "$DATA_REPO" --revision "$DATA_REVISION" --out data/mimir_nano \
        > "$OUT/data_full.txt" 2>&1 &
elif [ "${FULL_BUILD:-0}" = "1" ]; then
    echo "== full data build in the background (for baseline runs): $OUT/data_full.txt"
    nohup python data/prepare_data.py --out data/mimir_nano > "$OUT/data_full.txt" 2>&1 &
else
    echo "== no full data: set DATA_REPO to download it, or FULL_BUILD=1 to build it here"
fi
echo "Logs in $OUT. Any full data build or download keeps running: tail $OUT/data_full.txt"
