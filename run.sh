#!/bin/bash
# One training run on one 8xH100 node. Extra key=value arguments override hyperparameters,
# for example: ./run.sh seed=1
# One CPU thread per process, as DFM's launch script for its B-size DFM15 run sets
# (scripts/schedule_B_dfm15_epoch1.py, TRAIN_ENV)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 train_hrm.py "$@"
