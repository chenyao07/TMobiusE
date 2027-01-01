# MöbiusE INT8 single card, split (SoA) data1/data2 tables — matches Task-HardwareAcceleration.md.
#
# Run from this directory (mobiuse-kernel):
#
#   make help              # show this help
#   make                   # build test_bin train_bin eval_bin
#   make test              # build and run kernel unit tests (CPU reference per kernel)
#   make train             # full FB15K train; append total time to timing.log
#   make eval              # filtered eval; append total time to timing.log
#   make bench             # dim=512, neg=256, batch=1000 timing vs ../bench_dglke_transe_epoch.py
#   make clean             # remove binaries
#
# Train (defaults: n=5120, dim=10240, q=2, gamma=75000, neg=256 shared per chunk, batch=1024,
#        lr_shift=8 i.e. lr=2^-16, epochs=1000):
#
#   make train
#   make train TRAIN_ARGS='--epochs 1 --gpu 0'
#   ./train_bin --data ../data/FB15k --epochs 1
#
# Train options (pass via TRAIN_ARGS or ./train_bin ...):
#   --data PATH            FB15K directory (default ../data/FB15k)
#   --epochs N             Full passes over train (default 1000)
#   --batch-size N         Positives per step; shared mode rounds up to a multiple of K (default 1024)
#   --neg-mode MODE        shared: K negatives per chunk of K positives, head+tail (default);
#                          independent: K tail + K head negatives per positive, a draw that hits a
#                          training triple is redrawn (at most 10 draws)
#   --neg-sample-size K    Negatives per chunk (shared) or per side per positive (independent) (default 256)
#   --num-rings N          M^2 copies; dim=2N, N multiple of 4 (default 5120)
#   --margin N             Hinge gamma in UINT8 distance units (default 75000)
#   --k N                  k_alpha with q=2^k (default 1 => q=2)
#   --lr-shift S           lr = 2^(-8-S): H += Acc>>S, Acc &= 2^S-1 (default 8)
#   --seed N               RNG seed (default 1)
#   --gpu N                CUDA device (default 0)
#   --omp-threads N        OpenMP threads for neg sampling (default 4)
#   --checkpoint PATH      Output binary (default ../checkpoints/mobiuse_int8_fb15k.bin)
#
# Evaluate filtered MR / MRR / HIT@10 / HIT@3 / HIT@1:
#
#   make eval
#   make eval EVAL_ARGS='--gpu 0'
#   ./eval_bin --checkpoint ../checkpoints/mobiuse_int8_fb15k.bin --data ../data/FB15k
#
# Timing: train/eval wall times are printed and appended to timing.log

NVCC := /usr/local/cuda/bin/nvcc
NVCCFLAGS := -O3 -std=c++17 -arch=sm_70 -Wno-deprecated-gpu-targets
PYTHON ?= ../.venv/bin/python

DATA ?= ../data/FB15k
CHECKPOINT ?= ../checkpoints/mobiuse_int8_fb15k.bin
TRAIN_ARGS ?=
EVAL_ARGS ?=
BENCH_ARGS ?= --num-rings 256 --neg-sample-size 256 --batch-size 1000 --margin 3750 --epochs 5
TIMING_LOG ?= timing.log

.PHONY: all test train eval bench clean help

all: test_bin train_bin eval_bin

help:
	@sed -n '1,43p' $(firstword $(MAKEFILE_LIST))

test_bin: test.cu mobius.cu mobius.cuh mobius_step.cuh
	$(NVCC) $(NVCCFLAGS) -o test_bin test.cu mobius.cu

train_bin: train.cu mobius.cu mobius.cuh mobius_step.cuh
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp -o train_bin train.cu mobius.cu

eval_bin: eval.cu mobius.cu mobius.cuh mobius_step.cuh
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp -o eval_bin eval.cu mobius.cu

test: test_bin
	./test_bin

train: train_bin
	@mkdir -p $(dir $(CHECKPOINT))
	@echo "==== train start $$(date -Is) ====" | tee -a $(TIMING_LOG)
	./train_bin --data $(DATA) --checkpoint $(CHECKPOINT) $(TRAIN_ARGS) 2>&1 | tee -a $(TIMING_LOG)
	@echo "==== train end $$(date -Is) ====" | tee -a $(TIMING_LOG)

eval: eval_bin
	@echo "==== eval start $$(date -Is) ====" | tee -a $(TIMING_LOG)
	./eval_bin --data $(DATA) --checkpoint $(CHECKPOINT) $(EVAL_ARGS) 2>&1 | tee -a $(TIMING_LOG)
	@echo "==== eval end $$(date -Is) ====" | tee -a $(TIMING_LOG)

bench: train_bin
	@echo "==== bench start $$(date -Is) ====" | tee -a $(TIMING_LOG)
	./train_bin --data $(DATA) --checkpoint /tmp/mobiuse_bench.bin $(BENCH_ARGS) 2>&1 | tee -a $(TIMING_LOG)
	$(PYTHON) ../bench_dglke_transe_epoch.py --data $(DATA) --hidden-dim 512 --neg-sample-size 256 --batch-size 1000 --dist l1 2>&1 | grep -v -i warn | tee -a $(TIMING_LOG)
	$(PYTHON) ../bench_dglke_transe_epoch.py --data $(DATA) --hidden-dim 512 --neg-sample-size 256 --batch-size 1000 --dist l2 2>&1 | grep -v -i warn | tee -a $(TIMING_LOG)
	@echo "==== bench end $$(date -Is) ====" | tee -a $(TIMING_LOG)

clean:
	rm -f test_bin train_bin eval_bin
