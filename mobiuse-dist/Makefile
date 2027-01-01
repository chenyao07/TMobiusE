# Multi-GPU MöbiusE INT8 (single process, NCCL) — matches ../Task-DistributedMobiusE.md.
#
# Run from this directory (mobiuse-dist):
#
#   make help              # show this help
#   make                   # build production bins + ../mobiuse-kernel/eval_bin (not train_bin_diag)
#   make partitions        # require committed METIS partitions; missing files stop
#   make test              # kernel unit tests on split data1/data2 tables (half edges, masks,
#                          # shared/independent negatives, relation sums, push)
#   make smoke             # deps, unit tests, short FB15k P4 + WN18 + Freebase 2 epoch + Wikidata5M 1 epoch
#   make verify-quality    # frozen paper recipes, serial: eval each frozen ckpt (train if missing;
#                          # RETRAIN=1 retrains), results/quality/quality.md vs paper-protocol snapshots
#   make verify            # ours only, serial: quality → scalability → memory-main → memory
#   make verify-ablation   # formal A04–A14 + F01 + E01 e76, serial and resumable; one item: make abl-a11
#                          # reports in ablation/formal/<id>/report.md + summary.md
#   make verify-all        # serial: verify → verify-ptq → verify-ablation
#   make verify-scalability # 2-GPU arms + WN18 seed-1 1/4 GPU; timing arms if quality logs missing
#   make verify-memory-main # e=3 shorts into results/memory_main
#   make verify-memory     # paper memory table from results/memory_main; fails if shorts missing
#   make verify-sensitivity / sens-g01|sens-g02|sens-g03  # G01–G03 (G04 skipped); G02 K=16 → hard=15
#   make verify-partition  # alias → abl-f01 (F01 lives under verify-ablation)
#   make verify-engine     # optional short align only (../engine-ref); formal E01 is abl-e01 / verify-ablation
#   make report            # our tables under results/report/ vs reference/
#   make doctor            # environment preflight
#   make fetch-data        # download/prep datasets and check §8.17 hashes
#   make setup-repro       # partitions, data, compile, smoke, torch/numpy
#   make reproduce-quick   # FB15k-only quick path
#   make reproduce-all     # doctor → setup-repro → verify-all → report; RESUME=1 / RETRAIN=1
#   make train             # full train of DATASET on GPUS GPUs; append to timing.log
#   make speedup           # dim=10240: 1 GPU vs GPUS GPUs, SPEEDUP_EPOCHS epochs each
#   make eval              # filtered eval (text datasets) of the gathered checkpoint with ../mobiuse-kernel/eval_bin
#   make eval_fb_bin       # DGL-KE sampled protocols (Freebase / Wikidata5M diagnostic)
#   make eval_full_filtered  # Wikidata5M formal: full-entity Filtered + Average (binary layout)
#   make eval_full_filtered_diag  # Wikidata5M quality diag: Head/Tail + P50/P90/P99; --dump-ranks TSV; --train-entities
#   make train_bin_diag    # Wikidata5M quality diag trainer (--diag-stats hinge + pre-clip steps)
#   make ablation-residual # A04: isolated no-residual binary, unit checks, FB15k K32 short train
#   make test-scalar       # A05: scalar pair_dist4 unit checks, including boundary lanes
#   make ablation-scalar   # A05: Packed vs Scalar FB15k K32 short-train equivalence, no timing
#   make test-pairwise-fwd # A06: Shared pairwise forward unit checks (operand order, carry, sentinels)
#   make ablation-pairwise-fwd # A06: Pairwise Shared K32 / Hard short trains, no timing
#   make test-pairwise     # A07: Shared pairwise forward+backward grad/update unit checks
#   make ablation-pairwise # A07: Pairwise Shared K32 / Hard short trains, no timing
#   make test-direct       # A08: Direct entity aggregation (merged G, cancel, mask, update)
#   make ablation-direct   # A08: Direct Shared K32 / Hard short trains, no timing
#   make test-fulledge     # A09: Full-edge bilateral dist only; disabled hinge/actives zero
#   make ablation-fulledge # A09: FB15k P4 Shared short train half vs --edge full, no timing
#   make partitions-a10    # A10: METIS-only Off + --start refined On under partitions/ablation/a10/
#   make ablation-refine   # A10: FB15k P4 Shared short trains Off/On + side/units max/mean report
#   make ablation-cpu-overlap # A11: FB15k P4 Shared short train Complete vs --no-cpu-overlap
#   make ablation-comm-overlap # A12: FB15k P4 Shared short train Complete vs --no-comm-overlap
#   make ablation-replica-push # A13: FB15k P4 Shared short train ondemand vs --replica-push full
#   make ablation-rel-sync     # A14: FB15k P4 Shared short train reduce vs --rel-gather (+ --profile-rel)
#   make partitions-f01        # F01: Wikidata5M METIS/Random init+refine under partitions/ablation/f01/
#   make ablation-partition    # F01: short trains METIS vs Random (only --partition differs)
#   python diag_w5m_cardinality.py / diag_w5m_false_neg.py  # Task §基数与假负诊断（不长训）
#   python diag_w5m_hpt_head_neg.py  # Task §高 HPT 换头负样本质量对照（离线；sxma ckpt 可选）
#   make clean             # remove binaries
#
# DATASET = FB15k (default) | WN18 | Wikidata5M | Freebase, read from ../data/DATASET; e.g.
#   make train DATASET=WN18 TRAIN_ARGS="--neg-sample-size 5 ..."   (Wikidata5M formal: eval_full_filtered)
#
# Train options (pass via TRAIN_ARGS or ./train_bin ...):
#   --gpus P               GPUs = partitions (default 4)
#   --partition PATH       Entity -> part file (default partitions/<data dir name>_P<P>.txt)
#   --batch-size N         Per GPU per step, full-edge equivalents, multiple of the chunk length (default 1024)
#   --neg-mode M           shared (default): K negatives per chunk of K positives, both sides;
#                          independent: K tail + K head negatives per positive, chunks of 256 positives
#                          bern: K entities per positive, same entity both sides, chunks of min(K, 32);
#                                staged bern_dist/bern_backward, batch is not rounded up to 256.
#                                Capacity is (units+8)*K when K<=32 and --hard is off; otherwise
#                                2*batch+2*min(K, 32)
#                          bernoulli: TransH/OpenKE one-sided corruption; each of K slots flips a coin
#                                with p_head[r]=tph/(tph+hpt) (train-only); idle side = replaced entity
#                                (scores 0). Layout/schedule like independent; exclusive with
#                                intimate/mix/hop/orphan/vis-hard; deg-neg/filter/hard OK
#   --no-overlap           Serialize communication with compute and CPU sampling (for comparison)
#   --rel-gather           Relation SUM: every GPU sums all slots itself (default: reduce-scatter over NVLink)
#   --profile-rel          Time relation-sync Phase B (CUDA events); app-layer rel/push bytes always logged
#   --nccl-rel             Relation SUM via NCCL allreduce (uint8) + mobius_rel_add
#   --filter               Drop sampled negatives that form a training triple (GPU hash set;
#                          independent/bern: also redrawn on the CPU, up to 10 draws)
#   --inv-filter           With --filter: also drop triples implied by inverse relations learned
#                          from train only (coverage >= 0.5; for WN18-style paired inverses)
#   --max-step C           Clamp each coordinate's step per update to +-C (0 = off; C * gpus <= 127)
#   --save-every N         Also write <checkpoint>.e<epoch> every N epochs (not timed); see sweep.sh
#   --init-spread W        Entity init within W values around 128 (0 = whole ring)
#   --deg-neg F            Fraction F of the K negatives taken from the step's positives (0 = off)
#   --intimate             independent only: tail / head negatives drawn among the tails / heads of
#                          the positive's relation in the train set (type-constrained)
#   --uniformixinti U I    With --intimate: per side, U uniform + I relation-constrained + (K-U-I)
#                          degree negatives (U>=0, I>=1, U+I<=K)
#   --hop-neg H            independent only: negatives from the replaced entity's H-hop neighborhood
#                          on the train undirected graph (0 = off; exclusive with deg-neg/intimate/mix/orphan-neg)
#   --orphan-neg B         independent only: non-orphan positives keep B of K uniform negatives per side;
#                          orphans use full K (0 = off; exclusive with deg-neg/intimate/mix/hop-neg)
#   --hard k               Train only the k largest hinge scores of the K negatives per positive per side (0 = off)
#   --semi-hard ks         Keep up to ks scores with 0 < s < margin per positive per side (0 = off); with --hard,
#                          hard band is s >= margin only (dual budget, no cross-band fill)
#   --vis-hard kv          With --intimate: [0,kv) nearest visible by model dist, [kv,K) intimate
#                          (1<=kv<K; exclusive with uniformixinti/deg-neg/hop-neg/orphan-neg; hard/semi
#                          then only trim the intimate segment)
#   --vis-hard-cand M      With --vis-hard: score only M uniform visible candidates (0 = all visible)
#   --vis-hard-every N     With --vis-hard: refresh forced-slot cache every N steps (0 same as 1)
#   --adv-cand M           independent: score M uniform candidates per side, then keep K slots
#                          (0 = off). --adv-uniform U of them are uniform draws; the rest use
#                          P ∝ exp(-dist/T) with --adv-temp T. Default off, bit-identical.
#   --cpu-threads T        Host threads per GPU for step preparation (0 = auto)
#   --edge half|full|full-grad  train_bin_ablate only (A09): full = bilateral neg distances;
#                          full-grad = dist+scores+grad on both sides; default half
#   --no-cpu-overlap       train_bin_ablate only (A11): wait fwd+bwd before preparing the next batch;
#                          keeps GPU comm/aux overlap (unlike --no-overlap)
#   --no-comm-overlap      train_bin_ablate only (A12): serialize rel∥grad_right and push∥remaining add;
#                          keeps CPU overlap (unlike --no-overlap)
#   --replica-push MODE    train_bin_ablate only (A13): ondemand (default) | full (every owner→replica)
#   --walk                 Draw each step's batch by random-walk visit probability (with replacement)
#   --walk-starts X        Directed walks, starts by out-degree (0 = number of entities)
#   --walk-length L        Steps per walk (default 10)
#   --walk-weights W       walk (default) | shuffled (walk counts permuted over the triples) |
#                          uniform (no walk, all triples weigh 1): controls for --walk
#   --data --epochs --neg-sample-size --num-rings --margin --k --lr-shift --seed --checkpoint
#                          as in ../mobiuse-kernel (default n=5120, dim=10240, q=2, gamma=75000)
# train_bin_diag only:
#   --diag-stats           Sample hinge + pre-clip step stats on epochs 1/5/10/15/20 (forces --no-overlap)
#   --diag-sample-steps N  Steps to sample at the start of each probe epoch (default 100)

NVCC := /usr/local/cuda/bin/nvcc
# Production: no step probe, no -rdc. train_bin_diag keeps the probe and -rdc=true.
NVCCFLAGS := -O3 -std=c++17 -arch=sm_70 -Wno-deprecated-gpu-targets
NVCCFLAGS_DIAG := $(NVCCFLAGS) -rdc=true -DMOBIUSE_DIAG_STEP
PYTHON ?= $(shell test -x ../.venv/bin/python && echo ../.venv/bin/python || \
	(test -x /usr/local/anaconda3/bin/python3 && echo /usr/local/anaconda3/bin/python3 || echo python3))

DATASET ?= FB15k
DATA ?= ../data/$(DATASET)
# Override: export DATA_ROOT=/path/to/data. Default: ../../data (sibling of repo) else ../data.
DATA_ROOT ?= $(firstword $(wildcard $(abspath ../../data)) $(wildcard $(abspath ../data)) $(abspath ../../data))
GPUS ?= 4
CHECKPOINT ?= ../checkpoints/mobiuse_dist_$(shell echo $(DATASET) | tr A-Z a-z).bin
TRAIN_ARGS ?=
EVAL_ARGS ?=
SPEEDUP_EPOCHS ?= 10
TIMING_LOG ?= timing.log

.PHONY: all partitions test train train-fb speedup eval clean help ablation-residual test-noresidual \
	ablation-scalar test-scalar ablation-pairwise-fwd test-pairwise-fwd \
	ablation-pairwise test-pairwise ablation-direct test-direct \
	ablation-fulledge test-fulledge partitions-a10 ablation-refine ablation-cpu-overlap \
	ablation-comm-overlap ablation-replica-push ablation-rel-sync partitions-f01 ablation-partition \
	smoke verify-quality verify-ablation verify-engine verify-scalability verify-memory \
	verify-memory-main verify-sensitivity sens-g01 sens-g02 sens-g03 verify-partition \
	verify verify-all verify-ptq report doctor fetch-data setup-repro \
	reproduce-quick reproduce-all \
	abl-a04 abl-a05 abl-a06 abl-a07 abl-a08 abl-a09 abl-a10 \
	abl-a11 abl-a12 abl-a13 abl-a14 abl-f01 abl-e01 \
	abl-resample-p1 abl-resample-p4 abl-hubs-0 abl-hubs-1000 abl-hubs-5000 \
	abl-halfedge-fb15k abl-halfedge-freebase \
	sca-fb15k_p2 sca-wn18_p1 sca-wn18_p2 sca-wn18_p4 sca-freebase_p2_d80 sca-w5m_p2_b8192 \
	sca-fb15k_p1 sca-fb15k_p4 sca-w5m_p1 sca-w5m_p4_b8192 sca-freebase_p1_d80 sca-freebase_p4_d80

# A04 compile-time residual-off artifacts stay out of the production kernel.o / train_bin.
NORESIDUAL_DIR := build/noresidual
NVCCFLAGS_NORESIDUAL := $(NVCCFLAGS) -DMOBIUSE_NO_RESIDUAL
A04_DATA ?= $(DATA)
A04_EPOCHS ?= 3
A04_SEED ?= 11
A04_GPU ?= 0
A04_LOGDIR ?= ablation/a04/noresidual_short
# NCCL: override with NCCL_HOME, or NCCL_INCLUDE+NCCL_LIBDIR. Else system CUDA, then pip wheel via $(HOME)/python site.
NCCL_FROM_PY := $(shell python3 -c 'import pathlib,site;\
cands=list(site.getsitepackages())+[site.getusersitepackages()];\
\
print(next((str(pathlib.Path(p)/"nvidia/nccl/include/nccl.h") for p in cands if (pathlib.Path(p)/"nvidia/nccl/include/nccl.h").is_file()),""))' 2>/dev/null)
ifdef NCCL_HOME
NCCL_INCLUDE ?= $(NCCL_HOME)/include
NCCL_LIBDIR ?= $(NCCL_HOME)/lib
else ifneq ($(wildcard $(NCCL_INCLUDE)/nccl.h),)
# keep caller-provided NCCL_INCLUDE / NCCL_LIBDIR
else
NCCL_ROOT := $(firstword $(wildcard /usr/local/cuda/include/nccl.h) $(wildcard /usr/include/nccl.h) $(NCCL_FROM_PY) $(wildcard $(HOME)/.local/lib/python*/site-packages/nvidia/nccl/include/nccl.h))
ifeq ($(NCCL_ROOT),/usr/local/cuda/include/nccl.h)
NCCL_INCLUDE := /usr/local/cuda/include
NCCL_LIBDIR := /usr/local/cuda/lib64
else ifeq ($(NCCL_ROOT),/usr/include/nccl.h)
NCCL_INCLUDE := /usr/include
NCCL_LIBDIR := /usr/lib/x86_64-linux-gnu
else ifneq ($(NCCL_ROOT),)
NCCL_INCLUDE := $(patsubst %/,%,$(dir $(NCCL_ROOT)))
NCCL_LIBDIR := $(abspath $(NCCL_INCLUDE)/../lib)
else
NCCL_INCLUDE :=
NCCL_LIBDIR :=
endif
endif
# Wheels often ship only libnccl.so.2. Keep a local linker name without modifying the wheel.
NCCL_LINKDIR := build/nccl
NCCL_FLAGS := $(if $(NCCL_INCLUDE),-I$(NCCL_INCLUDE),) -L$(NCCL_LINKDIR)
NCCL_LINK := -lnccl
A04_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH) CUDA_VISIBLE_DEVICES=$(A04_GPU)

# A05 compile-time scalar distance. Production kernel.o / train_bin stay packed.
SCALAR_DIR := build/scalar
NVCCFLAGS_SCALAR := $(NVCCFLAGS) -DMOBIUSE_SCALAR_DIST
A05_DATA ?= $(DATA)
A05_EPOCHS ?= 3
A05_SEED ?= 11
A05_GPU ?= 0
A05_LOGDIR ?= ablation/a05
A05_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH) CUDA_VISIBLE_DEVICES=$(A05_GPU)

# A06 compile-time Shared pairwise forward. Production kernel.o / train_bin stay tiled.
PAIRWISE_FWD_DIR := build/pairwise_fwd
NVCCFLAGS_PAIRWISE_FWD := $(NVCCFLAGS) -DMOBIUSE_PAIRWISE_FWD
A06_DATA ?= $(DATA)
A06_EPOCHS ?= 3
A06_SEED ?= 11
A06_GPU ?= 0
A06_LOGDIR ?= ablation/a06
A06_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH) CUDA_VISIBLE_DEVICES=$(A06_GPU)

# A07 compile-time Shared pairwise forward+backward. Production stays tiled+fused.
PAIRWISE_DIR := build/pairwise
NVCCFLAGS_PAIRWISE := $(NVCCFLAGS) -DMOBIUSE_PAIRWISE
A07_DATA ?= $(DATA)
A07_EPOCHS ?= 3
A07_SEED ?= 11
A07_GPU ?= 0
A07_LOGDIR ?= ablation/a07
A07_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH) CUDA_VISIBLE_DEVICES=$(A07_GPU)

# A08 compile-time Direct entity aggregation. Production stays per-row gather add_kernel.
DIRECT_DIR := build/direct
NVCCFLAGS_DIRECT := $(NVCCFLAGS) -DMOBIUSE_DIRECT_AGG
A08_DATA ?= $(DATA)
A08_EPOCHS ?= 3
A08_SEED ?= 11
A08_GPU ?= 0
A08_LOGDIR ?= ablation/a08
A08_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH) CUDA_VISIBLE_DEVICES=$(A08_GPU)

# A09 host scheduling Full-edge (bilateral dist only). Production train_bin stays Half-edge.
ABLATE_DIR := build/ablate
NVCCFLAGS_ABLATE := $(NVCCFLAGS) -DMOBIUSE_TRAIN_ABLATE
A09_DATA ?= $(DATA)
A09_EPOCHS ?= 3
A09_SEED ?= 11
A09_GPUS ?= 4
A09_LOGDIR ?= ablation/a09
A09_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH)

# A10 partition refine On/Off. Independent partition files; does not overwrite partitions/FB15k_P4.txt.
A10_DATA ?= $(DATA)
A10_EPOCHS ?= 3
A10_SEED ?= 11
A10_PART_SEED ?= 1
A10_GPUS ?= 4
A10_LOGDIR ?= ablation/a10
A10_PARTDIR ?= partitions/ablation/a10
A10_OFF ?= $(A10_PARTDIR)/FB15k_P4_metis.txt
A10_ON ?= $(A10_PARTDIR)/FB15k_P4_refined.txt
A10_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH)

# A11 CPU–GPU overlap On/Off. Both arms: train_bin_ablate; Off uses --no-cpu-overlap only.
A11_DATA ?= $(DATA)
A11_EPOCHS ?= 3
A11_SEED ?= 11
A11_GPUS ?= 4
A11_LOGDIR ?= ablation/a11
A11_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH)

# A12 cross-GPU comm overlap On/Off. Both arms: train_bin_ablate; Off uses --no-comm-overlap only.
A12_DATA ?= $(DATA)
A12_EPOCHS ?= 3
A12_SEED ?= 11
A12_GPUS ?= 4
A12_LOGDIR ?= ablation/a12
A12_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH)

# A13 on-demand vs full replica push. Both arms: train_bin_ablate; full uses --replica-push full.
A13_DATA ?= $(DATA)
A13_EPOCHS ?= 3
A13_SEED ?= 11
A13_GPUS ?= 4
A13_LOGDIR ?= ablation/a13
A13_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH)

# A14 relation sync reduce vs gather. Both arms: production train_bin + --profile-rel.
A14_DATA ?= $(DATA)
A14_EPOCHS ?= 3
A14_SEED ?= 11
A14_GPUS ?= 4
A14_LOGDIR ?= ablation/a14
A14_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH)

# F01 METIS vs Random (Wikidata5M). Independent partition files; formal partitions/* untouched.
F01_DATA ?= $(DATA_ROOT)/Wikidata5M
F01_EPOCHS ?= 1
F01_TRAIN_SEED ?= 11
F01_PART_SEED ?= 1
F01_GPUS ?= 4
F01_LOGDIR ?= ablation/f01
F01_PARTDIR ?= partitions/ablation/f01
F01_METIS_INIT ?= $(F01_PARTDIR)/Wikidata5M_P4_metis_init.txt
F01_METIS ?= $(F01_PARTDIR)/Wikidata5M_P4_metis_refined.txt
F01_RANDOM_INIT ?= $(F01_PARTDIR)/Wikidata5M_P4_random_init.txt
F01_RANDOM ?= $(F01_PARTDIR)/Wikidata5M_P4_random_refined.txt
F01_RUN = LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH)

# Paths needed by `all` / smoke / verify (must be set before those rules).
FB_DIR := build/fb
KERNEL_DIR := ../mobiuse-kernel
EVAL_BIN := $(KERNEL_DIR)/eval_bin

# Default build for repro (README `make`). Also builds kernel eval_bin for smoke/quality.
# train_bin_diag needs train_diag.cu (not shipped); build it explicitly if needed.
all: test_bin train_bin $(FB_DIR)/train_bin_fb eval_fb_bin eval_full_filtered eval_full_filtered_diag $(EVAL_BIN)

# B2: FP16-storage trainers (additive). Does not alter UINT8 train_bin / train_bin_fb.
FP16_DIR := fp16
train_bin_fp16: $(FP16_DIR)/train_fp16.cu $(FP16_DIR)/kernels_fp16.cuh
	$(NVCC) $(NVCCFLAGS) -o train_bin_fp16 $(FP16_DIR)/train_fp16.cu
# B2 phase-2: Freebase iso-byte FP16 d=128 (num-rings 64), multi-GPU.
$(FB_DIR)/train_bin_fb_fp16: $(FP16_DIR)/train_fb_fp16.cu $(FP16_DIR)/kernels_fp16.cuh $(FP16_DIR)/kernels_fb_fp16.cuh $(NCCL_LINKDIR)/libnccl.so
	mkdir -p $(FB_DIR)
	$(NVCC) $(NVCCFLAGS) $(NCCL_FLAGS) -Xcompiler -fopenmp -o $@ $(FP16_DIR)/train_fb_fp16.cu $(NCCL_LINK)
.PHONY: train_bin_fp16 train_bin_fb_fp16 b2-fb15k-fp16
train_bin_fb_fp16: $(FB_DIR)/train_bin_fb_fp16

help:
	@sed -n '1,95p' $(firstword $(MAKEFILE_LIST))

# Formal partitions are the committed files. Missing files stop; do not regenerate.
partitions/$(DATASET)_P%.txt:
	@echo "missing committed partition $@"; exit 1

partitions:
	@$(PYTHON) check_data.py --root $(DATA_ROOT) --dist . --what partitions

# The batched kernels are the single-card ones of ../mobiuse-kernel; mobius.cu here only adds the
# cross-GPU relation update and the replica push.
KERNEL_SRC := $(KERNEL_DIR)/mobius.cu $(KERNEL_DIR)/mobius.cuh $(KERNEL_DIR)/mobius_step.cuh \
	$(KERNEL_DIR)/diag_step_stats.cuh
DIST_SRC := mobius.cu mobius.cuh $(KERNEL_SRC)

# Filtered eval used by smoke / quality (FB15k, WN18). Built in mobiuse-kernel.
$(EVAL_BIN):
	$(MAKE) -C $(KERNEL_DIR) eval_bin

kernel.o: $(KERNEL_SRC)
	$(NVCC) $(NVCCFLAGS) -c -o kernel.o $(KERNEL_DIR)/mobius.cu

kernel_diag.o: $(KERNEL_SRC)
	$(NVCC) $(NVCCFLAGS_DIAG) -DDIAG_STEP_STATS_DEFINE -c -o kernel_diag.o $(KERNEL_DIR)/mobius.cu

test_bin: test.cu kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS) -o test_bin test.cu mobius.cu kernel.o

$(NCCL_LINKDIR)/libnccl.so: | $(NCCL_LINKDIR)
	@test -n "$(NCCL_LIBDIR)" && test -e "$(NCCL_LIBDIR)/libnccl.so.2" || { echo "libnccl.so.2 not found"; exit 1; }
	ln -sfn "$(abspath $(NCCL_LIBDIR)/libnccl.so.2)" $@

$(NCCL_LINKDIR):
	mkdir -p $@

train_bin: train.cu mobius_fb.cu mobius_fb.cuh kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	$(NVCC) $(NVCCFLAGS) $(NCCL_FLAGS) -Xcompiler -fopenmp -o train_bin train.cu mobius.cu mobius_fb.cu kernel.o $(NCCL_LINK)

# Freebase-only build: same kernel.o, host-side speedups in train_fb.cu. Included in `all` for verify/smoke.
train-fb: $(FB_DIR)/train_bin_fb
$(FB_DIR)/train_bin_fb: train_fb.cu mobius_fb.cu mobius_fb.cuh kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	mkdir -p $(FB_DIR)
	$(NVCC) $(NVCCFLAGS) $(NCCL_FLAGS) -DMOBIUSE_FREEBASE_FAST -Xcompiler -fopenmp -o $@ train_fb.cu mobius.cu mobius_fb.cu kernel.o $(NCCL_LINK)

# Freebase ablation switches (A09 / A11–A13): train_fb.cu + MOBIUSE_TRAIN_ABLATE. Default path must
# reproduce train_bin_fb (checked by verify-ablation against the frozen production log).
FB_ABLATE := $(FB_DIR)/train_bin_fb_ablate
$(FB_ABLATE): train_fb.cu mobius_fb.cu mobius_fb.cuh kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	mkdir -p $(FB_DIR)
	$(NVCC) $(NVCCFLAGS_ABLATE) $(NCCL_FLAGS) -DMOBIUSE_FREEBASE_FAST -Xcompiler -fopenmp -o $@ train_fb.cu mobius.cu mobius_fb.cu kernel.o $(NCCL_LINK)

train_bin_diag: train_diag.cu kernel_diag.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	$(NVCC) $(NVCCFLAGS_DIAG) $(NCCL_FLAGS) -Xcompiler -fopenmp -o train_bin_diag train_diag.cu mobius.cu kernel_diag.o $(NCCL_LINK)

$(NORESIDUAL_DIR):
	mkdir -p $@

$(NORESIDUAL_DIR)/kernel.o: $(KERNEL_SRC) | $(NORESIDUAL_DIR)
	$(NVCC) $(NVCCFLAGS_NORESIDUAL) -c -o $@ $(KERNEL_DIR)/mobius.cu

$(NORESIDUAL_DIR)/train_bin_noresidual: train.cu $(NORESIDUAL_DIR)/kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	$(NVCC) $(NVCCFLAGS_NORESIDUAL) $(NCCL_FLAGS) -Xcompiler -fopenmp -o $@ train.cu mobius.cu mobius_fb.cu $(NORESIDUAL_DIR)/kernel.o $(NCCL_LINK)

$(NORESIDUAL_DIR)/test_noresidual_bin: test_noresidual.cu $(NORESIDUAL_DIR)/kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS_NORESIDUAL) -o $@ test_noresidual.cu mobius.cu $(NORESIDUAL_DIR)/kernel.o

$(SCALAR_DIR):
	mkdir -p $@

$(SCALAR_DIR)/kernel.o: $(KERNEL_SRC) | $(SCALAR_DIR)
	$(NVCC) $(NVCCFLAGS_SCALAR) -c -o $@ $(KERNEL_DIR)/mobius.cu

$(SCALAR_DIR)/train_bin_scalar: train.cu $(SCALAR_DIR)/kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	$(NVCC) $(NVCCFLAGS_SCALAR) $(NCCL_FLAGS) -Xcompiler -fopenmp -o $@ train.cu mobius.cu mobius_fb.cu $(SCALAR_DIR)/kernel.o $(NCCL_LINK)

$(SCALAR_DIR)/test_scalar_bin: test_scalar.cu $(SCALAR_DIR)/kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS_SCALAR) -o $@ test_scalar.cu mobius.cu $(SCALAR_DIR)/kernel.o

$(PAIRWISE_FWD_DIR):
	mkdir -p $@

$(PAIRWISE_FWD_DIR)/kernel.o: $(KERNEL_SRC) | $(PAIRWISE_FWD_DIR)
	$(NVCC) $(NVCCFLAGS_PAIRWISE_FWD) -c -o $@ $(KERNEL_DIR)/mobius.cu

$(PAIRWISE_FWD_DIR)/train_bin_pairwise_fwd: train.cu $(PAIRWISE_FWD_DIR)/kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	$(NVCC) $(NVCCFLAGS_PAIRWISE_FWD) $(NCCL_FLAGS) -Xcompiler -fopenmp -o $@ train.cu mobius.cu mobius_fb.cu $(PAIRWISE_FWD_DIR)/kernel.o $(NCCL_LINK)

$(PAIRWISE_FWD_DIR)/test_pairwise_fwd_bin: test_pairwise_fwd.cu $(PAIRWISE_FWD_DIR)/kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS_PAIRWISE_FWD) -o $@ test_pairwise_fwd.cu mobius.cu $(PAIRWISE_FWD_DIR)/kernel.o

$(PAIRWISE_DIR):
	mkdir -p $@

$(PAIRWISE_DIR)/kernel.o: $(KERNEL_SRC) | $(PAIRWISE_DIR)
	$(NVCC) $(NVCCFLAGS_PAIRWISE) -c -o $@ $(KERNEL_DIR)/mobius.cu

$(PAIRWISE_DIR)/train_bin_pairwise: train.cu $(PAIRWISE_DIR)/kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	$(NVCC) $(NVCCFLAGS_PAIRWISE) $(NCCL_FLAGS) -Xcompiler -fopenmp -o $@ train.cu mobius.cu mobius_fb.cu $(PAIRWISE_DIR)/kernel.o $(NCCL_LINK)

$(PAIRWISE_DIR)/test_pairwise_bin: test_pairwise.cu $(PAIRWISE_DIR)/kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS_PAIRWISE) -o $@ test_pairwise.cu mobius.cu $(PAIRWISE_DIR)/kernel.o

$(DIRECT_DIR):
	mkdir -p $@

$(DIRECT_DIR)/kernel.o: $(KERNEL_SRC) | $(DIRECT_DIR)
	$(NVCC) $(NVCCFLAGS_DIRECT) -c -o $@ $(KERNEL_DIR)/mobius.cu

$(DIRECT_DIR)/train_bin_direct: train.cu $(DIRECT_DIR)/kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so
	$(NVCC) $(NVCCFLAGS_DIRECT) $(NCCL_FLAGS) -Xcompiler -fopenmp -o $@ train.cu mobius.cu mobius_fb.cu $(DIRECT_DIR)/kernel.o $(NCCL_LINK)

$(DIRECT_DIR)/test_direct_bin: test_direct.cu $(DIRECT_DIR)/kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS_DIRECT) -o $@ test_direct.cu mobius.cu $(DIRECT_DIR)/kernel.o

$(ABLATE_DIR):
	mkdir -p $@

# Host-only switch: links production kernel.o; does not rebuild or replace it.
$(ABLATE_DIR)/train_bin_ablate: train.cu kernel.o $(DIST_SRC) $(NCCL_LINKDIR)/libnccl.so | $(ABLATE_DIR)
	$(NVCC) $(NVCCFLAGS_ABLATE) $(NCCL_FLAGS) -Xcompiler -fopenmp -o $@ train.cu mobius.cu mobius_fb.cu kernel.o $(NCCL_LINK)

$(ABLATE_DIR)/test_fulledge_bin: test_fulledge.cu kernel.o $(DIST_SRC) | $(ABLATE_DIR)
	$(NVCC) $(NVCCFLAGS) -o $@ test_fulledge.cu mobius.cu kernel.o

eval_fb_bin: eval_fb.cu kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp -o eval_fb_bin eval_fb.cu mobius.cu kernel.o

eval_full_filtered: eval_full_filtered.cu kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp -o eval_full_filtered eval_full_filtered.cu mobius.cu kernel.o

eval_full_filtered_diag: eval_full_filtered_diag.cu kernel.o $(DIST_SRC)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp -o eval_full_filtered_diag eval_full_filtered_diag.cu mobius.cu kernel.o

test: test_bin
	./test_bin

train: train_bin partitions/$(DATASET)_P$(GPUS).txt
	@mkdir -p $(dir $(CHECKPOINT))
	@echo "==== train start $$(date -Is) ====" | tee -a $(TIMING_LOG)
	./train_bin --data $(DATA) --gpus $(GPUS) --checkpoint $(CHECKPOINT) $(TRAIN_ARGS) 2>&1 | tee -a $(TIMING_LOG)
	@echo "==== train end $$(date -Is) ====" | tee -a $(TIMING_LOG)

speedup: train_bin partitions/$(DATASET)_P$(GPUS).txt
	@echo "==== speedup start $$(date -Is) ====" | tee -a $(TIMING_LOG)
	./train_bin --data $(DATA) --gpus 1 --epochs $(SPEEDUP_EPOCHS) --checkpoint /tmp/mobiuse_dist_1.bin $(TRAIN_ARGS) 2>&1 | tee -a $(TIMING_LOG)
	./train_bin --data $(DATA) --gpus $(GPUS) --epochs $(SPEEDUP_EPOCHS) --checkpoint /tmp/mobiuse_dist_$(GPUS).bin $(TRAIN_ARGS) 2>&1 | tee -a $(TIMING_LOG)
	@echo "==== speedup end $$(date -Is) ====" | tee -a $(TIMING_LOG)

eval:
	$(MAKE) -C ../mobiuse-kernel eval_bin
	@echo "==== eval start $$(date -Is) ====" | tee -a $(TIMING_LOG)
	../mobiuse-kernel/eval_bin --data $(DATA) --checkpoint $(CHECKPOINT) $(EVAL_ARGS) 2>&1 | tee -a $(TIMING_LOG)
	@echo "==== eval end $$(date -Is) ====" | tee -a $(TIMING_LOG)

test-noresidual: $(NORESIDUAL_DIR)/test_noresidual_bin
	CUDA_VISIBLE_DEVICES=$(A04_GPU) ./$(NORESIDUAL_DIR)/test_noresidual_bin

# Implementation-verification entry. Formal 3-seed A04 waits until the main recipe is frozen.
# Serial: do not launch residual-on and residual-off trains together.
ablation-residual: $(NORESIDUAL_DIR)/train_bin_noresidual test-noresidual partitions/FB15k_P1.txt
	@test -d "$(A04_DATA)" || { echo "A04 data directory missing: $(A04_DATA)"; exit 1; }
	@mkdir -p $(A04_LOGDIR) $(dir $(A04_LOGDIR)/model.bin)
	@echo "==== A04 residual-off short train start $$(date -Is) ====" | tee $(A04_LOGDIR)/train.log
	$(A04_RUN) ./$(NORESIDUAL_DIR)/train_bin_noresidual --data $(A04_DATA) --gpus 1 \
		--partition partitions/FB15k_P1.txt --epochs $(A04_EPOCHS) --neg-sample-size 32 \
		--lr-shift 5 --margin 50000 --filter --seed $(A04_SEED) \
		--checkpoint $(A04_LOGDIR)/model.bin 2>&1 | tee -a $(A04_LOGDIR)/train.log
	@echo "==== A04 residual-off short train end $$(date -Is) ====" | tee -a $(A04_LOGDIR)/train.log

test-scalar: $(SCALAR_DIR)/test_scalar_bin
	CUDA_VISIBLE_DEVICES=$(A05_GPU) ./$(SCALAR_DIR)/test_scalar_bin

# Implementation-verification entry. Only the scalar binary trains here.
# Packed control stays on production train_bin; Packed/Scalar identity is checked after both logs exist.
# Formal timing is deferred until the main recipe is frozen.
ablation-scalar: $(SCALAR_DIR)/train_bin_scalar test-scalar partitions/FB15k_P1.txt
	@test -d "$(A05_DATA)" || { echo "A05 data directory missing: $(A05_DATA)"; exit 1; }
	@mkdir -p $(A05_LOGDIR)/scalar_shared $(A05_LOGDIR)/scalar_hard
	@echo "==== A05 scalar shared short train start $$(date -Is) ====" | tee $(A05_LOGDIR)/scalar_shared/train.log
	$(A05_RUN) ./$(SCALAR_DIR)/train_bin_scalar --data $(A05_DATA) --gpus 1 --partition partitions/FB15k_P1.txt \
		--epochs $(A05_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A05_SEED) --checkpoint $(A05_LOGDIR)/scalar_shared/model.bin \
		2>&1 | tee -a $(A05_LOGDIR)/scalar_shared/train.log
	@echo "==== A05 scalar hard short train start $$(date -Is) ====" | tee $(A05_LOGDIR)/scalar_hard/train.log
	$(A05_RUN) ./$(SCALAR_DIR)/train_bin_scalar --data $(A05_DATA) --gpus 1 --partition partitions/FB15k_P1.txt \
		--epochs $(A05_EPOCHS) --neg-sample-size 32 --hard 8 --deg-neg 0.5 --lr-shift 5 \
		--margin 50000 --filter --seed $(A05_SEED) --checkpoint $(A05_LOGDIR)/scalar_hard/model.bin \
		2>&1 | tee -a $(A05_LOGDIR)/scalar_hard/train.log
	@echo "==== A05 scalar short trains end $$(date -Is) ====" | tee -a $(A05_LOGDIR)/scalar_hard/train.log

test-pairwise-fwd: $(PAIRWISE_FWD_DIR)/test_pairwise_fwd_bin
	CUDA_VISIBLE_DEVICES=$(A06_GPU) ./$(PAIRWISE_FWD_DIR)/test_pairwise_fwd_bin

# Complete arm: production train_bin (Tiled). Ablation arm: isolated pairwise binary.
# Formal timing is deferred until the main recipe is frozen.
ablation-pairwise-fwd: $(PAIRWISE_FWD_DIR)/train_bin_pairwise_fwd test-pairwise-fwd partitions/FB15k_P1.txt
	@test -d "$(A06_DATA)" || { echo "A06 data directory missing: $(A06_DATA)"; exit 1; }
	@mkdir -p $(A06_LOGDIR)/pairwise_shared $(A06_LOGDIR)/pairwise_hard
	@echo "==== A06 pairwise shared short train start $$(date -Is) ====" | tee $(A06_LOGDIR)/pairwise_shared/train.log
	$(A06_RUN) ./$(PAIRWISE_FWD_DIR)/train_bin_pairwise_fwd --data $(A06_DATA) --gpus 1 --partition partitions/FB15k_P1.txt \
		--epochs $(A06_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A06_SEED) --checkpoint $(A06_LOGDIR)/pairwise_shared/model.bin \
		2>&1 | tee -a $(A06_LOGDIR)/pairwise_shared/train.log
	@echo "==== A06 pairwise hard short train start $$(date -Is) ====" | tee $(A06_LOGDIR)/pairwise_hard/train.log
	$(A06_RUN) ./$(PAIRWISE_FWD_DIR)/train_bin_pairwise_fwd --data $(A06_DATA) --gpus 1 --partition partitions/FB15k_P1.txt \
		--epochs $(A06_EPOCHS) --neg-sample-size 32 --hard 8 --deg-neg 0.5 --lr-shift 5 \
		--margin 50000 --filter --seed $(A06_SEED) --checkpoint $(A06_LOGDIR)/pairwise_hard/model.bin \
		2>&1 | tee -a $(A06_LOGDIR)/pairwise_hard/train.log
	@echo "==== A06 pairwise short trains end $$(date -Is) ====" | tee -a $(A06_LOGDIR)/pairwise_hard/train.log

test-pairwise: $(PAIRWISE_DIR)/test_pairwise_bin
	CUDA_VISIBLE_DEVICES=$(A07_GPU) ./$(PAIRWISE_DIR)/test_pairwise_bin

# Complete arm: production train_bin (Tiled+fused). Ablation arm: isolated pairwise binary.
# Formal timing is deferred until the main recipe is frozen.
ablation-pairwise: $(PAIRWISE_DIR)/train_bin_pairwise test-pairwise partitions/FB15k_P1.txt
	@test -d "$(A07_DATA)" || { echo "A07 data directory missing: $(A07_DATA)"; exit 1; }
	@mkdir -p $(A07_LOGDIR)/pairwise_shared $(A07_LOGDIR)/pairwise_hard
	@echo "==== A07 pairwise shared short train start $$(date -Is) ====" | tee $(A07_LOGDIR)/pairwise_shared/train.log
	$(A07_RUN) ./$(PAIRWISE_DIR)/train_bin_pairwise --data $(A07_DATA) --gpus 1 --partition partitions/FB15k_P1.txt \
		--epochs $(A07_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A07_SEED) --checkpoint $(A07_LOGDIR)/pairwise_shared/model.bin \
		2>&1 | tee -a $(A07_LOGDIR)/pairwise_shared/train.log
	@echo "==== A07 pairwise hard short train start $$(date -Is) ====" | tee $(A07_LOGDIR)/pairwise_hard/train.log
	$(A07_RUN) ./$(PAIRWISE_DIR)/train_bin_pairwise --data $(A07_DATA) --gpus 1 --partition partitions/FB15k_P1.txt \
		--epochs $(A07_EPOCHS) --neg-sample-size 32 --hard 8 --deg-neg 0.5 --lr-shift 5 \
		--margin 50000 --filter --seed $(A07_SEED) --checkpoint $(A07_LOGDIR)/pairwise_hard/model.bin \
		2>&1 | tee -a $(A07_LOGDIR)/pairwise_hard/train.log
	@echo "==== A07 pairwise short trains end $$(date -Is) ====" | tee -a $(A07_LOGDIR)/pairwise_hard/train.log

test-direct: $(DIRECT_DIR)/test_direct_bin
	CUDA_VISIBLE_DEVICES=$(A08_GPU) ./$(DIRECT_DIR)/test_direct_bin

# Complete arm: production train_bin (per-row gather). Ablation arm: Direct atomicAdd binary.
# Formal timing is deferred until the main recipe is frozen. This round is single-GPU.
ablation-direct: $(DIRECT_DIR)/train_bin_direct test-direct partitions/FB15k_P1.txt
	@test -d "$(A08_DATA)" || { echo "A08 data directory missing: $(A08_DATA)"; exit 1; }
	@mkdir -p $(A08_LOGDIR)/direct_shared $(A08_LOGDIR)/direct_hard
	@echo "==== A08 direct shared short train start $$(date -Is) ====" | tee $(A08_LOGDIR)/direct_shared/train.log
	$(A08_RUN) ./$(DIRECT_DIR)/train_bin_direct --data $(A08_DATA) --gpus 1 --partition partitions/FB15k_P1.txt \
		--epochs $(A08_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A08_SEED) --checkpoint $(A08_LOGDIR)/direct_shared/model.bin \
		2>&1 | tee -a $(A08_LOGDIR)/direct_shared/train.log
	@echo "==== A08 direct hard short train start $$(date -Is) ====" | tee $(A08_LOGDIR)/direct_hard/train.log
	$(A08_RUN) ./$(DIRECT_DIR)/train_bin_direct --data $(A08_DATA) --gpus 1 --partition partitions/FB15k_P1.txt \
		--epochs $(A08_EPOCHS) --neg-sample-size 32 --hard 8 --deg-neg 0.5 --lr-shift 5 \
		--margin 50000 --filter --seed $(A08_SEED) --checkpoint $(A08_LOGDIR)/direct_hard/model.bin \
		2>&1 | tee -a $(A08_LOGDIR)/direct_hard/train.log
	@echo "==== A08 direct short trains end $$(date -Is) ====" | tee -a $(A08_LOGDIR)/direct_hard/train.log

test-fulledge: $(ABLATE_DIR)/test_fulledge_bin
	./$(ABLATE_DIR)/test_fulledge_bin

# Complete arm: production train_bin (Half-edge). Ablation: train_bin_ablate --edge full.
# Formal timing is deferred. First-round correctness: FB15k / P=4 / Shared.
ablation-fulledge: $(ABLATE_DIR)/train_bin_ablate train_bin test-fulledge partitions/FB15k_P4.txt
	@test -d "$(A09_DATA)" || { echo "A09 data directory missing: $(A09_DATA)"; exit 1; }
	@mkdir -p $(A09_LOGDIR)/half_shared $(A09_LOGDIR)/full_shared
	@echo "==== A09 half (production) shared short train start $$(date -Is) ====" | tee $(A09_LOGDIR)/half_shared/train.log
	$(A09_RUN) ./train_bin --data $(A09_DATA) --gpus $(A09_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A09_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A09_SEED) --checkpoint $(A09_LOGDIR)/half_shared/model.bin \
		2>&1 | tee -a $(A09_LOGDIR)/half_shared/train.log
	@echo "==== A09 full-edge shared short train start $$(date -Is) ====" | tee $(A09_LOGDIR)/full_shared/train.log
	$(A09_RUN) ./$(ABLATE_DIR)/train_bin_ablate --data $(A09_DATA) --gpus $(A09_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A09_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A09_SEED) --edge full --checkpoint $(A09_LOGDIR)/full_shared/model.bin \
		2>&1 | tee -a $(A09_LOGDIR)/full_shared/train.log
	@echo "==== A09 fulledge short trains end $$(date -Is) ====" | tee -a $(A09_LOGDIR)/full_shared/train.log

# One METIS run (--no-refine) then --start refine. Formal partitions/FB15k_P4.txt is never overwritten.
partitions-a10:
	@test -d "$(A10_DATA)" || { echo "A10 data directory missing: $(A10_DATA)"; exit 1; }
	@mkdir -p $(A10_PARTDIR)
	$(PYTHON) partition.py --data $(A10_DATA) --parts $(A10_GPUS) --seed $(A10_PART_SEED) \
		--no-refine --out $(A10_OFF)
	$(PYTHON) partition.py --data $(A10_DATA) --parts $(A10_GPUS) --seed $(A10_PART_SEED) \
		--start $(A10_OFF) --out $(A10_ON)
	@echo "A10 partitions: Off=$(A10_OFF) On=$(A10_ON) (formal partitions/FB15k_P4.txt untouched)"

# Both arms: production train_bin, same recipe, only --partition differs. Formal s/epoch deferred.
ablation-refine: train_bin partitions-a10
	@test -d "$(A10_DATA)" || { echo "A10 data directory missing: $(A10_DATA)"; exit 1; }
	@mkdir -p $(A10_LOGDIR)/off_shared $(A10_LOGDIR)/on_shared
	@echo "==== A10 Off (METIS, no refine) short train start $$(date -Is) ====" | tee $(A10_LOGDIR)/off_shared/train.log
	$(A10_RUN) ./train_bin --data $(A10_DATA) --gpus $(A10_GPUS) --partition $(A10_OFF) \
		--epochs $(A10_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A10_SEED) --checkpoint $(A10_LOGDIR)/off_shared/model.bin \
		2>&1 | tee -a $(A10_LOGDIR)/off_shared/train.log
	@echo "==== A10 On (refined) short train start $$(date -Is) ====" | tee $(A10_LOGDIR)/on_shared/train.log
	$(A10_RUN) ./train_bin --data $(A10_DATA) --gpus $(A10_GPUS) --partition $(A10_ON) \
		--epochs $(A10_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A10_SEED) --checkpoint $(A10_LOGDIR)/on_shared/model.bin \
		2>&1 | tee -a $(A10_LOGDIR)/on_shared/train.log
	@echo "==== A10 refine short trains end $$(date -Is) ====" | tee -a $(A10_LOGDIR)/on_shared/train.log
	$(PYTHON) report_a10.py $(A10_LOGDIR)/off_shared/train.log $(A10_LOGDIR)/on_shared/train.log \
		| tee $(A10_LOGDIR)/report.txt

# Both arms: same train_bin_ablate binary. Complete keeps cpu_overlap; Off waits on fwd_bwd_done.
# Formal timing deferred. First-round: FB15k / P=4 / Shared equivalence.
ablation-cpu-overlap: $(ABLATE_DIR)/train_bin_ablate partitions/FB15k_P4.txt
	@test -d "$(A11_DATA)" || { echo "A11 data directory missing: $(A11_DATA)"; exit 1; }
	@mkdir -p $(A11_LOGDIR)/on_shared $(A11_LOGDIR)/off_shared
	@echo "==== A11 Complete (cpu_overlap on) short train start $$(date -Is) ====" | tee $(A11_LOGDIR)/on_shared/train.log
	$(A11_RUN) ./$(ABLATE_DIR)/train_bin_ablate --data $(A11_DATA) --gpus $(A11_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A11_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A11_SEED) --checkpoint $(A11_LOGDIR)/on_shared/model.bin \
		2>&1 | tee -a $(A11_LOGDIR)/on_shared/train.log
	@echo "==== A11 Off (--no-cpu-overlap) short train start $$(date -Is) ====" | tee $(A11_LOGDIR)/off_shared/train.log
	$(A11_RUN) ./$(ABLATE_DIR)/train_bin_ablate --data $(A11_DATA) --gpus $(A11_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A11_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A11_SEED) --no-cpu-overlap --checkpoint $(A11_LOGDIR)/off_shared/model.bin \
		2>&1 | tee -a $(A11_LOGDIR)/off_shared/train.log
	@echo "==== A11 cpu-overlap short trains end $$(date -Is) ====" | tee -a $(A11_LOGDIR)/off_shared/train.log
	$(PYTHON) report_a11.py $(A11_LOGDIR)/on_shared/train.log $(A11_LOGDIR)/off_shared/train.log \
		$(A11_LOGDIR)/on_shared/model.bin $(A11_LOGDIR)/off_shared/model.bin \
		| tee $(A11_LOGDIR)/report.txt

# Both arms: same train_bin_ablate. Complete keeps comm_overlap; Off serializes the two GPU overlaps.
# Do not combine with --no-cpu-overlap. Formal timing deferred. First-round: FB15k / P=4 / Shared.
ablation-comm-overlap: $(ABLATE_DIR)/train_bin_ablate partitions/FB15k_P4.txt
	@test -d "$(A12_DATA)" || { echo "A12 data directory missing: $(A12_DATA)"; exit 1; }
	@mkdir -p $(A12_LOGDIR)/on_shared $(A12_LOGDIR)/off_shared
	@echo "==== A12 Complete (comm_overlap on) short train start $$(date -Is) ====" | tee $(A12_LOGDIR)/on_shared/train.log
	$(A12_RUN) ./$(ABLATE_DIR)/train_bin_ablate --data $(A12_DATA) --gpus $(A12_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A12_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A12_SEED) --checkpoint $(A12_LOGDIR)/on_shared/model.bin \
		2>&1 | tee -a $(A12_LOGDIR)/on_shared/train.log
	@echo "==== A12 Off (--no-comm-overlap) short train start $$(date -Is) ====" | tee $(A12_LOGDIR)/off_shared/train.log
	$(A12_RUN) ./$(ABLATE_DIR)/train_bin_ablate --data $(A12_DATA) --gpus $(A12_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A12_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A12_SEED) --no-comm-overlap --checkpoint $(A12_LOGDIR)/off_shared/model.bin \
		2>&1 | tee -a $(A12_LOGDIR)/off_shared/train.log
	@echo "==== A12 comm-overlap short trains end $$(date -Is) ====" | tee -a $(A12_LOGDIR)/off_shared/train.log
	$(PYTHON) report_a12.py $(A12_LOGDIR)/on_shared/train.log $(A12_LOGDIR)/off_shared/train.log \
		$(A12_LOGDIR)/on_shared/model.bin $(A12_LOGDIR)/off_shared/model.bin \
		| tee $(A12_LOGDIR)/report.txt

# Both arms: same train_bin_ablate. Complete=ondemand; full arm reuses prebuilt owner→replica lists.
# Overlap switches stay default. Formal timing / Freebase scale deferred. First-round: FB15k / P=4.
ablation-replica-push: $(ABLATE_DIR)/train_bin_ablate partitions/FB15k_P4.txt
	@test -d "$(A13_DATA)" || { echo "A13 data directory missing: $(A13_DATA)"; exit 1; }
	@mkdir -p $(A13_LOGDIR)/ondemand_shared $(A13_LOGDIR)/full_shared
	@echo "==== A13 Complete (ondemand) short train start $$(date -Is) ====" | tee $(A13_LOGDIR)/ondemand_shared/train.log
	$(A13_RUN) ./$(ABLATE_DIR)/train_bin_ablate --data $(A13_DATA) --gpus $(A13_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A13_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A13_SEED) --checkpoint $(A13_LOGDIR)/ondemand_shared/model.bin \
		2>&1 | tee -a $(A13_LOGDIR)/ondemand_shared/train.log
	@echo "==== A13 full (--replica-push full) short train start $$(date -Is) ====" | tee $(A13_LOGDIR)/full_shared/train.log
	$(A13_RUN) ./$(ABLATE_DIR)/train_bin_ablate --data $(A13_DATA) --gpus $(A13_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A13_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A13_SEED) --replica-push full --checkpoint $(A13_LOGDIR)/full_shared/model.bin \
		2>&1 | tee -a $(A13_LOGDIR)/full_shared/train.log
	@echo "==== A13 replica-push short trains end $$(date -Is) ====" | tee -a $(A13_LOGDIR)/full_shared/train.log
	$(PYTHON) report_a13.py $(A13_LOGDIR)/ondemand_shared/train.log $(A13_LOGDIR)/full_shared/train.log \
		$(A13_LOGDIR)/ondemand_shared/model.bin $(A13_LOGDIR)/full_shared/model.bin \
		| tee $(A13_LOGDIR)/report.txt

# Both arms: production train_bin. Complete=default reduce-scatter; gather uses --rel-gather.
# --profile-rel on both for the same timing boundary. Formal Freebase timing deferred.
ablation-rel-sync: train_bin partitions/FB15k_P4.txt
	@test -d "$(A14_DATA)" || { echo "A14 data directory missing: $(A14_DATA)"; exit 1; }
	@mkdir -p $(A14_LOGDIR)/reduce_shared $(A14_LOGDIR)/gather_shared
	@echo "==== A14 Complete (reduce-scatter) short train start $$(date -Is) ====" | tee $(A14_LOGDIR)/reduce_shared/train.log
	$(A14_RUN) ./train_bin --data $(A14_DATA) --gpus $(A14_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A14_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A14_SEED) --profile-rel --checkpoint $(A14_LOGDIR)/reduce_shared/model.bin \
		2>&1 | tee -a $(A14_LOGDIR)/reduce_shared/train.log
	@echo "==== A14 gather (--rel-gather) short train start $$(date -Is) ====" | tee $(A14_LOGDIR)/gather_shared/train.log
	$(A14_RUN) ./train_bin --data $(A14_DATA) --gpus $(A14_GPUS) --partition partitions/FB15k_P4.txt \
		--epochs $(A14_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 50000 --filter \
		--seed $(A14_SEED) --rel-gather --profile-rel --checkpoint $(A14_LOGDIR)/gather_shared/model.bin \
		2>&1 | tee -a $(A14_LOGDIR)/gather_shared/train.log
	@echo "==== A14 rel-sync short trains end $$(date -Is) ====" | tee -a $(A14_LOGDIR)/gather_shared/train.log
	$(PYTHON) report_a14.py $(A14_LOGDIR)/reduce_shared/train.log $(A14_LOGDIR)/gather_shared/train.log \
		$(A14_LOGDIR)/reduce_shared/model.bin $(A14_LOGDIR)/gather_shared/model.bin \
		| tee $(A14_LOGDIR)/report.txt

# F01: METIS init+refine and Random equal-ID init+refine. Formal Wikidata5M_P4.txt untouched.
partitions-f01:
	@test -d "$(F01_DATA)" || { echo "F01 data directory missing: $(F01_DATA)"; exit 1; }
	@mkdir -p $(F01_PARTDIR)
	@echo "==== F01 METIS init start $$(date -Is) ====" | tee $(F01_PARTDIR)/partition.log
	$(PYTHON) partition.py --data $(F01_DATA) --parts $(F01_GPUS) --seed $(F01_PART_SEED) \
		--method metis --no-refine --out $(F01_METIS_INIT) 2>&1 | tee -a $(F01_PARTDIR)/partition.log
	@echo "==== F01 METIS refine (--start) start $$(date -Is) ====" | tee -a $(F01_PARTDIR)/partition.log
	$(PYTHON) partition.py --data $(F01_DATA) --parts $(F01_GPUS) --seed $(F01_PART_SEED) \
		--start $(F01_METIS_INIT) --out $(F01_METIS) 2>&1 | tee -a $(F01_PARTDIR)/partition.log
	@echo "==== F01 Random init start $$(date -Is) ====" | tee -a $(F01_PARTDIR)/partition.log
	$(PYTHON) partition.py --data $(F01_DATA) --parts $(F01_GPUS) --seed $(F01_PART_SEED) \
		--method random --no-refine --out $(F01_RANDOM_INIT) 2>&1 | tee -a $(F01_PARTDIR)/partition.log
	@echo "==== F01 Random refine (--start) start $$(date -Is) ====" | tee -a $(F01_PARTDIR)/partition.log
	$(PYTHON) partition.py --data $(F01_DATA) --parts $(F01_GPUS) --seed $(F01_PART_SEED) \
		--start $(F01_RANDOM_INIT) --out $(F01_RANDOM) 2>&1 | tee -a $(F01_PARTDIR)/partition.log
	@echo "F01 partitions: METIS=$(F01_METIS) Random=$(F01_RANDOM) (formal partitions/Wikidata5M_P4.txt untouched)" \
		| tee -a $(F01_PARTDIR)/partition.log

# Both arms: production train_bin, same recipe, only --partition differs. Formal Test deferred.
# Short train verifies mismatch=0; checkpoint/loss need not match across arms.
# Rebuild partitions only if refined files are missing (avoids re-METIS on every short train).
ablation-partition: train_bin
	@test -d "$(F01_DATA)" || { echo "F01 data directory missing: $(F01_DATA)"; exit 1; }
	@test -f "$(F01_METIS)" && test -f "$(F01_RANDOM)" || $(MAKE) partitions-f01
	@mkdir -p $(F01_LOGDIR)/metis_shared $(F01_LOGDIR)/random_shared
	@echo "==== F01 METIS short train start $$(date -Is) ====" | tee $(F01_LOGDIR)/metis_shared/train.log
	# No --filter: W5M local rows (esp. Random) exceed the 2^21 GPU filter-table limit.
	$(F01_RUN) ./train_bin --data $(F01_DATA) --gpus $(F01_GPUS) --partition $(F01_METIS) \
		--epochs $(F01_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 10000 \
		--num-rings 128 --batch-size 8192 --max-step 8 --init-spread 32 \
		--seed $(F01_TRAIN_SEED) --checkpoint $(F01_LOGDIR)/metis_shared/model.bin \
		2>&1 | tee -a $(F01_LOGDIR)/metis_shared/train.log
	@echo "==== F01 Random short train start $$(date -Is) ====" | tee $(F01_LOGDIR)/random_shared/train.log
	$(F01_RUN) ./train_bin --data $(F01_DATA) --gpus $(F01_GPUS) --partition $(F01_RANDOM) \
		--epochs $(F01_EPOCHS) --neg-sample-size 32 --lr-shift 5 --margin 10000 \
		--num-rings 128 --batch-size 8192 --max-step 8 --init-spread 32 \
		--seed $(F01_TRAIN_SEED) --checkpoint $(F01_LOGDIR)/random_shared/model.bin \
		2>&1 | tee -a $(F01_LOGDIR)/random_shared/train.log
	@echo "==== F01 partition short trains end $$(date -Is) ====" | tee -a $(F01_LOGDIR)/random_shared/train.log
	$(PYTHON) report_f01.py $(F01_LOGDIR)/metis_shared/train.log $(F01_LOGDIR)/random_shared/train.log \
		| tee $(F01_LOGDIR)/report.txt

# ---- Frozen paper recipes (Task-DistributedMobiusE.md §冻结配方与 verify 入口) ----
# WN18 / FB15k / Wikidata5M train with train_bin; Freebase with build/fb/train_bin_fb (bit-identical,
# host-side speedups only). Freebase threads are pinned per GPU socket (sxma topology).
# EVAL_BIN is defined above (near `all`) and built via $(MAKE) -C $(KERNEL_DIR) eval_bin.
Q_DIR ?= results/quality
RETRAIN ?= 0
Q_GPU1 ?= 0
Q_GPUS4 ?= 0,1,2,3
Q_RUN = PATH=/usr/local/cuda/bin:$$PATH LD_LIBRARY_PATH=$(NCCL_LIBDIR):$(LD_LIBRARY_PATH)
# Formal Freebase host pinning (sxma topology). Shipped under config/ (not sweeps_fb/).
FB_PLACES ?= config/omp_places_fb.txt
FB_OMP = OMP_PROC_BIND=close OMP_PLACES="$$(cat $(FB_PLACES))"

Q_FB15K_BASE := --num-rings 5120 --neg-mode shared --neg-sample-size 32 --batch-size 1024 \
	--margin 60000 --lr-shift 5 --max-step 0 --filter --deg-neg 0.5 --hard 16
Q_FB15K_ARGS := --epochs 60 $(Q_FB15K_BASE) --seed 1 --save-every 10
Q_FB_COMMON := --batch-size 16384 --neg-sample-size 128 --lr-shift 5 --max-step 8 \
	--init-spread 32 --deg-neg 1.0 --seed 1
Q_FB_ARGS := --epochs 40 $(Q_FB_COMMON)
Q_W5M_BASE := --epochs 20 --neg-mode independent --num-rings 512 --neg-sample-size 64 --batch-size 8192 \
	--margin 10000 --lr-shift 5 --rel-lr-shift 7 --max-step 8 --init-spread 64 --deg-neg 0 --seed 11 \
	--save-every 5 --adv-cand 64 --adv-uniform 0 --adv-temp 3200 --adv-with-replace --adv-head-rel 32
# Wikidata5M 4 GPU (L35): shared top-5000-degree hubs + summed relation/hub grads.
# Quality: batch/gpu 2048 (merged 8192, same steps/epoch as 1 GPU). Speedup: batch/gpu 8192.
Q_W5M_HUBS := --rel-sumgrad --shared-hubs 5000
Q_W5M_P4_ARGS := $(subst --batch-size 8192,--batch-size 2048,$(Q_W5M_BASE)) $(Q_W5M_HUBS)
Q_W5M_P4_B8192_ARGS := $(Q_W5M_BASE) $(Q_W5M_HUBS)
Q_FB_D80 := --num-rings 40 --margin 1250
Q_FB_D256 := --num-rings 128 --margin 4000

Q_fb15k_p1_CKPT := checkpoints/fb_w_k32_h16_s5_p1_e60.bin
Q_fb15k_p1_EVALCKPT := $(Q_fb15k_p1_CKPT)
# Ablation --ref-log + report_quality fallback: local verify quality log (not author sweeps).
Q_fb15k_p1_LOG := $(Q_DIR)/fb15k_p1/train.log
Q_fb15k_p1_TRAINLOG_FALLBACK := sweeps/T38_fb15k_p1.train.log
Q_fb15k_p1_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/FB15k_weighted \
	--gpus 1 $(Q_FB15K_ARGS) --checkpoint $(Q_fb15k_p1_CKPT)
Q_fb15k_p1_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPU1) $(EVAL_BIN) --data $(DATA_ROOT)/FB15k \
	--checkpoint $(Q_fb15k_p1_EVALCKPT) --split test

Q_fb15k_p4_CKPT := checkpoints/fb_w_k32_h16_s5_d05_p4_e60.bin
Q_fb15k_p4_EVALCKPT := $(Q_fb15k_p4_CKPT)
Q_fb15k_p4_LOG := $(Q_DIR)/fb15k_p4/train.log
Q_fb15k_p4_TRAINLOG_FALLBACK := sweeps/T38_fb15k_p4.train.log
Q_fb15k_p4_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./train_bin --data $(DATA_ROOT)/FB15k_weighted \
	--gpus 4 --partition partitions/FB15k_P4.txt $(Q_FB15K_ARGS) --checkpoint $(Q_fb15k_p4_CKPT)
Q_fb15k_p4_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPU1) $(EVAL_BIN) --data $(DATA_ROOT)/FB15k \
	--checkpoint $(Q_fb15k_p4_EVALCKPT) --split test

Q_wn18_p1_CKPT := checkpoints/wn_w06_s3_m200000_e200_seed7.bin
Q_wn18_p1_EVALCKPT := $(Q_wn18_p1_CKPT)
Q_wn18_p1_LOG := $(Q_DIR)/wn18_p1/train.log
Q_wn18_p1_TRAINLOG_FALLBACK := sweeps/wn_w06_seed7.train.log
Q_wn18_p1_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/WN18 --gpus 1 \
	--epochs 200 --seed 7 --num-rings 5120 --neg-mode independent --neg-sample-size 2 \
	--batch-size 1536 --lr-shift 3 --max-step 8 --margin 200000 --filter --checkpoint $(Q_wn18_p1_CKPT)
Q_wn18_p1_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPU1) $(EVAL_BIN) --data $(DATA_ROOT)/WN18 \
	--checkpoint $(Q_wn18_p1_EVALCKPT) --split test

Q_wn18_p1_seed1_CKPT := checkpoints/wn_w06_s3_m200000_e200.bin
Q_wn18_p1_seed1_EVALCKPT := $(Q_wn18_p1_seed1_CKPT)
Q_wn18_p1_seed1_LOG := $(Q_DIR)/wn18_p1_seed1/train.log
Q_wn18_p1_seed1_TRAINLOG_FALLBACK := sweeps/T38_wn18_p1.train.log
Q_wn18_p1_seed1_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/WN18 --gpus 1 \
	--epochs 200 --save-every 100 --seed 1 --num-rings 5120 --neg-mode independent --neg-sample-size 2 \
	--batch-size 1536 --lr-shift 3 --max-step 8 --margin 200000 --filter --checkpoint $(Q_wn18_p1_seed1_CKPT)
Q_wn18_p1_seed1_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPU1) $(EVAL_BIN) --data $(DATA_ROOT)/WN18 \
	--checkpoint $(Q_wn18_p1_seed1_EVALCKPT) --split test

Q_wn18_p4_CKPT := checkpoints/wn_bernoulli_k16_s5.bin
Q_wn18_p4_EVALCKPT := $(Q_wn18_p4_CKPT).e350
Q_wn18_p4_LOG := $(Q_DIR)/wn18_p4/train.log
Q_wn18_p4_TRAINLOG_FALLBACK := sweeps/T38_wn18_p4_bern_e350.train.log
Q_wn18_p4_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./train_bin --data $(DATA_ROOT)/WN18 --gpus 4 \
	--partition partitions/WN18_P4.txt --neg-mode bernoulli --neg-sample-size 16 --batch-size 4096 \
	--lr-shift 5 --margin 150000 --max-step 8 --epochs 500 --filter --save-every 50 --seed 1 \
	--checkpoint $(Q_wn18_p4_CKPT)
Q_wn18_p4_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPU1) $(EVAL_BIN) --data $(DATA_ROOT)/WN18 \
	--checkpoint $(Q_wn18_p4_EVALCKPT) --split test

Q_w5m_p1_CKPT := checkpoints/L29_v2_adv_head_rel32_e20.bin
Q_w5m_p1_EVALCKPT := $(Q_w5m_p1_CKPT)
Q_w5m_p1_LOG := $(Q_DIR)/w5m_p1/train.log
Q_w5m_p1_TRAINLOG_FALLBACK := sweeps/L36_p1_e20.train.log
Q_w5m_p1_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 1 \
	--partition partitions/Wikidata5M_P1.txt $(Q_W5M_BASE) --checkpoint $(Q_w5m_p1_CKPT)
Q_w5m_p1_EVAL = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./eval_full_filtered_diag --data $(DATA_ROOT)/Wikidata5M \
	--checkpoint $(Q_w5m_p1_EVALCKPT) --split test --gpus 1 --query-batch 32 --train-entities

Q_w5m_p4_CKPT := checkpoints/L35_p4_b2048_hubs5000_e20.bin
Q_w5m_p4_EVALCKPT := $(Q_w5m_p4_CKPT)
Q_w5m_p4_LOG := $(Q_DIR)/w5m_p4/train.log
Q_w5m_p4_TRAINLOG_FALLBACK := sweeps/L35_p4_b2048_hubs5000_e20.train.log
Q_w5m_p4_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 4 \
	--partition partitions/Wikidata5M_P4.txt $(Q_W5M_P4_ARGS) --checkpoint $(Q_w5m_p4_CKPT)
Q_w5m_p4_EVAL = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_full_filtered_diag --data $(DATA_ROOT)/Wikidata5M \
	--checkpoint $(Q_w5m_p4_EVALCKPT) --split test --gpus 4 --query-batch 32 --train-entities

Q_w5m_p4_b8192_CKPT := checkpoints/L35_p4_b8192_hubs5000_e20.bin
Q_w5m_p4_b8192_EVALCKPT := $(Q_w5m_p4_b8192_CKPT)
Q_w5m_p4_b8192_LOG := $(Q_DIR)/w5m_p4_b8192/train.log
Q_w5m_p4_b8192_TRAINLOG_FALLBACK := sweeps/L35_p4_b8192_hubs5000_e20.train.log
Q_w5m_p4_b8192_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 4 \
	--partition partitions/Wikidata5M_P4.txt $(Q_W5M_P4_B8192_ARGS) --checkpoint $(Q_w5m_p4_b8192_CKPT)
Q_w5m_p4_b8192_EVAL = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_full_filtered_diag --data $(DATA_ROOT)/Wikidata5M \
	--checkpoint $(Q_w5m_p4_b8192_EVALCKPT) --split test --gpus 4 --query-batch 32 --train-entities

Q_freebase_p4_d256_CKPT := sweeps_fb/fb_p4_d256_e40_host.bin
Q_freebase_p4_d256_EVALCKPT := $(Q_freebase_p4_d256_CKPT)
Q_freebase_p4_d256_LOG := $(Q_DIR)/freebase_p4_d256/train.log
Q_freebase_p4_d256_TRAINLOG_FALLBACK := sweeps/T38_freebase_p4_d256.train.log
Q_freebase_p4_d256_TRAIN = $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./$(FB_DIR)/train_bin_fb \
	--data $(DATA_ROOT)/Freebase --gpus 4 --partition partitions/Freebase_P4.txt $(Q_FB_D256) $(Q_FB_ARGS) \
	--checkpoint $(Q_freebase_p4_d256_CKPT)
Q_freebase_p4_d256_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_fb_bin --data $(DATA_ROOT)/Freebase \
	--checkpoint $(Q_freebase_p4_d256_EVALCKPT) --split test --max-triples 0 \
	--sample-plan eval_plans/fb_eval_seed1_g4.bin

# e68: same Freebase d=256 recipe, 68 epochs, late lr decay from epoch 57.
Q_freebase_p4_d256_e68_CKPT := sweeps_fb/fb_p4_d256_e68_host.bin
Q_freebase_p4_d256_e68_EVALCKPT := $(Q_freebase_p4_d256_e68_CKPT)
Q_freebase_p4_d256_e68_LOG := $(Q_DIR)/freebase_p4_d256_e68/train.log
Q_freebase_p4_d256_e68_TRAIN = $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./$(FB_DIR)/train_bin_fb \
	--data $(DATA_ROOT)/Freebase --gpus 4 --partition partitions/Freebase_P4.txt $(Q_FB_D256) $(Q_FB_COMMON) \
	--epochs 68 --lr-decay-epoch 57 --lr-shift-after 6 --rel-lr-shift-after 6 \
	--checkpoint $(Q_freebase_p4_d256_e68_CKPT)
Q_freebase_p4_d256_e68_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_fb_bin --data $(DATA_ROOT)/Freebase \
	--checkpoint $(Q_freebase_p4_d256_e68_EVALCKPT) --split test --max-triples 0 \
	--sample-plan eval_plans/fb_eval_seed1_g4.bin

# FB15k 1 GPU d=2560 FULL-table arm. Checkpoint: checkpoints/fb_d2560_p1_e60.bin
Q_fb15k_p1_d2560_CKPT := checkpoints/fb_d2560_p1_e60.bin
Q_fb15k_p1_d2560_EVALCKPT := $(Q_fb15k_p1_d2560_CKPT)
Q_fb15k_p1_d2560_LOG := $(Q_DIR)/fb15k_p1_d2560/train.log
Q_fb15k_p1_d2560_TRAIN = $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/FB15k_weighted \
	--gpus 1 --num-rings 1280 --neg-mode shared --neg-sample-size 32 --batch-size 1024 --margin 15000 \
	--lr-shift 5 --max-step 0 --filter --deg-neg 0.5 --hard 16 --epochs 60 --seed 1 \
	--checkpoint $(Q_fb15k_p1_d2560_CKPT)
Q_fb15k_p1_d2560_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPU1) $(EVAL_BIN) --data $(DATA_ROOT)/FB15k \
	--checkpoint $(Q_fb15k_p1_d2560_EVALCKPT) --split test

# B3 time-to-quality curve arm (additive). Same hyperparams as freebase_p4_d256 + --save-every 5.
# Not in Q_ITEMS / verify-quality. Snapshots: <ckpt>.e5 … .e35; final = <ckpt>. ~8×21 GiB disk.
Q_freebase_p4_d256_curve_CKPT := sweeps_fb/fb_p4_d256_e40_curve.bin
Q_freebase_p4_d256_curve_EVALCKPT := $(Q_freebase_p4_d256_curve_CKPT)
Q_freebase_p4_d256_curve_LOG := $(Q_DIR)/freebase_p4_d256_curve/train.log
Q_freebase_p4_d256_curve_TRAIN = $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./$(FB_DIR)/train_bin_fb \
	--data $(DATA_ROOT)/Freebase --gpus 4 --partition partitions/Freebase_P4.txt $(Q_FB_D256) $(Q_FB_ARGS) \
	--save-every 5 --checkpoint $(Q_freebase_p4_d256_curve_CKPT)
Q_freebase_p4_d256_curve_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_fb_bin --data $(DATA_ROOT)/Freebase \
	--checkpoint $(Q_freebase_p4_d256_curve_EVALCKPT) --split test --max-triples 0 \
	--sample-plan eval_plans/fb_eval_seed1_g4.bin

Q_freebase_p1_d80_CKPT := sweeps_fb/fb_d80_g1_m1250_e40_fast.bin
Q_freebase_p1_d80_EVALCKPT := $(Q_freebase_p1_d80_CKPT)
Q_freebase_p1_d80_LOG := $(Q_DIR)/freebase_p1_d80/train.log
Q_freebase_p1_d80_TRAINLOG_FALLBACK := sweeps_fb/fb_d80_g1_m1250_e40_host.train.log
Q_freebase_p1_d80_TRAIN = $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./$(FB_DIR)/train_bin_fb \
	--data $(DATA_ROOT)/Freebase --gpus 1 $(Q_FB_D80) $(Q_FB_ARGS) --checkpoint $(Q_freebase_p1_d80_CKPT)
Q_freebase_p1_d80_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_fb_bin --data $(DATA_ROOT)/Freebase \
	--checkpoint $(Q_freebase_p1_d80_EVALCKPT) --split test --max-triples 0 \
	--sample-plan eval_plans/fb_eval_seed1_g4.bin

Q_freebase_p4_d80_CKPT := sweeps_fb/fb_d80_g4_b16384_m1250_e40_fast.bin
Q_freebase_p4_d80_EVALCKPT := $(Q_freebase_p4_d80_CKPT)
Q_freebase_p4_d80_LOG := $(Q_DIR)/freebase_p4_d80/train.log
Q_freebase_p4_d80_TRAINLOG_FALLBACK := sweeps_fb/fb_d80_g4_b16384_m1250_e40_host.train.log
Q_freebase_p4_d80_TRAIN = $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./$(FB_DIR)/train_bin_fb \
	--data $(DATA_ROOT)/Freebase --gpus 4 --partition partitions/Freebase_P4.txt $(Q_FB_D80) $(Q_FB_ARGS) \
	--checkpoint $(Q_freebase_p4_d80_CKPT)
Q_freebase_p4_d80_EVAL = CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_fb_bin --data $(DATA_ROOT)/Freebase \
	--checkpoint $(Q_freebase_p4_d80_EVALCKPT) --split test --max-triples 0 \
	--sample-plan eval_plans/fb_eval_seed1_g4.bin

Q_ITEMS ?= fb15k_p1 fb15k_p4 wn18_p1 wn18_p4 w5m_p1 w5m_p4 w5m_p4_b8192 freebase_p4_d256 freebase_p1_d80 freebase_p4_d80 freebase_p4_d256_e68 fb15k_p1_d2560
Q_BINS := train_bin $(FB_DIR)/train_bin_fb eval_fb_bin eval_full_filtered_diag

smoke verify-quality quality-% b3-ours-curve b3-ours-curve-eval: SHELL := /bin/bash

# One recipe at a time: GPU runs must never overlap, even under make -j.
verify-quality: $(Q_BINS) $(EVAL_BIN)
	$(MAKE) -j1 $(addprefix quality-,$(Q_ITEMS))
	$(PYTHON) report_quality.py --dir $(Q_DIR) $(foreach q,$(Q_ITEMS),--item $(q) $(Q_$(q)_LOG)) \
		| tee $(Q_DIR)/quality.md

# B3 ours: train curve arm (RETRAIN=1), then eval every snapshot. Not part of verify-quality.
b3-ours-curve: $(Q_BINS)
	$(MAKE) quality-freebase_p4_d256_curve RETRAIN=1
	$(MAKE) b3-ours-curve-eval

b3-ours-curve-eval: eval_fb_bin
	./b3_eval_ours_curve.sh

# Evaluate the frozen checkpoint; train it first if missing (RETRAIN=1 retrains and overwrites it).
# Train goes through run_arm (nvidia-smi peaks → $(Q_DIR)/$*/train.log). Eval path unchanged.
# ABL_RERUN=1 whenever this recipe decides to train (quality resume is ckpt existence, not .done_train).
# Keep quality checkpoints (do not set ABL_KEEP_CKPT=0).
quality-%:
	@test -n '$(Q_$*_EVALCKPT)' || { echo "unknown recipe: $*"; exit 1; }
	@mkdir -p $(Q_DIR)
	@set -o pipefail; if [ "$(RETRAIN)" = 1 ] || [ ! -f "$(Q_$*_EVALCKPT)" ]; then \
		echo "==== $* train via run_arm → $(Q_DIR)/$*/train.log ===="; \
		ABL_RERUN=1 ./run_arm.sh $(Q_DIR)/$* $(Q_$*_CKPT) -- env $(Q_$*_TRAIN); \
	else \
		echo "==== $* eval only: $(Q_$*_EVALCKPT) exists (RETRAIN=1 to retrain) ===="; \
		if [ ! -s "$(Q_DIR)/$*/train.log" ] && [ -n "$(Q_$*_TRAINLOG_FALLBACK)" ] && [ -f "$(Q_$*_TRAINLOG_FALLBACK)" ]; then \
			mkdir -p $(Q_DIR)/$*; \
			ln -sfn "$(abspath $(Q_$*_TRAINLOG_FALLBACK))" $(Q_DIR)/$*/train.log; \
			echo "==== $* train.log -> $(Q_$*_TRAINLOG_FALLBACK) ===="; \
		fi; \
	fi
	@set -o pipefail; echo "==== $* eval start $$(date -Is) ====" | tee $(Q_DIR)/$*.test.log; \
		echo '$(Q_$*_EVAL)' | tee -a $(Q_DIR)/$*.test.log; \
		$(Q_$*_EVAL) 2>&1 | tee -a $(Q_DIR)/$*.test.log

# Build, unit test, data/partition presence, short multi-GPU train with replica/relation consistency.
# No timing, no paper numbers.
SMOKE_DIR ?= results/smoke
smoke: test_bin $(Q_BINS) $(EVAL_BIN)
	@for f in FB15k/train.txt FB15k_weighted/train.txt WN18/train.txt Wikidata5M/train.bin Freebase/train.bin; do \
		test -s $(DATA_ROOT)/$$f || { echo "missing $(DATA_ROOT)/$$f"; exit 1; }; done
	@for f in FB15k_P4 WN18_P4 Wikidata5M_P1 Freebase_P4; do \
		test -s partitions/$$f.txt || { echo "missing partitions/$$f.txt"; exit 1; }; done
	@test -s $(FB_PLACES) || { echo "missing $(FB_PLACES)"; exit 1; }
	@test -s eval_plans/fb_eval_seed1_g4.bin || { echo "missing eval_plans/fb_eval_seed1_g4.bin"; exit 1; }
	./test_bin
	@mkdir -p $(SMOKE_DIR)
	set -o pipefail; $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./train_bin --data $(DATA_ROOT)/FB15k_weighted --gpus 4 \
		--partition partitions/FB15k_P4.txt --epochs 2 --num-rings 5120 --neg-mode shared --neg-sample-size 32 \
		--batch-size 1024 --margin 60000 --lr-shift 5 --max-step 0 --filter --deg-neg 0.5 --hard 16 --seed 1 \
		--checkpoint $(SMOKE_DIR)/fb15k_p4.bin 2>&1 | tee $(SMOKE_DIR)/fb15k_p4.train.log
	set -o pipefail; $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/WN18 --gpus 1 \
		--epochs 2 --num-rings 5120 --neg-mode independent --neg-sample-size 2 --batch-size 1536 --lr-shift 3 \
		--max-step 8 --margin 200000 --filter --seed 1 --checkpoint $(SMOKE_DIR)/wn18_p1.bin \
		2>&1 | tee $(SMOKE_DIR)/wn18_p1.train.log
	set -o pipefail; $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./$(FB_DIR)/train_bin_fb \
		--data $(DATA_ROOT)/Freebase --gpus 4 --partition partitions/Freebase_P4.txt $(Q_FB_D256) \
		--batch-size 16384 --neg-sample-size 128 --lr-shift 5 --max-step 8 --init-spread 32 --deg-neg 1.0 \
		--seed 1 --epochs 2 --checkpoint $(SMOKE_DIR)/freebase_p4_d256.bin \
		2>&1 | tee $(SMOKE_DIR)/freebase_p4_d256.train.log
	set -o pipefail; $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 1 \
		--partition partitions/Wikidata5M_P1.txt --epochs 1 --neg-mode independent --num-rings 512 \
		--neg-sample-size 64 --batch-size 8192 --margin 10000 --lr-shift 5 --rel-lr-shift 7 --max-step 8 \
		--init-spread 64 --deg-neg 0 --seed 11 --adv-cand 64 --adv-uniform 0 --adv-temp 3200 \
		--adv-with-replace --adv-head-rel 32 --checkpoint $(SMOKE_DIR)/w5m_p1.bin \
		2>&1 | tee $(SMOKE_DIR)/w5m_p1.train.log
	@grep -q '^consistency replica_mismatch=0 relation_mismatch=0' $(SMOKE_DIR)/fb15k_p4.train.log \
		|| { echo "smoke FAIL: FB15k multi-GPU replicas/relations diverged"; exit 1; }
	@grep -q '^consistency replica_mismatch=0 relation_mismatch=0' $(SMOKE_DIR)/freebase_p4_d256.train.log \
		|| { echo "smoke FAIL: Freebase multi-GPU replicas/relations diverged"; exit 1; }
	@rm -f $(SMOKE_DIR)/*.bin
	@echo "smoke OK"

# ---- verify-ablation: formal ablation runs on the frozen recipes (Task §消融实验) ----
# The ablation-* entries above are dev short trains (FB15k, 3 epochs, seed 11) and stay as they are.
# Every arm goes through run_arm.sh: resumable (<arm>/.done_train, ABL_RERUN=1 reruns), peak GPU
# memory, checkpoint sha256. Arms run strictly one after another.
#   A04      FB15k 1 GPU frozen recipe (e60), residual on/off x A04_SEEDS, Valid + Test
#   A05–A08  FB15k 1 GPU frozen recipe, ABL_KERNEL_EPOCHS, kernel variant vs production train_bin
#   A09/A11–A13  Freebase 4 GPU dim256 frozen recipe, ABL_FB_EPOCHS, train_bin_fb_ablate default vs switch
#   A14      Freebase 4 GPU dim256, production train_bin_fb, reduce vs --rel-gather (plain + --profile-rel)
#   A10      FB15k 4 GPU frozen recipe (e60), METIS-only vs refined partition, Test
#   F01      Wikidata5M 4 GPU quality recipe (w5m_p4, e20), METIS vs Random partition, Test
#   E01      engine-ref formal 76-epoch three-arm table (short align is a local gate, not shipped)
ABL_DIR ?= ablation/formal
A04_SEEDS ?= 1 2 3
ABL_KERNEL_EPOCHS ?= 10
ABL_FB_EPOCHS ?= 10
ABL_FB_KEEP_CKPT ?= 0
ABL_ITEMS ?= a04 a05 a06 a07 a08 a10 a14 a09 a11 a12 a13 f01 e01 resample-p1 resample-p4 hubs-0 hubs-1000 hubs-5000 halfedge-fb15k halfedge-freebase
ARM := ./run_arm.sh
ABL_BINS := train_bin $(FB_DIR)/train_bin_fb $(FB_ABLATE) $(NORESIDUAL_DIR)/train_bin_noresidual \
	$(SCALAR_DIR)/train_bin_scalar $(PAIRWISE_FWD_DIR)/train_bin_pairwise_fwd $(PAIRWISE_DIR)/train_bin_pairwise \
	$(DIRECT_DIR)/train_bin_direct eval_full_filtered_diag

ABL_ENV1 = env $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1)
ABL_ENV4 = env $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS4)
ABL_FB_ENV = env $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPUS4)
ABL_FB15K1 = --data $(DATA_ROOT)/FB15k_weighted --gpus 1 --epochs $(ABL_KERNEL_EPOCHS) $(Q_FB15K_BASE) --seed 1
ABL_FB4 = --data $(DATA_ROOT)/Freebase --gpus 4 --partition partitions/Freebase_P4.txt $(Q_FB_D256) \
	--epochs $(ABL_FB_EPOCHS) $(Q_FB_COMMON)
ABL_EVAL_FB15K = env CUDA_VISIBLE_DEVICES=$(Q_GPU1) $(EVAL_BIN) --data $(DATA_ROOT)/FB15k

verify-ablation abl-%: SHELL := /bin/bash

verify-ablation: $(ABL_BINS) $(EVAL_BIN)
	$(MAKE) -j1 -k $(addprefix abl-,$(ABL_ITEMS)); rc=$$?; mkdir -p $(ABL_DIR); \
	cat $(foreach i,$(ABL_ITEMS),$(if $(filter hubs-%,$(i)),$(ABL_DIR)/abl-$(i)/report.md,$(ABL_DIR)/$(i)/report.md)) > $(ABL_DIR)/summary.md 2>/dev/null; \
	echo "summary: $(ABL_DIR)/summary.md"; exit $$rc

# $(1)=id $(2)=arm $(3)=binary [$(4)=extra flags]: FB15k 1-GPU timing arm vs the shared production arm.
define abl_kernel
	$(ARM) $(ABL_DIR)/kernel/complete $(ABL_DIR)/kernel/complete/model.bin -- \
		$(ABL_ENV1) ./train_bin $(ABL_FB15K1) --checkpoint $(ABL_DIR)/kernel/complete/model.bin
	$(ARM) $(ABL_DIR)/$(1)/$(2) $(ABL_DIR)/$(1)/$(2)/model.bin -- \
		$(ABL_ENV1) ./$(3) $(ABL_FB15K1) $(4) --checkpoint $(ABL_DIR)/$(1)/$(2)/model.bin
	set -o pipefail; $(PYTHON) report_ablation.py --title "$(1) $(2) vs production (FB15k 1 GPU, $(ABL_KERNEL_EPOCHS) epochs)" \
		--check equiv --ref-log $(Q_fb15k_p1_LOG) complete=$(ABL_DIR)/kernel/complete $(2)=$(ABL_DIR)/$(1)/$(2) \
		| tee $(ABL_DIR)/$(1)/report.md
endef

# $(1)=id $(2)=arm $(3)=switch: Freebase 4-GPU timing arm vs the shared train_bin_fb_ablate default arm.
define abl_fb_sched
	ABL_KEEP_CKPT=$(ABL_FB_KEEP_CKPT) $(ARM) $(ABL_DIR)/fb_sched/complete $(ABL_DIR)/fb_sched/complete/model.bin -- \
		$(ABL_FB_ENV) ./$(FB_ABLATE) $(ABL_FB4) --checkpoint $(ABL_DIR)/fb_sched/complete/model.bin
	ABL_KEEP_CKPT=$(ABL_FB_KEEP_CKPT) $(ARM) $(ABL_DIR)/$(1)/$(2) $(ABL_DIR)/$(1)/$(2)/model.bin -- \
		$(ABL_FB_ENV) ./$(FB_ABLATE) $(ABL_FB4) $(3) --checkpoint $(ABL_DIR)/$(1)/$(2)/model.bin
	set -o pipefail; $(PYTHON) report_ablation.py --title "$(1) $(2) vs Complete (Freebase 4 GPU dim256, $(ABL_FB_EPOCHS) epochs)" \
		--check equiv --ref-log $(Q_freebase_p4_d256_LOG) complete=$(ABL_DIR)/fb_sched/complete \
		$(2)=$(ABL_DIR)/$(1)/$(2) | tee $(ABL_DIR)/$(1)/report.md
endef

# Residual is a quality ablation: no equivalence, mean ± std over seeds.
abl-a04: train_bin $(NORESIDUAL_DIR)/train_bin_noresidual test-noresidual
	@test -x $(EVAL_BIN) || { echo "$(EVAL_BIN) missing"; exit 1; }
	for s in $(A04_SEEDS); do for arm in on off; do \
		bin=./train_bin; [ $$arm = off ] && bin=./$(NORESIDUAL_DIR)/train_bin_noresidual; \
		d=$(ABL_DIR)/a04/$${arm}_s$$s; \
		$(ARM) $$d $$d/model.bin -- $(ABL_ENV1) $$bin --data $(DATA_ROOT)/FB15k_weighted --gpus 1 \
			--epochs 60 $(Q_FB15K_BASE) --seed $$s --checkpoint $$d/model.bin || exit 1; \
		for split in valid test; do \
			$(ARM) --log $$split $$d - -- $(ABL_EVAL_FB15K) --checkpoint $$d/model.bin --split $$split || exit 1; \
		done; done; done
	set -o pipefail; $(PYTHON) report_ablation.py --title "A04 residual on/off (FB15k 1 GPU, e60, seeds $(A04_SEEDS))" \
		--check quality $(foreach s,$(A04_SEEDS),on_s$(s)=$(ABL_DIR)/a04/on_s$(s) off_s$(s)=$(ABL_DIR)/a04/off_s$(s)) \
		| tee $(ABL_DIR)/a04/report.md

abl-a05: train_bin $(SCALAR_DIR)/train_bin_scalar test-scalar
	$(call abl_kernel,a05,scalar,$(SCALAR_DIR)/train_bin_scalar)

abl-a06: train_bin $(PAIRWISE_FWD_DIR)/train_bin_pairwise_fwd test-pairwise-fwd
	$(call abl_kernel,a06,pairwise_fwd,$(PAIRWISE_FWD_DIR)/train_bin_pairwise_fwd)

abl-a07: train_bin $(PAIRWISE_DIR)/train_bin_pairwise test-pairwise
	$(call abl_kernel,a07,pairwise,$(PAIRWISE_DIR)/train_bin_pairwise)

abl-a08: train_bin $(DIRECT_DIR)/train_bin_direct test-direct
	$(call abl_kernel,a08,direct,$(DIRECT_DIR)/train_bin_direct)

abl-a09: $(FB_ABLATE)
	$(call abl_fb_sched,a09,full_edge,--edge full)

abl-a11: $(FB_ABLATE)
	$(call abl_fb_sched,a11,no_cpu_overlap,--no-cpu-overlap)

abl-a12: $(FB_ABLATE)
	$(call abl_fb_sched,a12,no_comm_overlap,--no-comm-overlap)

abl-a13: $(FB_ABLATE)
	$(call abl_fb_sched,a13,replica_full,--replica-push full)

# Plain arms give s/epoch (profiling disables the fused host launch); --profile-rel arms give the
# relation-sync phase time at the same boundary for both methods.
abl-a14: $(FB_DIR)/train_bin_fb
	for arm in reduce gather reduce_prof gather_prof; do \
		flags=; case $$arm in gather) flags=--rel-gather;; reduce_prof) flags=--profile-rel;; \
			gather_prof) flags="--rel-gather --profile-rel";; esac; \
		d=$(ABL_DIR)/a14/$$arm; \
		ABL_KEEP_CKPT=$(ABL_FB_KEEP_CKPT) $(ARM) $$d $$d/model.bin -- $(ABL_FB_ENV) ./$(FB_DIR)/train_bin_fb \
			$(ABL_FB4) $$flags --checkpoint $$d/model.bin || exit 1; \
	done
	set -o pipefail; $(PYTHON) report_ablation.py --title "A14 relation sync reduce vs gather (Freebase 4 GPU dim256, $(ABL_FB_EPOCHS) epochs)" \
		--check equiv --ref-log $(Q_freebase_p4_d256_LOG) \
		$(foreach a,reduce gather reduce_prof gather_prof,$(a)=$(ABL_DIR)/a14/$(a)) | tee $(ABL_DIR)/a14/report.md

# Prefer shipped frozen partitions under partitions/ablation/a10/; regenerate only if missing.
abl-a10: train_bin
	@test -s $(A10_OFF) && test -s $(A10_ON) || { echo "A10 partitions missing; stop (do not regenerate)"; exit 1; }
	@test -x $(EVAL_BIN) || { echo "$(EVAL_BIN) missing"; exit 1; }
	for arm in off on; do \
		part=$(A10_OFF); [ $$arm = on ] && part=$(A10_ON); d=$(ABL_DIR)/a10/$$arm; \
		$(ARM) $$d $$d/model.bin -- $(ABL_ENV4) ./train_bin --data $(DATA_ROOT)/FB15k_weighted --gpus 4 \
			--partition $$part --epochs 60 $(Q_FB15K_BASE) --seed 1 --checkpoint $$d/model.bin || exit 1; \
		$(ARM) --log test $$d - -- $(ABL_EVAL_FB15K) --checkpoint $$d/model.bin --split test || exit 1; \
	done
	set -o pipefail; { $(PYTHON) report_ablation.py --title "A10 partition refine off/on (FB15k 4 GPU, e60)" \
		off=$(ABL_DIR)/a10/off on=$(ABL_DIR)/a10/on; echo; echo '```'; \
		$(PYTHON) report_a10.py $(ABL_DIR)/a10/off/train.log $(ABL_DIR)/a10/on/train.log; echo '```'; } \
		| tee $(ABL_DIR)/a10/report.md

abl-f01: train_bin eval_full_filtered_diag
	@test -s $(F01_METIS) && test -s $(F01_RANDOM) || { echo "F01 partitions missing; stop (do not regenerate)"; exit 1; }
	for arm in metis random; do \
		part=$(F01_METIS); [ $$arm = random ] && part=$(F01_RANDOM); d=$(ABL_DIR)/f01/$$arm; \
		$(ARM) $$d $$d/model.bin -- $(ABL_ENV4) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 4 \
			--partition $$part $(Q_W5M_P4_ARGS) --checkpoint $$d/model.bin || exit 1; \
		$(ARM) --log test $$d - -- $(ABL_ENV1) ./eval_full_filtered_diag --data $(DATA_ROOT)/Wikidata5M \
			--checkpoint $$d/model.bin --split test --gpus 1 --query-batch 32 --train-entities || exit 1; \
	done
	set -o pipefail; { $(PYTHON) report_ablation.py --title "F01 METIS vs Random (Wikidata5M 4 GPU, w5m_p4 e20)" \
		metis=$(ABL_DIR)/f01/metis random=$(ABL_DIR)/f01/random; echo; echo '```'; \
		$(PYTHON) report_f01.py $(ABL_DIR)/f01/metis/train.log $(ABL_DIR)/f01/random/train.log; echo '```'; } \
		| tee $(ABL_DIR)/f01/report.md

# E01 formal e76 under the ablation key. Short align is only a local gate (not a shipped artifact).
abl-e01:
	@mkdir -p $(ABL_DIR)/e01
	@if [ -f ../engine-ref/results/e76/SUMMARY.txt ] && [ "$(ABL_RERUN)" != 1 ]; then \
		echo "==== skip abl-e01 (../engine-ref/results/e76/SUMMARY.txt exists; ABL_RERUN=1 to rerun) ===="; \
	else \
		$(MAKE) -C ../engine-ref verify-engine E01_GPU=$(or $(E01_GPU),0); \
		$(MAKE) -C ../engine-ref e01 E01_GPU=$(or $(E01_GPU),0); \
	fi
	@set -o pipefail; { echo "# E01 formal e76 (engine-ref; not merged into train_bin)"; echo; echo '```'; \
		cat ../engine-ref/results/e76/SUMMARY.txt; echo '```'; } | tee $(ABL_DIR)/e01/report.md

# Optional short align only. Formal E01 table: make abl-e01 (also in verify-ablation).
verify-engine:
	$(MAKE) -C ../engine-ref verify-engine E01_GPU=$(or $(E01_GPU),0)

# Unweighted FB15k resampling table. Same recipe as quality, data = FB15k.
abl-resample-p1: train_bin $(EVAL_BIN)
	@mkdir -p $(ABL_DIR)/resample-p1
	@if [ "$(ABL_RERUN)" = 1 ] || [ ! -f checkpoints/fb_unweighted_p1_e60.bin ]; then \
		$(ARM) $(ABL_DIR)/resample-p1 checkpoints/fb_unweighted_p1_e60.bin -- \
			$(ABL_ENV1) ./train_bin --data $(DATA_ROOT)/FB15k --gpus 1 --epochs 60 $(Q_FB15K_BASE) --seed 1 \
			--checkpoint checkpoints/fb_unweighted_p1_e60.bin; \
	fi
	$(ARM) --log test $(ABL_DIR)/resample-p1 - -- $(ABL_EVAL_FB15K) \
		--checkpoint checkpoints/fb_unweighted_p1_e60.bin --split test
	@echo "# resample-p1 unweighted FB15k 1 GPU e60" | tee $(ABL_DIR)/resample-p1/report.md
	@grep test_pessimistic $(ABL_DIR)/resample-p1/test.log | tee -a $(ABL_DIR)/resample-p1/report.md

abl-resample-p4: train_bin $(EVAL_BIN)
	@mkdir -p $(ABL_DIR)/resample-p4
	@if [ "$(ABL_RERUN)" = 1 ] || [ ! -f checkpoints/fb_unweighted_p4_e60.bin ]; then \
		$(ARM) $(ABL_DIR)/resample-p4 checkpoints/fb_unweighted_p4_e60.bin -- \
			$(ABL_ENV4) ./train_bin --data $(DATA_ROOT)/FB15k --gpus 4 --partition partitions/FB15k_P4.txt \
			--epochs 60 $(Q_FB15K_BASE) --seed 1 --checkpoint checkpoints/fb_unweighted_p4_e60.bin; \
	fi
	$(ARM) --log test $(ABL_DIR)/resample-p4 - -- $(ABL_EVAL_FB15K) \
		--checkpoint checkpoints/fb_unweighted_p4_e60.bin --split test
	@echo "# resample-p4 unweighted FB15k 4 GPU e60" | tee $(ABL_DIR)/resample-p4/report.md
	@grep test_pessimistic $(ABL_DIR)/resample-p4/test.log | tee -a $(ABL_DIR)/resample-p4/report.md

# Wikidata5M hub ablation. Same recipe as w5m_p4, only --shared-hubs changes.
abl-hubs-0 abl-hubs-1000 abl-hubs-5000: train_bin eval_full_filtered_diag
abl-hubs-0: HUBS=0
abl-hubs-0: HUB_CKPT=checkpoints/L35_p4_b2048_hubs0_e20.bin
abl-hubs-1000: HUBS=1000
abl-hubs-1000: HUB_CKPT=checkpoints/L35_p4_b2048_hubs1000_e20.bin
abl-hubs-5000: HUBS=5000
abl-hubs-5000: HUB_CKPT=checkpoints/L35_p4_b2048_hubs5000_e20.bin
abl-hubs-0 abl-hubs-1000 abl-hubs-5000:
	@mkdir -p $(ABL_DIR)/$@
	@if [ "$(ABL_RERUN)" = 1 ] || [ ! -f $(HUB_CKPT) ]; then \
		$(ARM) $(ABL_DIR)/$@ $(HUB_CKPT) -- $(ABL_ENV4) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 4 \
			--partition partitions/Wikidata5M_P4.txt \
			$(subst --shared-hubs 5000,--shared-hubs $(HUBS),$(Q_W5M_P4_ARGS)) \
			--checkpoint $(HUB_CKPT); \
	fi
	$(ARM) --log test $(ABL_DIR)/$@ - -- $(ABL_ENV4) ./eval_full_filtered_diag --data $(DATA_ROOT)/Wikidata5M \
		--checkpoint $(HUB_CKPT) --split test --gpus 4 --query-batch 32 --train-entities
	@echo "# $@ Wikidata5M 4 GPU hubs=$(HUBS)" | tee $(ABL_DIR)/$@/report.md
	@grep 'tie_rule=pessimistic' $(ABL_DIR)/$@/test.log | tee -a $(ABL_DIR)/$@/report.md

abl-halfedge-fb15k: train_bin $(ABLATE_DIR)/train_bin_ablate $(EVAL_BIN)
	@mkdir -p $(ABL_DIR)/halfedge-fb15k
	@if [ "$(ABL_RERUN)" = 1 ] || [ ! -f checkpoints/fb_w_k32_h16_s5_d05_p4_e60_fullgrad.bin ]; then \
		$(ARM) $(ABL_DIR)/halfedge-fb15k/full_grad checkpoints/fb_w_k32_h16_s5_d05_p4_e60_fullgrad.bin -- \
			$(ABL_ENV4) ./$(ABLATE_DIR)/train_bin_ablate --data $(DATA_ROOT)/FB15k_weighted --gpus 4 \
			--partition partitions/FB15k_P4.txt --epochs 60 $(Q_FB15K_BASE) --seed 1 --edge full-grad \
			--checkpoint checkpoints/fb_w_k32_h16_s5_d05_p4_e60_fullgrad.bin; \
	fi
	$(ARM) --log half $(ABL_DIR)/halfedge-fb15k - -- $(ABL_EVAL_FB15K) \
		--checkpoint checkpoints/fb_w_k32_h16_s5_d05_p4_e60.bin --split test
	$(ARM) --log full_grad $(ABL_DIR)/halfedge-fb15k - -- $(ABL_EVAL_FB15K) \
		--checkpoint checkpoints/fb_w_k32_h16_s5_d05_p4_e60_fullgrad.bin --split test
	@echo "# halfedge FB15k 4 GPU e60" | tee $(ABL_DIR)/halfedge-fb15k/report.md
	@echo "half:" | tee -a $(ABL_DIR)/halfedge-fb15k/report.md
	@grep test_pessimistic $(ABL_DIR)/halfedge-fb15k/half.log | tee -a $(ABL_DIR)/halfedge-fb15k/report.md
	@echo "full-grad:" | tee -a $(ABL_DIR)/halfedge-fb15k/report.md
	@grep test_pessimistic $(ABL_DIR)/halfedge-fb15k/full_grad.log | tee -a $(ABL_DIR)/halfedge-fb15k/report.md

abl-halfedge-freebase: $(FB_DIR)/train_bin_fb $(FB_ABLATE) eval_fb_bin
	@mkdir -p $(ABL_DIR)/halfedge-freebase
	@if [ "$(ABL_RERUN)" = 1 ] || [ ! -f sweeps_fb/fb_p4_d256_e40_fullgrad.bin ]; then \
		$(ARM) $(ABL_DIR)/halfedge-freebase/full_grad sweeps_fb/fb_p4_d256_e40_fullgrad.bin -- \
			$(ABL_FB_ENV) ./$(FB_ABLATE) --data $(DATA_ROOT)/Freebase --gpus 4 \
			--partition partitions/Freebase_P4.txt $(Q_FB_D256) $(Q_FB_ARGS) --edge full-grad \
			--checkpoint sweeps_fb/fb_p4_d256_e40_fullgrad.bin; \
	fi
	$(ARM) --log half $(ABL_DIR)/halfedge-freebase - -- env CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_fb_bin \
		--data $(DATA_ROOT)/Freebase --checkpoint sweeps_fb/fb_p4_d256_e40_host.bin --split test --max-triples 0 \
		--sample-plan eval_plans/fb_eval_seed1_g4.bin
	$(ARM) --log full_grad $(ABL_DIR)/halfedge-freebase - -- env CUDA_VISIBLE_DEVICES=$(Q_GPUS4) ./eval_fb_bin \
		--data $(DATA_ROOT)/Freebase --checkpoint sweeps_fb/fb_p4_d256_e40_fullgrad.bin --split test --max-triples 0 \
		--sample-plan eval_plans/fb_eval_seed1_g4.bin
	@echo "# halfedge Freebase 4 GPU e40" | tee $(ABL_DIR)/halfedge-freebase/report.md
	@echo "half:" | tee -a $(ABL_DIR)/halfedge-freebase/report.md
	@grep -E 'uniform_filtered|paper' $(ABL_DIR)/halfedge-freebase/half.log | tee -a $(ABL_DIR)/halfedge-freebase/report.md
	@echo "full-grad:" | tee -a $(ABL_DIR)/halfedge-freebase/report.md
	@grep -E 'uniform_filtered|paper' $(ABL_DIR)/halfedge-freebase/full_grad.log | tee -a $(ABL_DIR)/halfedge-freebase/report.md

# PTQ: read-only UINT8 sources, write quantized copies, eval with paper protocol.
verify-ptq: $(EVAL_BIN) eval_fb_bin eval_full_filtered_diag
	@mkdir -p results/ptq results/uint4_ptq results/uint2_ptq
	./run_uint4_ptq.sh --all --run
	./run_uint2_ptq.sh --all --quantize
	./run_uint2_ptq.sh --all --eval
	@mkdir -p results/ptq
	@{ echo "# PTQ"; echo; echo "## UINT4"; cat results/uint4_ptq/summary.md; echo; echo "## UINT2"; cat results/uint2_ptq/summary.md; } \
		| tee results/ptq/ptq.md

# ---- verify-scalability / memory / sensitivity (Task §传仓库 2026-12-13) ----
Q_GPUS2 ?= 0,1
SCA_DIR ?= results/scalability_p2
SCA_KEEP_CKPT ?= 0
SCA_ITEMS ?= fb15k_p2 wn18_p1 wn18_p2 wn18_p4 freebase_p2_d80 w5m_p2_b8192
SCA_TIMING ?= fb15k_p1 fb15k_p4 w5m_p1 w5m_p4_b8192 freebase_p1_d80 freebase_p4_d80
SCA_ENV2 = env $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPUS2)
SCA_FB_ENV2 = env $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPUS2)
MEM_DIR ?= results/memory
SENS_DIR ?= results/sensitivity
REPORT_DIR ?= results/report

verify-scalability sca-%: SHELL := /bin/bash

# Dual-GPU formal arms (per-GPU batch = single-GPU recipe). Resumable via run_arm .done_train.
# Match formal dual-GPU cmds (no --save-every): same hyperparams as 1-GPU quality / speedup arms.
sca-fb15k_p2: train_bin
	@test -s partitions/FB15k_P2.txt || { echo "missing partitions/FB15k_P2.txt"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/fb15k_p2 $(SCA_DIR)/fb15k_p2/model.bin -- \
		$(SCA_ENV2) ./train_bin --data $(DATA_ROOT)/FB15k_weighted --gpus 2 \
		--partition partitions/FB15k_P2.txt --epochs 60 $(Q_FB15K_BASE) --seed 1 \
		--checkpoint $(SCA_DIR)/fb15k_p2/model.bin

sca-wn18_p1: train_bin
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/wn18_p1 $(SCA_DIR)/wn18_p1/model.bin -- \
		env $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/WN18 --gpus 1 \
		--epochs 200 --seed 1 --num-rings 5120 --neg-mode independent --neg-sample-size 2 \
		--batch-size 1536 --lr-shift 3 --max-step 8 --margin 200000 --filter \
		--checkpoint $(SCA_DIR)/wn18_p1/model.bin

sca-wn18_p2: train_bin
	@test -s partitions/WN18_P2.txt || { echo "missing partitions/WN18_P2.txt"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/wn18_p2 $(SCA_DIR)/wn18_p2/model.bin -- \
		$(SCA_ENV2) ./train_bin --data $(DATA_ROOT)/WN18 --gpus 2 \
		--partition partitions/WN18_P2.txt --epochs 200 --seed 1 \
		--num-rings 5120 --neg-mode independent --neg-sample-size 2 --batch-size 1536 \
		--lr-shift 3 --max-step 8 --margin 200000 --filter \
		--checkpoint $(SCA_DIR)/wn18_p2/model.bin

sca-wn18_p4: train_bin
	@test -s partitions/WN18_P4.txt || { echo "missing partitions/WN18_P4.txt"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/wn18_p4 $(SCA_DIR)/wn18_p4/model.bin -- \
		$(ABL_ENV4) ./train_bin --data $(DATA_ROOT)/WN18 --gpus 4 \
		--partition partitions/WN18_P4.txt --epochs 200 --seed 1 \
		--num-rings 5120 --neg-mode independent --neg-sample-size 2 --batch-size 1536 \
		--lr-shift 3 --max-step 8 --margin 200000 --filter \
		--checkpoint $(SCA_DIR)/wn18_p4/model.bin

sca-fb15k_p1: train_bin
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/fb15k_p1 $(SCA_DIR)/fb15k_p1/model.bin -- \
		env $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/FB15k_weighted \
		--gpus 1 $(Q_FB15K_ARGS) --checkpoint $(SCA_DIR)/fb15k_p1/model.bin

sca-fb15k_p4: train_bin
	@test -s partitions/FB15k_P4.txt || { echo "missing partitions/FB15k_P4.txt"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/fb15k_p4 $(SCA_DIR)/fb15k_p4/model.bin -- \
		$(ABL_ENV4) ./train_bin --data $(DATA_ROOT)/FB15k_weighted --gpus 4 \
		--partition partitions/FB15k_P4.txt $(Q_FB15K_ARGS) --checkpoint $(SCA_DIR)/fb15k_p4/model.bin

sca-w5m_p1: train_bin
	@test -s partitions/Wikidata5M_P1.txt || { echo "missing partitions/Wikidata5M_P1.txt"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/w5m_p1 $(SCA_DIR)/w5m_p1/model.bin -- \
		env $(Q_RUN) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 1 \
		--partition partitions/Wikidata5M_P1.txt $(Q_W5M_BASE) --checkpoint $(SCA_DIR)/w5m_p1/model.bin

sca-w5m_p4_b8192: train_bin
	@test -s partitions/Wikidata5M_P4.txt || { echo "missing partitions/Wikidata5M_P4.txt"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/w5m_p4_b8192 $(SCA_DIR)/w5m_p4_b8192/model.bin -- \
		$(ABL_ENV4) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 4 \
		--partition partitions/Wikidata5M_P4.txt $(Q_W5M_P4_B8192_ARGS) \
		--checkpoint $(SCA_DIR)/w5m_p4_b8192/model.bin

sca-freebase_p1_d80: $(FB_DIR)/train_bin_fb
	@test -s $(FB_PLACES) || { echo "missing $(FB_PLACES)"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/freebase_p1_d80 $(SCA_DIR)/freebase_p1_d80/model.bin -- \
		env $(Q_RUN) $(FB_OMP) CUDA_VISIBLE_DEVICES=$(Q_GPU1) ./$(FB_DIR)/train_bin_fb \
		--data $(DATA_ROOT)/Freebase --gpus 1 $(Q_FB_D80) $(Q_FB_ARGS) \
		--checkpoint $(SCA_DIR)/freebase_p1_d80/model.bin

sca-freebase_p4_d80: $(FB_DIR)/train_bin_fb
	@test -s partitions/Freebase_P4.txt || { echo "missing partitions/Freebase_P4.txt"; exit 1; }
	@test -s $(FB_PLACES) || { echo "missing $(FB_PLACES)"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/freebase_p4_d80 $(SCA_DIR)/freebase_p4_d80/model.bin -- \
		$(ABL_FB_ENV) ./$(FB_DIR)/train_bin_fb --data $(DATA_ROOT)/Freebase --gpus 4 \
		--partition partitions/Freebase_P4.txt $(Q_FB_D80) $(Q_FB_ARGS) \
		--checkpoint $(SCA_DIR)/freebase_p4_d80/model.bin

sca-freebase_p2_d80: $(FB_DIR)/train_bin_fb
	@test -s partitions/Freebase_P2.txt || { echo "missing partitions/Freebase_P2.txt"; exit 1; }
	@test -s $(FB_PLACES) || { echo "missing $(FB_PLACES)"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/freebase_p2_d80 $(SCA_DIR)/freebase_p2_d80/model.bin -- \
		$(SCA_FB_ENV2) ./$(FB_DIR)/train_bin_fb --data $(DATA_ROOT)/Freebase --gpus 2 \
		--partition partitions/Freebase_P2.txt $(Q_FB_D80) $(Q_FB_ARGS) \
		--checkpoint $(SCA_DIR)/freebase_p2_d80/model.bin

sca-w5m_p2_b8192: train_bin
	@test -s partitions/Wikidata5M_P2.txt || { echo "missing partitions/Wikidata5M_P2.txt"; exit 1; }
	ABL_KEEP_CKPT=$(SCA_KEEP_CKPT) $(ARM) $(SCA_DIR)/w5m_p2_b8192 $(SCA_DIR)/w5m_p2_b8192/model.bin -- \
		$(SCA_ENV2) ./train_bin --data $(DATA_ROOT)/Wikidata5M --gpus 2 \
		--partition partitions/Wikidata5M_P2.txt --epochs 20 --neg-mode independent \
		--num-rings 512 --neg-sample-size 64 --batch-size 8192 --margin 10000 \
		--lr-shift 5 --rel-lr-shift 7 --max-step 8 --init-spread 64 --deg-neg 0 --seed 11 \
		--adv-cand 64 --adv-uniform 0 --adv-temp 3200 --adv-with-replace --adv-head-rel 32 \
		$(Q_W5M_HUBS) --checkpoint $(SCA_DIR)/w5m_p2_b8192/model.bin

verify-scalability: train_bin $(FB_DIR)/train_bin_fb
	@echo "==== verify-scalability (dual-GPU via run_arm; per-GPU batch = single-GPU) DATA_ROOT=$(DATA_ROOT) ===="
	$(MAKE) -j1 $(addprefix sca-,$(SCA_ITEMS))
	@for arm in $(SCA_TIMING); do \
		qlog=$(Q_DIR)/$$arm/train.log; slog=$(SCA_DIR)/$$arm/train.log; \
		if grep -q 'train_total_time_sec=' $$qlog 2>/dev/null || grep -q 'train_total_time_sec=' $$slog 2>/dev/null; then \
			echo "==== timing $$arm already logged ===="; \
		else \
			echo "==== timing $$arm missing; run sca-$$arm ===="; \
			$(MAKE) -j1 sca-$$arm; \
		fi; \
	done
	@mkdir -p $(SCA_DIR)
	@$(PYTHON) report_scalability.py --dir $(SCA_DIR) $(abspath .) | tee $(SCA_DIR)/scalability.md

verify-memory-main: train_bin $(FB_DIR)/train_bin_fb
	@echo "==== verify-memory-main (e=3 shorts → results/memory_main) ===="
	DATA_ROOT=$(DATA_ROOT) NCCL_LIBDIR=$(NCCL_LIBDIR) ./mem_main.sh

# Aggregate peaks from formal run_arm logs (scalability_p2 + quality/*). Paper table reads memory_main.
verify-memory:
	@mkdir -p $(MEM_DIR)
	@echo "==== verify-memory (paper table: results/memory_main) ===="
	@$(PYTHON) report_memory.py --sca-dir $(SCA_DIR) --quality-dir $(Q_DIR) \
		--mem-main-dir results/memory_main \
		--e01-peak ../engine-ref/results/e76_mem_short/PEAK_ALL.txt \
		| tee $(MEM_DIR)/memory.md

# G01–G03 formal runs (Task §传仓库). Writes only results/sensitivity/. Serial. G04 skipped.
# Reuse anchor cells by default (SENS_REUSE_ANCHOR=1). Force redo: ABL_RERUN=1.
sens-g01 sens-g02 sens-g03 verify-sensitivity: SHELL := /bin/bash
sens-g01:
	DATA_ROOT=$(DATA_ROOT) NCCL_LIBDIR=$(NCCL_LIBDIR) SENS_DIR=$(SENS_DIR) \
		SENS_GPU=$(or $(SENS_GPU),$(Q_GPU1)) ./sens_run.sh g01
sens-g02:
	DATA_ROOT=$(DATA_ROOT) NCCL_LIBDIR=$(NCCL_LIBDIR) SENS_DIR=$(SENS_DIR) \
		SENS_GPU=$(or $(SENS_GPU),$(Q_GPU1)) ./sens_run.sh g02
sens-g03:
	DATA_ROOT=$(DATA_ROOT) NCCL_LIBDIR=$(NCCL_LIBDIR) SENS_DIR=$(SENS_DIR) \
		SENS_GPU=$(or $(SENS_GPU),$(Q_GPU1)) ./sens_run.sh g03
verify-sensitivity:
	@echo "==== verify-sensitivity G01–G03 (G04 skipped) DATA_ROOT=$(DATA_ROOT) ===="
	DATA_ROOT=$(DATA_ROOT) NCCL_LIBDIR=$(NCCL_LIBDIR) SENS_DIR=$(SENS_DIR) \
		SENS_GPU=$(or $(SENS_GPU),$(Q_GPU1)) ./sens_run.sh all

# F01 lives under verify-ablation; keep this name as a thin forward.
verify-partition:
	@echo "==== verify-partition → abl-f01 (does not overwrite partitions/*.txt) ===="
	$(MAKE) -j1 abl-f01

report:
	@mkdir -p $(REPORT_DIR)
	@echo "==== report → $(REPORT_DIR)/ ===="
	@$(PYTHON) report.py
	@cp -f $(Q_DIR)/quality.md $(REPORT_DIR)/ 2>/dev/null || true
	@cp -f $(SCA_DIR)/scalability.md $(REPORT_DIR)/ 2>/dev/null || true
	@cp -f $(MEM_DIR)/memory.md $(REPORT_DIR)/ 2>/dev/null || true
	@cp -f results/ptq/ptq.md $(REPORT_DIR)/ 2>/dev/null || true
	@cp -f $(ABL_DIR)/summary.md $(REPORT_DIR)/ablation_summary.md 2>/dev/null || true
	@ls -la $(REPORT_DIR)

doctor:
	@DATA_ROOT=$(DATA_ROOT) FB_PLACES=$(FB_PLACES) ./doctor.sh

fetch-data:
	@DATA_ROOT=$(DATA_ROOT) PYTHON=$(PYTHON) ./fetch_data.sh all

setup-repro: SHELL := /bin/bash
setup-repro:
	@$(PYTHON) check_data.py --root $(DATA_ROOT) --dist . --what partitions
	$(MAKE) fetch-data
	$(MAKE)
	$(MAKE) smoke
	python3 -c 'import torch,numpy'

reproduce-quick: SHELL := /bin/bash
reproduce-quick:
	DATA_ROOT=$(DATA_ROOT) RESUME=$(or $(RESUME),0) ./reproduce.sh quick

reproduce-all: SHELL := /bin/bash
reproduce-all:
	DATA_ROOT=$(DATA_ROOT) RESUME=$(or $(RESUME),0) RETRAIN=$(RETRAIN) ./reproduce.sh all

# Ours only. Serial even under make -j (sub-makes use -j1). No ablation / engine.
verify: SHELL := /bin/bash
verify:
	@echo "==== make verify (ours; serial) DATA_ROOT=$(DATA_ROOT) ===="
	$(MAKE) -j1 verify-quality
	$(MAKE) -j1 verify-scalability
	$(MAKE) -j1 verify-memory-main
	$(MAKE) -j1 verify-memory
	@echo "==== make verify done ===="

# Full package: ours → PTQ → ablation. Serial; stop on first failure.
verify-all: SHELL := /bin/bash
verify-all:
	@echo "==== make verify-all (serial) DATA_ROOT=$(DATA_ROOT) ===="
	$(MAKE) -j1 verify
	$(MAKE) -j1 verify-ptq
	$(MAKE) -j1 verify-ablation
	@echo "==== make verify-all done; tables under results/ ===="

clean:
	rm -f test_bin train_bin train_bin_diag eval_fb_bin eval_full_filtered eval_full_filtered_diag kernel.o kernel_diag.o
	rm -rf $(FB_DIR) $(NORESIDUAL_DIR) $(SCALAR_DIR) $(PAIRWISE_FWD_DIR) $(PAIRWISE_DIR) $(DIRECT_DIR) $(ABLATE_DIR) $(NCCL_LINKDIR)
