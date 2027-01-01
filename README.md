# TMobiusE (distributed UINT8)

Public reproduction entry for the production trainer (`mobiuse-dist` + `mobiuse-kernel`), the reference engine (`engine-ref`), and frozen partitions.

Reproduce with **code + in-repo partitions + make recipes**. Author run logs and checkpoints are **not** shipped. Train and evaluate locally. Cross-machine wall times, memory, and metrics are not bit-identical; same recipes and committed partitions reproduce the paper conclusions. **Figure reproduction is out of scope.** Public tables report our own measured results only.

## Environment

Needed to build and run the trainer (`make` / `make smoke` / `make verify`).

| Requirement | Notes |
|---|---|
| OS | Linux x86_64 |
| GPU | NVIDIA GPU, **compute capability ≥ 7.0** (Makefile default `-arch=sm_70`). Formal numbers were taken on **4× Tesla V100-SXM2-16GB**. Full `verify` / `verify-all` expect **4 GPUs**. |
| CUDA toolkit | `nvcc` + CUDA runtime. Makefile uses **`/usr/local/cuda/bin/nvcc`**. Override with `make NVCC=/path/to/nvcc`. |
| Host compiler | C++17-capable `g++`. The reference-engine extension must use the **same** `g++` as `train_bin`. |
| NCCL | Required for multi-GPU. Auto-detected from system CUDA, distro `libnccl`, or a pip `nvidia-nccl` wheel. Override with `NCCL_HOME` or `NCCL_INCLUDE` + `NCCL_LIBDIR`. |
| Drivers | Working NVIDIA driver (`nvidia-smi`). Memory tables read `nvidia-smi memory.used`. |
| Git + **Git LFS** | Freebase partitions and `mobiuse-dist/eval_plans/fb_eval_seed1_g4.bin` are LFS objects. Install `git-lfs` **before** `git lfs pull`. |
| Python 3 | `python3` on `PATH`. Engine comparison needs **`torch`** and **`numpy`**. Override the interpreter with `E01_PYTHON`. |
| Host | Verified on 2× Intel Xeon E5-2697A v4, 32 cores / 64 threads, about **1007 GB** RAM, 4× Tesla V100-SXM2-16GB. |
| Disk | Clone plus Git LFS objects; a cold full run writes datasets, checkpoints, and logs and needs **tens to hundreds of GB** free. Freebase UINT8 entity tables are about 20.52 GiB each. |

Quick self-check:

```bash
/usr/local/cuda/bin/nvcc --version
nvidia-smi
python3 --version
python3 -c 'import torch,numpy'
git lfs version
g++ --version | head -1
```

## Homepage entries

From `mobiuse-dist/`:

| Command | Role |
|---|---|
| `make doctor` | Environment and resource check |
| `make reproduce-quick` | FB15k-only quick path |
| `make reproduce-all` | Full reproduction of our paper tables |
| `make reproduce-all RESUME=1` | Resume unfinished stages |
| `make report` | Rebuild the report from existing measured results |

Advanced entries: `make verify-quality`, `make verify-ptq`, `make verify-ablation`.

`make verify-all` runs `verify` → `verify-ptq` → `verify-ablation`. `make verify` runs quality → scalability → memory-main → memory.

On the verified 4×V100 host, a cold `reproduce-all` is on the order of **about one day**. Cross-machine times are reported as measured.

## From zero

```bash
git lfs install
git clone https://github.com/chenyao07/TMobiusE.git
cd TMobiusE
git lfs pull
# Freebase partitions must be real files (172108302 bytes each), not LFS pointer text:
ls -l mobiuse-dist/partitions/Freebase_P2.txt mobiuse-dist/partitions/Freebase_P4.txt
ls -l mobiuse-dist/eval_plans/fb_eval_seed1_g4.bin

export DATA_ROOT=/path/to/data
cd mobiuse-dist
make doctor
make reproduce-all
```

If `DATA_ROOT` is unset, make looks for `../../data` then `../data` relative to `mobiuse-dist`.

`make reproduce-all` order: `doctor` → partition / sample-plan hashes → `fetch-data` → compile → `smoke` → `python3 -c 'import torch,numpy'` → `verify-all` → `report`.

Checkpoints are not shipped. If a frozen checkpoint is missing, `verify-quality` trains it. `RETRAIN=1` forces a full retrain.

## Data

`make fetch-data` downloads missing datasets, runs the frozen prep scripts, and checks counts and hashes. Existing complete directories are reused.

- FB15k: `https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/raw/master/data/FB15k/{train,valid,test}.txt`  
  then `python3 prep_train_weighted.py --src $DATA_ROOT/FB15k --out $DATA_ROOT/FB15k_weighted --seed 1`
- WN18: `https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/raw/master/data/wn18/{train,valid,test}.txt`
- Wikidata5M: `https://zenodo.org/records/5546383/files/wikidata5m_transductive.tar.gz?download=1`  
  then `python3 prep_wikidata5m.py --raw $DATA_ROOT/Wikidata5M/raw --out $DATA_ROOT/Wikidata5M`
- Freebase: `https://thunlp.oss-cn-qingdao.aliyuncs.com/openke/Freebase.zip`  
  then `python3 prep_freebase.py --raw $DATA_ROOT/Freebase/raw --out $DATA_ROOT/Freebase --seed 0`

Formal Freebase host pinning uses `OMP_PROC_BIND=close` and `OMP_PLACES` from `mobiuse-dist/config/omp_places_fb.txt`. Override with `FB_PLACES=`. A missing places file fails the Freebase formal train.

## Partitions

Use committed `mobiuse-dist/partitions/*_P{1,2,4}.txt`. Ablation partition compare ships frozen files under `mobiuse-dist/partitions/ablation/a10/` and `.../f01/`. Formal targets do not regenerate `partitions/*_P{1,2,4}.txt`. Freebase evaluation reads `mobiuse-dist/eval_plans/fb_eval_seed1_g4.bin`.

## Result tables

Measured numbers come from this run. Paper values in `reference/` are reference only.

| Group | This-run files |
|---|---|
| Quality | `mobiuse-dist/results/quality/quality.md` |
| Scalability and memory | `mobiuse-dist/results/scalability_p2/scalability.md`, `mobiuse-dist/results/memory/memory.md` |
| PTQ | `mobiuse-dist/results/ptq/ptq.md` |
| Ablation | `mobiuse-dist/ablation/formal/summary.md`, `engine-ref/results/e76/SUMMARY.txt` |
| Our FULL / T / Freebase points | quality rows for `d=2560`, e68, Freebase 40 / 68, and the TMöbiusE T rows |

`make report` writes `mobiuse-dist/results/report/` and `mobiuse-dist/results/repro/report.md`.

## Layout

| Path | Role |
|---|---|
| `mobiuse-dist/` | Multi-GPU trainer and reproduction entries |
| `mobiuse-kernel/` | Shared kernels + `eval_bin` |
| `engine-ref/` | Reference FP32/UINT8 engine |
| `mobiuse-dist/partitions/` | Frozen partitions for paper numbers |
| `mobiuse-dist/eval_plans/fb_eval_seed1_g4.bin` | Frozen Freebase sample plan |
| `mobiuse-dist/config/omp_places_fb.txt` | Freebase host pin places |
| `reference/` | Paper reference values and frozen hashes |

## Advanced entries

```bash
cd mobiuse-dist
make
make smoke
make verify
make verify-ptq
make verify-ablation
make verify-all
```

Quality recipes include e68 (`quality-freebase_p4_d256_e68`) and FB15k `d=2560` (`quality-fb15k_p1_d2560`). Ablation includes unweighted resampling, hub 0/1000/5000, and half-edge / full-grad.

Scalability uses the same per-GPU batch as the single-GPU recipe. WN18 scalability uses seed 1. Wikidata5M multi-GPU uses `--rel-sumgrad --shared-hubs 5000`; the scalability 4-GPU arm uses `--batch-size 8192`.

Formal evaluation is pessimistic. Wikidata5M uses `--train-entities`. Freebase uses the shipped sample plan.
