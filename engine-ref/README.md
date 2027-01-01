# engine-ref（参考引擎）

独立于 `mobiuse-dist` 生产路径的通用张量引擎对照：`--engine fp32` / `--engine uint8`。
用于消融里「参考引擎 vs 生产引擎」长训表（`make abl-e01` / `verify-ablation`）。

流库 `build/librefstream.so` **必须与本机生产 `train_bin` 使用同一 g++**（libstdc++ 分布决定随机序列）。`make ensure-lib` 仅在 `BUILD_INFO` 中的 g++ 与当前 `g++ --version` 一致时复用已有 `.so`，否则本地重编——**不**绑定某一发行版次（如 11.5）。

依赖：Python 包 **`torch`**、**`numpy`**（通常需与本机 CUDA 匹配的 GPU 版 PyTorch）。

## 命令

```bash
cd engine-ref
make build
# 短对齐（默认 2 轮）：初值、loss_sum、UINT8 checkpoint 必须与 train_bin 一致
E01_GPU=0 make align
# 通过对齐后再跑正式三臂 76 轮
E01_GPU=0 make e01
```

或从 `mobiuse-dist`：`make verify-engine`（只跑 build+align，不自动跑 76 轮）。正式长训表走 `make abl-e01`。

数据默认可通过 `E01_DATA` 覆盖；未设置时脚本内有本地默认路径。
