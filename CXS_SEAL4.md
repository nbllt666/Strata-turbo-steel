# CX-S Seal4（`--kv seal4_lossless` / `--kv seal4_q4`）与本地 fork 说明

本仓库是 [Niko1221/Strata](https://github.com/Niko1221/Strata) 的本地派生分支（`turbo-steel`），在上游 v0.2.27（`f73230dbd`）之上追加了 CX-S 的引擎改动。**一键安装路径未改动**：`START-HERE.bat`、`setup.sh`、`terminal/setup.py`、`docs/SOURCE_INSTALL.md` 与上游一致；seal4 默认关闭（缺省 `--kv` 仍为 `fp32`，不传 `--kv seal4_*` 时行为与上游相同）。

## 1. 本地新增特性（默认关闭 / opt-in）

| 特性 | 入口 | 说明 |
|---|---|---|
| seal4 无损页格式 | `strata-q36 --kv seal4_lossless` | KVSeal 式 16-token 页，BF16 位型重建 bit-exact（引擎侧 fp16→bf16→fp16 舍入不计入无损承诺） |
| seal4 K4V4 有损块 | `strata-q36 --kv seal4_q4` | SealKV 式 sink/window/block 分帧 + CPTC L=10 4-bit Viterbi；`T ≥ P+B+Δ` 后才出现 sealed block |
| seal4 帧参数 | `--seal4-block` / `--seal4-window` / `--seal4-sink` / `--seal4-delta` | 默认 `B=128, W=256, P=16, Δ=192`；仅对 `--kv seal4_q4` 有效 |
| 方向槽位 256 | `--steer-vectors` | 方向表槽位上限 16 → 256（旧 `max_dirs=16` 产物自动回退兼容） |
| 请求级 bind/ack（GBIND） | 编译 `-DSTRATA_GBIND=ON` + 运行期 `--gbind` | `GBIND` / `BIND_OK` 行协议 |
| 确定性专家槽位 | `--fixed-experts` | 固定专家槽位，残差 dump 逐 bit 可复现 |

seal4 仅支持 `strata-q36`（`strata-q4-lite` 对 `--kv seal4_*` 直接退出码 2），v1 限制：单会话（拒绝 `--batch>1`）、无 `--vision`、拒绝 `--mtp>0` 与 `--kv-resident`、`--mtp 0` 时关闭 decode CUDA graph 与 GDN checkpoint resume。完整 fail-fast 清单见 `engine/src/qwen35/q36_engine.cu` 中 seal4 参数校验。

## 2. `seal4_q4` 固定码表（必须随包提供或显式指定）

`seal4_q4` 启动时加载 1024 项 fp32 重建码表（模型无关、固定）：

- 默认路径（相对**启动进程的当前目录**）：`build/seal4/cptc_L10_b4_table.bin`
- 覆盖方式（环境变量）：`STRATA_SEAL4_TABLE=/绝对或相对路径/cptc_L10_b4_table.bin`
- 本仓库随包副本：`data/seal4/cptc_L10_b4_table.bin`（4096 B，sha256 `faba490a3485d35904aa4c4cbe463ccf569a54333f7a7f380ed686d1ad094720`）

### 用法 A：放在默认路径（零环境变量）

```bash
mkdir -p build/seal4
cp data/seal4/cptc_L10_b4_table.bin build/seal4/cptc_L10_b4_table.bin
./build/engine/strata-q36 --kv seal4_q4 --model /path/to/model.gguf --serve --port 18080
```

（`build/` 被 `.gitignore` 忽略，故码表随仓库放在 `data/seal4/`，运行时拷到默认路径或改用用法 B。）

### 用法 B：`STRATA_SEAL4_TABLE` 指向随包副本

```bash
STRATA_SEAL4_TABLE="$PWD/data/seal4/cptc_L10_b4_table.bin" \
  ./build/engine/strata-q36 --kv seal4_q4 --model /path/to/model.gguf --serve --port 18080
```

`seal4_lossless` 不需要外部码表文件。若码表缺失或 sha256 不符，引擎在 READY 之前退出（退出码 2）并提示 `STRATA_SEAL4_TABLE`。

## 3. 构建与一键安装

一键安装与上游相同：Windows 用 `START-HERE.bat`，Linux 用 `./setup.sh`（详见 `docs/SOURCE_INSTALL.md`）。

**关于 `--update`（注意边界）**：`START-HERE.bat --update` / `./setup.sh --update` 会先对当前克隆执行 `git pull --ff-only`（`terminal/setup.py` 的 `update_pull()`）。在本 fork 的克隆上：

- 直接运行 `START-HERE.bat` / `./setup.sh`（不带 `--update`）**不会**执行 `git pull`，不会改动本地代码；
- 带 `--update` 时，`git pull` 拉取的是克隆的 `origin` 与当前分支的上游。请保持 `origin` 指向 `Strata-turbo-steel` 且当前分支跟踪 `origin/turbo-steel`（如 `git clone -b turbo-steel ...` 的默认状态，此时 `--update` 只做 `Already up to date` 的空拉取）；**不要**把 `origin` 指回上游 `Niko1221/Strata` 后再 `--update`，否则 ff-only 拉取会失败或尝试并入上游 main。

源码构建（Linux，需 CUDA toolkit）：

```bash
cmake -S engine -B build/engine/build-q36 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build/engine/build-q36 --target strata-q36 -j
```

## 4. 精度边界与限制（如实声明）

- `seal4_lossless` 的「无损」仅指 codec 对 BF16 位型的重建 bit-exact；引擎 KV 为 FP16，写入前 `fp16→bf16`、读回 `bf16→fp16` 有舍入，真机输出与 `--kv fp16` 不保证逐 token 一致。
- `seal4_q4` 为 4-bit 有损；默认参数下 `T < 336` 全部走 raw（与 fp16 一致）。
- 性能未优化（sm86 上仅为正确性验证版），吞吐数据只作诊断。
