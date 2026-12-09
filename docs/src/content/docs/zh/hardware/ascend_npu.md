---
title: "昇腾 NPU"
description: "使用 NPU 后端在昇腾硬件上运行 xLLM。"
sidebar:
  order: 2
---

本页介绍如何配置 昇腾 NPU 环境、安装 xLLM，并按 [启动 xllm](/zh/getting_started/launch_xllm/) 使用统一的 `xllm serve` 命令启动服务。

## 前置准备

- 在 Linux 宿主机上安装昇腾驱动和 Docker。确认 `npu-smi info` 能识别 NPU，并选择与 A2/A3 硬件、宿主机 CPU 架构匹配的镜像。
- 在 [模型支持列表](/zh/supported_models/) 中确认后端支持目标模型，并将权重放在容器内可访问的目录。
- 下方命令将宿主机主目录挂载到容器内同一路径。若权重存放在其他位置，请增加类似 `-v /path/to/models:/models:ro` 的挂载，并在 `MODEL_PATH` 中使用容器内路径。

## 启动容器

以下命令在宿主机执行。根据硬件选择一个开发镜像：

A2 和 A3 的 ARM64 开发镜像见 [镜像标签列表](https://quay.io/repository/xllm-ai/xllm?tab=tags)。

| 硬件 | 宿主机 CPU | 开发镜像 |
| --- | --- | --- |
| Ascend A2 | x86_64 | `quay.io/jd_xllm/xllm-ai:xllm-dev-a2-x86-cann9-20260911` |
| Ascend A2 | ARM64 | `quay.io/xllm-ai/xllm:latest-a2-arm64` |
| Ascend A3 | ARM64 | `quay.io/xllm-ai/xllm:latest-a3-arm64` |

下方示例选择 A3 ARM64；其他平台请修改 `XLLM_IMAGE`。

```bash
XLLM_IMAGE="quay.io/xllm-ai/xllm:latest-a3-arm64"
docker pull "$XLLM_IMAGE"
```

```bash
docker run -it \
  --name xllm-npu \
  --ipc=host \
  -u 0 \
  --privileged \
  --network=host \
  --device=/dev/davinci0 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/add-ons/:/usr/local/Ascend/add-ons/ \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /usr/local/sbin/:/usr/local/sbin/ \
  -v /var/log/npu/conf/slog/slog.conf:/var/log/npu/conf/slog/slog.conf \
  -v /var/log/npu/slog/:/var/log/npu/slog \
  -v /var/log/npu/profiling/:/var/log/npu/profiling \
  -v /var/log/npu/dump/:/var/log/npu/dump \
  -v "$HOME:$HOME" \
  -w "$HOME" \
  "$XLLM_IMAGE" \
  /bin/bash
```

使用更多设备时，请在创建容器前增加对应的 `--device=/dev/davinciN` 参数。

退出后容器会保留，使用 `docker start -ai xllm-npu` 重新进入已停止的容器；若容器仍在运行，使用 `docker exec -it xllm-npu bash`。

## 安装 xLLM

以下命令在容器内执行。若镜像已安装 xLLM wheel 且支持 `xllm serve`，可跳过源码安装。否则，克隆仓库（或进入已有源码目录）、初始化子模块，并为当前后端构建和安装 wheel：

```bash
git clone https://github.com/xLLM-AI/xllm.git
cd xllm

# 第一次需要进行 pre-commit 安装
pip install pre-commit
pre-commit install

git submodule update --init --recursive
python setup.py install --device npu
```

也可以直接使用 `python setup.py install` 安装；省略 `--device` 时，安装脚本会根据当前 PyTorch 环境自动识别设备后端。

NPU wheel 会携带构建环境中完整的 xllm_ops vendor，包含动态库、算子描述、tiling 库和 kernel。打包时与构建使用相同的选择规则：如果 `${ASCEND_OPP_PATH}/vendors/custom_xllm_math/op_api/include/aclnnop` 目录存在，则选择 `custom_xllm_math`；否则选择旧版 `${ASCEND_OPP_PATH}/vendors/xllm`。两种布局均打包到启动器和原生库使用的固定路径 `xllm/opp/vendors/custom_xllm_math`。打包时要求已安装的算子资源完整，且其版本与 `third_party/xllm_ops` 的 Git 提交一致；资源缺失或版本不匹配会使构建失败。其他 vendor 不会一并打包，模型所需的额外算子包仍需按对应部署说明准备。

已有 wheel 时，可以直接在目标机器安装，无需重新编译。将下方路径替换为实际 wheel 文件：

```bash
python -m pip install /path/to/xllm_npu*.whl
```

目标环境仍需具备与 wheel 兼容的 CANN、驱动、硬件以及 Python/PyTorch 环境，但无需另行安装 wheel 已包含的 `custom_xllm_math`。`xllm` 启动器会自动配置该算子包的动态库和自定义 OPP 搜索路径，保留基础 CANN OPP 配置。

`python setup.py build` 仅构建产物；统一启动命令需要安装 wheel 及其包含的服务二进制。继续前先检查已安装的命令：

```bash
command -v xllm
xllm serve --help
```

## 启动服务

将 `MODEL_PATH` 替换为权重目录后，在容器内执行。下方示例启动一张卡；请结合目标模型部署配方和 [CLI 参数参考](/zh/cli_reference/) 调整。

```bash
#!/bin/bash
set -e

export ASCEND_RT_VISIBLE_DEVICES=0

MODEL_PATH="/path/to/model/Qwen3-8B"
PORT=8010
MASTER_NODE_ADDR="127.0.0.1:9748"
NNODES=1

xllm serve \
  --model="$MODEL_PATH" \
  --model_id=Qwen3-8B \
  --port="$PORT" \
  --nnodes="$NNODES" \
  --master_node_addr="$MASTER_NODE_ADDR" \
  --block_size=128 \
  --communication_backend=hccl \
  --max_memory_utilization=0.86 \
  --enable_prefix_cache=false \
  --enable_chunked_prefill=true \
  --enable_schedule_overlap=true \
  --enable_shm=true \
  --enable_graph=true
```

单机双卡时，将脚本中的设备选择和 `NNODES` 两行替换为：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
NNODES=2
```

只需执行一次 `xllm serve`。启动器自动分配 rank 和各 rank 的端口，将日志写入 `log/node_0.log`、`log/node_1.log` 等文件，并在前台运行。不要传入 `--node_rank` 或再套一层按设备启动的循环。

### Ascend 910C 上的 INT8 KV Cache

对于使用普通因果 GQA 的自回归模型，在上述启动命令中设置以下选项。Python 执行器将 K/V 常驻存为有符号 INT8。分块 prefill 时，每个查询读取已缓存的历史页，并在当前块内按因果顺序读取原始精度的 K/V。

```bash
--model_impl=python --npu_kernel_backend=TORCH --kv_cache_dtype=int8 \
--enable_chunked_prefill=true --enable_prefix_cache=true
```

使用 `--enable_graph=false` 运行 Eager，或使用 `--enable_graph=true --python_graph_backend=aclgraph` 捕获 decode。初次对照可沿用 `--block_size=128`，将 `--kv_cache_dtype` 改成 `auto` 即可测量模型原始精度。K 和 V 分别为每个 token 的每个 KV head 保存一个 FP32 尺度。混合模型的卷积和递归状态沿用配置中的精度，并与 GQA 页共享缓存预算。

前缀命中时，K、V 和两份尺度共用已有页表。GDN 混合模型同时恢复匹配的递归状态检查点。将 `--max_tokens_per_chunk_for_prefill` 设为块大小的整数倍，可以控制检查点间距。

使用 ACL Graph 时，将 `--acl_graph_decode_batch_size_limit` 设到能够覆盖每个 rank 预期的解码并发。例如，使用 `--max_seqs_per_batch=64` 且显存充足时，可以设置 `--acl_graph_decode_batch_size_limit=64`。默认上限为 16。相同缓存预算下，INT8 可以同时容纳更多长请求，超过图上限的批次会回退到 Eager。

同时启用分块 prefill、前缀缓存和 ACL Graph decode 后，收益取决于缓存预算和实际并发。Qwen3.6-35B-A3B 在 TP2、每 rank 3 GiB、48 条并发 GovReport 请求、每条 8192 输入和 512 输出的条件下，两次独立启动的 INT8 吞吐为 485.15、487.61 输出 tok/s，BF16 为 444.89、443.64。并发 8、每条输出 128 token 时，INT8 吞吐低 6.9% 至 9.0%。

Qwen3.5-397B-A17B 在 TP16、每 rank 4 GiB 下，以并发 24 处理 36 条请求，每条 8192 输入和 256 输出，吞吐从 134.86 提升至 160.34 输出 tok/s。P50 TTFT 从 15.93 降至 10.17 秒，P50 TPOT 从 71.85 变为 72.69 毫秒。在相同的服务配置下，使用自然长度的 GovReport 输入、并发 12，吞吐从 35.85 降至 28.07 输出 tok/s。两组对照使用 BF16 权重、相同请求和模型原精度缓存基线。把服务端批次和图上限提高至 48 后，客户端并发 64、72 条同长度请求的实际同时生成峰值为 BF16 17、INT8 34。吞吐从 152.73 提升至 172.65 输出 tok/s，P95 TPOT 从 100.25 增至 180.82 毫秒。

INT8 分块和前缀复用使用 CANN 高性能 IFA 计算已缓存的历史。在 Qwen3.6-35B-A3B 的六组真实 prefill 批次上，历史计算及与当前 chunk 合并的耗时较前一版 INT8 降低 32% 至 38%。两台 910C 服务器以客户端并发 32 重放相同的 192 个多轮请求时，新旧 INT8 的实际同时生成峰值均为 32，新版输出吞吐分别提升 5.9% 和 12.5%。在这两组多轮负载上，新版 INT8 的吞吐仍较原生 BF16 低 12.5% 至 21.1%。

在一个 27B 稠密 Qwen 模型上，每 rank 的缓存预算为 3 GiB，32 篇 GovReport 各输入 8192、输出 128 个 token。客户端并发 4 时，单个 910C die 的 INT8 吞吐提升 12.1%，两个 die 做 TP2 时降低 5.7%；对应的实际解码批峰值分别为 BF16 3、INT8 4，以及两侧均为 4。客户端并发 32 时，单 die 峰值为 3 和 6，双 die 峰值为 6 和 12，吞吐分别提升 48.7% 和 19.4%。

910C 的大块 Prefill 继续使用 CANN DynamicQuant。每步检查一次实际物理行，各层可以按 KV 头连续写页，碎片仍按行写入。Qwen 普通 GQA 的 BF16 Q/K Norm 和 partial mRoPE 在 ACL Graph Decode 时可以直接发布 INT8 K/V 及 FP32 scale。仅有一个向量子核对且 KV 头数大于二时，沿用原先按头并行的写入。连续性检查和生产者融合参考了 DeepInfer 的两个思路，910C 实现复用本地的 Triton 和 TileLang 内核。[Ascend 分页写入源码](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py) · [Ascend 融合变换源码](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py)

以 xLLM 原 INT8 提交 `081b4eeb9` 为基线，Qwen3.6-35B-A3B TP2、每 rank 3 GiB KV，两次同设备配对启动的平均输出吞吐变化为自然长度 GovReport +4.55%、ShareGPT +0.61%。两组各用 24、48 条请求，并发均为 12，固定输出分别为 64、128 个 token。40 条固定 8192 输入、16 输出的 GovReport 请求在客户端并发 16 时吞吐低 0.16%，两次启动对的变化方向不同。独立的四请求 trace 中，rank 0 的 30 次 Prefill scatter 连同准备耗时从 3.547 降至 0.574 ms，Decode 投影与写缓存从 0.218 降至 0.159 ms。

在 910C 上使用 Qwen3.5 系列的 BF16 MoE 权重时，小路由批次可把稀疏专家计数直接交给 CANN GroupedMatmul。Qwen 加载器将对齐的专家矩阵一次性排成 FRACTAL_NZ。相对于 INT8 提交 `c47456917`，Qwen3.6-35B-A3B 在一张物理卡上以 TP2 独立启动四次。ShareGPT 的实际生成峰值为 1、4、16 时，新版输出吞吐分别提高 3.4%、3.6%、2.1%。GovReport 实际峰值为 8 时差异为 0.2%，落在两次启动的波动范围内。

TP4 下固定相同的专家实现和每 rank 3 GiB 的缓存预算。96 篇 GovReport 各输入 8192、输出 256 token，客户端并发 64、服务批量上限 48。默认分配 94 个线性状态槽时，BF16 KV 与 INT8 KV 的实际解码批峰值分别为 19 和 38，吞吐从 350.80 提升到 403.60 输出 tok/s，P50 TPOT 从 37.53 增至 53.79 毫秒。将状态槽调至实际 66 个时，BF16 与 INT8 的吞吐分别为 436.29 和 424.40 输出 tok/s。

Qwen3.5-122B-A10B 在 910C TP8 上使用原始 BF16 权重，每 rank 分配 3 GiB 缓存。56 条 GovReport 请求各输入 8192、输出 128 token，客户端并发 48。原生 BF16 KV、上一版 INT8（`c47456917`）及本版 INT8 的实际解码批峰值分别为 16、32、32，输出吞吐分别为 185.99、203.02、200.15 tok/s。BF16 到本版 INT8 的 P50 TTFT 从 15.85 降至 10.71 秒，P50 TPOT 从 50.60 增至 85.44 毫秒。ShareGPT 实际峰值 1、4、16 时，本版相对上一版 INT8 的吞吐分别提高 4.12%、2.16%、1.35%。这组 TP8 数据每种配置独立启动一次。

同一 122B 服务的质量复测中，三侧在原生客户端与 AIPerf 上都通过了相同的 30/32 道 HumanEval。按原生 BF16、上一版 INT8、本版 INT8 的顺序，GSM8K 严格评分为 28/32、28/32、27/32，16 篇 LongBench GovReport 的 ROUGE-L 为 31.55、31.27、31.15。

单个 64 GiB 的 910C die 上，Qwen3-30B-A3B 三侧使用相同的 BF16 行并行权重加载适配、1 GiB KV 预算和最多 8 个解码序列。48 条 ShareGPT 请求各生成 128 token，实际峰值同为 8。原生 BF16 发生抢占，平均解码批为 6.82，两个 INT8 均为 8。本版 INT8 的输出吞吐为 128.28 tok/s，上一版 INT8 为 126.56，BF16 为 115.27。并发 4 时对应为 71.03、73.48、72.10 tok/s。

### Ascend 910C 上的 DeepSeek V4.1-Flash

文本模型沿用 xLLM 的 CSA2 缓存布局。BF16 shifted mHC 路径把上一子层的混合系数传给 A3 算子，并以 FP32 计算新投影。在 CANN 9.1 上，同一颗 die 交叉采集初版融合算子和 FP32 修订版的设备耗时。1 个 token 从 34.27 降至 30.33 µs，512 个从 192.04 降至 170.09 µs，1,024 个从 337.26 降至 297.92 µs。每个数值汇总两次独立启动，每次对该尺寸采集 12 个算子调用。

使用完整第一层、全部 384 个原始专家和模型原生 Attention，在 1,325 行 Prefill 和 Decode 输入上，最终实现全部保留了原生路径的 top‑6 专家集合。对原始权重的 EP16 单分区，BF16 专家计算复用有效路由索引写入权重并调用 CANN 归并。1,024 个 token 下，与仅优化归并的版本相比，注册 FFN 的图执行耗时从 1,734.49 降至 1,613.46 µs，两版 FFN 输出逐位相同。W4A8 和 W8A8 导出使用各自的量化专家实现。

公开的 V4.1-Flash W4A8 权重在 A3 上使用 CANN ClippedSwiglu，在分发前量化每个 token，路由专家和共享专家复用同一份输入。仅这项输入复用，就使 EP8 单分区的完整 FFN 图耗时在 1,024 个 token 时从 1,408 降至 1,332 µs，单 token 从 343 增至 347 µs。八卡端到端对照中，原生 xLLM 与提交 `bc60eb3cb` 在 16 个 ShareGPT 请求、每请求固定 24 个输出 token 下分别得到 5.517 和 5.867 输出 token/s。两侧实际解码序列数均值均为 7.83，峰值均为 8。TTFT 中位数为 6.48 和 6.81 秒，P95 为 17.14 和 15.60 秒。每侧独立启动一次 eager 服务，使用相同的八颗 die、TP8/EP8、每 rank 4 GiB 缓存以及相同的第 14 层 Engram 表主机放置。

在 A3 上，V4.1 CSA2 保留按得分稳定选列的语义，用向量核排序入选列号，并在模型原有的 E2M1 网格上对大张量索引直接舍入。在同一个 TP8/EP8 的 W4A8 eager 服务交替启用两项改动，与 `bc60eb3cb` 比较，三组各四篇的 4K GovReport 合计吞吐由 0.422 升至 0.537 输出 token/s（+27.3%）。每请求固定输出 8 个 token，实际解码并发始终为 4，中位 TTFT 从 37.26 降至 25.21 秒。在 16 个 ShareGPT 请求、实际峰值并发 8、每请求输出 12 个 token 时，两台 910C 各自的同进程对照测得吞吐提升 33.2% 和 2.9%。两组四请求设备 trace 显示，八个 rank 各自省去了 328 次 AiCPU 列号排序、41 次块掩码展开和 61 次大张量边界搜索。这些算子原先在每个 rank 上独占 3.03–3.05 秒。

在同一份已加载的 V4.1 W4A8 权重上，16 个 ShareGPT 请求各生成 12 个 token。原生 xLLM 与同时启用 mHC、MoE、CSA2 改动的 `2ceb6e1cf` 分别达到 0.608 和 0.865 输出 token/s。两侧实际解码并发峰值均为 8，均值为 7.65。中位 TTFT 从 36.82 降至 19.99 秒，中位 TPOT 从 10.68 降至 8.19 秒。两侧沿用模型原有的 CSA2 缓存布局。

A3 上的 eager 路径在一次前向中复用精确的最大上下文长度。解码层复用同一组稀疏索引时，逐序列的可见性掩码也复用至下一次选列。两组 4K GovReport 各含四篇文档，每请求固定输出八个 token，所有解码步的实际并发均为 4。用另四篇长文预热后，第一组按 `2ceb6e1cf`、仅复用长度、同时复用长度和掩码的顺序测得 2.722、2.934、3.021 输出 token/s。第二组使用四篇新文档，倒序执行，按同一版本顺序分别为 2.723、3.019、3.071 输出 token/s。两组的中位 TPOT 分别从 908 降至 786 ms、从 783 降至 673 ms。第二台 910C 上的八个 rank 均加载了带 A3 平台判断的发布代码。另四篇文档在相同实际并发下由 2.785 提升至 2.934 输出 token/s（+5.3%），中位 TPOT 由 878 降至 806 ms。

相对 `2ceb6e1cf`，6 个串行 ShareGPT 请求的吞吐提高 7.2%。16 个 ShareGPT 请求在实际平均并发 7.65、峰值 8 时提高 14.9%。24 篇 GovReport 在平均并发 11.0、峰值 12 时提高 10.9%。峰值为 8 时，中位 TPOT 从 1,525 降至 1,240 ms，中位 TTFT 从 2.47 升至 2.96 秒。在发布源码的四请求 profiler 对照中，rank 0 的 11 次前向中读取标量导致的流同步从 506 次降至 11 次。八个 rank 上，含压缩列的单行布尔掩码 scatter 均从 780 次降至 180 次。

官方 V4.1-Flash 原始权重仅路由专家按原生 BF16 装载就需要 1,012.5 GiB，16 颗空闲 die 的可用总量实测为 976.29 GiB。原始权重质量对照采用逐层装载，覆盖全部 40 层，比较原生和 shifted mHC。6 个 GovReport 和 8 个 HumanEval 样本共计 543 个短续写参考 token，困惑度为 3.0116 → 2.9832，top-1 命中为 414 → 413。上述 HTTP 服务计时使用公开的 Eco-Tech W4A8 部署权重。

在 V4.1 W4A8 的小样本生成对照中，原生 xLLM 和完整版本在四篇 LongBench GovReport 上的 ROUGE-L 为 26.81 和 26.84，输出上限为 384 token。两侧原生客户端的 GSM8K 均通过 4/4，HumanEval 均通过 1/4。AIPerf 实际并发峰值为 8，代码通过数为 7/16 和 6/16。这套部署权重在本次样本中的代码通过率较低。在另一轮同进程反序 AIPerf 对照中，实际峰值仍为 8，`2ceb6e1cf` 和最终版本均通过 5/16 道代码题，其中两题的通过状态互换。

在另一个模型 V4-Flash-0731 W8A8 上，xLLM 在一次前向中为 43 层复用交错展开的旋转位置编码。在两侧均开启原有 ACL Graph 和共享专家融合的条件下，ShareGPT 实际并发 1 的吞吐从 8.245 提升至 8.808 输出 token/s。4K GovReport 实际峰值并发 4 和 12 的吞吐分别从 7.049 提升至 7.512、从 10.463 提升至 11.022。各配置在同八颗 910C die 上独立启动一次 TP8/EP8 服务。

## 验证服务

在另一个 shell 中，等待模型加载完成后查询 rank 0 的服务（本例端口为 `8010`）：

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models
```

模型列表应包含 `--model_id` 指定的 `Qwen3-8B`。调用 [OpenAI 兼容 API](/zh/basic_usage/openai_api/) 时使用该 ID；若修改 `PORT`，请求地址也要同步调整。

## 平台说明

- 示例使用 HCCL、`--block_size=128`、共享内存、Chunked Prefill、调度重叠和图执行。修改这些设置前，请先查看对应模型的部署配方。
- 同时运行多个独立服务时，分别配置 Master 地址、服务端口范围、日志目录和 HCCL 基础端口。
- 多机 NPU 部署还可能需要 `--rank_tablefile`。网络和 rank table 准备见 [多机部署](/zh/basic_usage/multi_machine/)，启动命令使用上文的统一启动器。
- Kernel 开发见 [昇腾 NPU TileLang Kernel 开发](/zh/dev_guide/tilelang_ascend_kernel_dev/)。
