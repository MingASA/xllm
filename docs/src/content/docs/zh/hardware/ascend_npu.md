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

检查xllm是否安装成功：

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

对于使用因果 GQA 或 MHA 的自回归模型，在上述启动命令中设置以下选项。Python 执行器将 K/V 分页存为有符号 INT8。分块 prefill 时，每个查询读取已缓存的历史页，并在当前块内按因果顺序读取原始精度的 K/V。

```bash
--model_impl=python --npu_kernel_backend=TORCH --kv_cache_dtype=int8 \
--enable_chunked_prefill=true --enable_prefix_cache=true
```

使用 `--enable_graph=false` 运行 Eager，或使用 `--enable_graph=true` 捕获 decode。初次对照可沿用 `--block_size=128`，将 `--kv_cache_dtype` 改成 `auto` 即可测量模型原始精度。K 和 V 分别为每个 token 的每个 KV head 保存一个 FP32 尺度。混合模型的卷积和递归状态沿用配置中的精度，并与 GQA 页共享缓存预算。

前缀命中时，K、V 和两份尺度共用已有页表。GDN 混合模型同时恢复匹配的递归状态检查点。将 `--max_tokens_per_chunk_for_prefill` 设为块大小的整数倍，可以控制检查点间距。

使用 ACL Graph 时，将 `--acl_graph_decode_batch_size_limit` 设到能够覆盖每个 rank 预期的解码并发。例如，使用 `--max_seqs_per_batch=64` 且显存充足时，可以设置 `--acl_graph_decode_batch_size_limit=64`。默认上限为 16。相同缓存预算下，INT8 可以同时容纳更多长请求，超过图上限的批次会回退到 Eager。

需要 CANN 9.3 和 Triton-Ascend。安装 TileLang 后，算子注册表可为 ACL Graph 选择 TileLang 写入实现。BF16 和 FP16 缓存沿用原有写入算子。页大小支持 32 的整数倍，上限为 512。每层每个 token 的每个 KV head 占用 `2 × (head_dim + 4)` 字节。这个数字包含两份 FP32 尺度，未计入页对齐、工作区及混合模型状态。GLM-5.2 SFA 继续使用独立的打包 C8 格式。

以下扩展路径处于实验阶段，部署前请在目标设备验证精度、回放和吞吐。

| 路径 | 运行约束 |
| --- | --- |
| 连续批处理与推测解码 | 普通单查询使用 FIA。宽查询、滑动窗口和动态接受长度通过 Triton 直接读取量化页。拒绝的尾部由有效长度屏蔽，修复时同时覆盖数据和尺度。 |
| 编译 | `--enable_torch_compile=true --enable_graph=false` 适用于普通未分片解码。Inductor 追踪只读解码算子，原地写入和预填充 FIA 在图外执行。 |
| VMM 与共享存储 | 固定或弹性 VMM 按整组映射 K、V 和两份尺度。共享静态布局仅用于本地 Qwen 混合模型，不能同时配置 VMM、PD、Host 或 Store。共享 MTP 仅限行宽匹配的 Qwen3.5 Full 草稿层。 |
| PD | Mooncake 两端及同集群 Worker 应使用相同版本，打包输入协议为 v18。直接 PULL 要求匹配的 TP 布局。固定 VMM 仅允许无草稿的 Full 层。带 CP 副本的预填充仅使用静态 PUSH。 |
| Host 与 Store | 使用独立逐层页并设置 `--host_blocks_factor` 大于 1。Store 需要前缀缓存。更换权重时应更换模型标识。 |
| CP 与 DCP | CP 预填充使用 KV 副本及无历史的因果提示。Qwen3.5 Dense DCP 沿用本地复制头分组条件，禁用推测解码、PD、VMM 和卸载。 |

910C 上的批量 INT8 Prefill 使用 CANN DynamicQuant，每步检查一次物理缓存槽的连续性。各全注意力层按 KV 头连续写入有序区段，并逐个写入分散的缓存槽。[DeepInfer 分页写入设计](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py)

910C 上受支持的 Qwen GQA 解码图将 BF16 Q/K 归一化、部分 mRoPE 与 INT8 KV 写入合并。当解码批次最多有两个 token，且每 rank 的 KV 头数大于两个时，使用单独的按头并行写入算子。[DeepInfer 融合变换设计](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py)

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
