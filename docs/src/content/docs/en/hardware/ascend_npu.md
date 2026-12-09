---
title: "Ascend NPU"
description: "Run xLLM on Ascend NPUs with the NPU backend."
sidebar:
  order: 2
---

Set up an xLLM environment for Ascend NPU and start a service with the unified `xllm serve` command from [Launch xllm](/en/getting_started/launch_xllm/).

## Prerequisites

- Install the Ascend driver and Docker on the Linux host. Confirm that `npu-smi info` can see the NPUs, and choose an image matching the A2/A3 hardware and host CPU architecture.
- Check the [Model Support List](/en/supported_models/) for your backend and prepare the model weights in a directory accessible inside the container.
- The commands below mount your home directory at the same path. For weights stored elsewhere, add a mount such as `-v /path/to/models:/models:ro` and use the container path in `MODEL_PATH`.

## Start the container

Run the following commands on the host. Choose one development image for your hardware:

Browse the [Ascend ARM64 development image tags](https://quay.io/repository/xllm-ai/xllm?tab=tags) for A2 and A3.

| Hardware | Host CPU | Development image |
| --- | --- | --- |
| Ascend A2 | x86_64 | `quay.io/jd_xllm/xllm-ai:xllm-dev-a2-x86-cann9-20260911` |
| Ascend A2 | ARM64 | `quay.io/xllm-ai/xllm:latest-a2-arm64` |
| Ascend A3 | ARM64 | `quay.io/xllm-ai/xllm:latest-a3-arm64` |

The example below selects A3 ARM64; change `XLLM_IMAGE` for another platform.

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

For additional devices, add the corresponding `--device=/dev/davinciN` entries before creating the container.

The container remains after exit. Re-enter it with `docker start -ai xllm-npu` when stopped, or `docker exec -it xllm-npu bash` while it is running.

## Install xLLM

Run inside the container. If your image already includes the xLLM wheel and supports `xllm serve`, skip the source installation. Otherwise, clone the repository (or enter your existing checkout), initialize its submodules, and build and install the wheel for this backend:

```bash
git clone https://github.com/xLLM-AI/xllm.git
cd xllm

# Install pre-commit on first use
pip install pre-commit
pre-commit install

git submodule update --init --recursive
python setup.py install --device npu
```

You can also install directly with `python setup.py install`; the installer automatically detects the backend from the current PyTorch environment when `--device` is omitted.

An NPU wheel includes the complete xllm_ops vendor from the build environment, including shared libraries, operator metadata, tiling libraries, and kernels. Packaging follows the build's vendor selection: `${ASCEND_OPP_PATH}/vendors/custom_xllm_math` when its `op_api/include/aclnnop` directory exists, otherwise the legacy `${ASCEND_OPP_PATH}/vendors/xllm`. Both layouts are packaged at the fixed `xllm/opp/vendors/custom_xllm_math` path used by the launcher and native libraries. Packaging requires complete installed operator resources matching the Git revision of `third_party/xllm_ops`; missing resources or a revision mismatch fail the build. Other vendors are not bundled. Prepare any additional operator packages required by your model according to its deployment instructions.

To install an existing wheel on the target machine without rebuilding, replace the path below with the actual wheel file:

```bash
python -m pip install /path/to/xllm_npu*.whl
```

The target environment still needs CANN, drivers, hardware, and Python/PyTorch versions compatible with the wheel, but does not need a separate installation of the bundled `custom_xllm_math` vendor. The `xllm` launcher automatically configures its shared-library and custom OPP search paths while preserving the base CANN OPP configuration.

`python setup.py build` only builds the artifacts; the unified command requires the installed wheel and its packaged server binary. Check the installed command before continuing:

```bash
command -v xllm
xllm serve --help
```

## Launch the service

Run inside the container after replacing `MODEL_PATH` with your weights directory. This example starts one device. Adjust the backend settings using the target model recipe and [CLI Reference](/en/cli_reference/).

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

For two devices on one machine, replace the device selection and `NNODES` lines in the script with:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
NNODES=2
```

Run `xllm serve` once. The launcher assigns ranks and per-rank ports, writes `log/node_0.log`, `log/node_1.log`, and so on, and stays in the foreground. Do not pass `--node_rank` or wrap the command in a per-device loop.

### INT8 KV cache on Ascend 910C

For autoregressive models with ordinary causal GQA, use these options in the launch command above. The Python executor stores K/V in signed INT8 pages. During chunked prefill, each query attends to the preceding pages and to its causal prefix within the current chunk. The current chunk uses the original K/V precision.

```bash
--model_impl=python --npu_kernel_backend=TORCH --kv_cache_dtype=int8 \
--enable_chunked_prefill=true --enable_prefix_cache=true
```

Use `--enable_graph=false` for eager execution or `--enable_graph=true --python_graph_backend=aclgraph` for captured decode. Keep `--block_size=128` for the initial comparison and set `--kv_cache_dtype=auto` for the model-precision baseline. K and V each have one FP32 scale per token and KV head. On hybrid models, convolution and recurrent states retain their configured precision and share the cache budget with the GQA pages.

Prefix hits reuse the existing page table for K, V and both scales. Hybrid GDN models also restore the matching recurrent checkpoint. Set `--max_tokens_per_chunk_for_prefill` to a multiple of the block size to control the interval between these checkpoints.

For ACL Graph, set `--acl_graph_decode_batch_size_limit` to cover the expected active decode batch per rank. For example, with `--max_seqs_per_batch=64`, use `--acl_graph_decode_batch_size_limit=64` when memory allows. The default covers 16 sequences. An INT8 page pool can admit more long requests at the same cache budget, and batches above the graph limit fall back to eager execution.

With chunked prefill, prefix caching and ACL Graph decode enabled, the benefit depends on the cache budget and active batch. On Qwen3.6-35B-A3B (TP2, 3 GiB per rank), 48 concurrent GovReport requests with 8192 input and 512 output tokens each reached 485.15 and 487.61 output tokens/s with INT8 in two service launches. BF16 reached 444.89 and 443.64. At concurrency 8 with 128 output tokens, INT8 was 6.9–9.0% slower.

On Qwen3.5-397B-A17B (TP16, 4 GiB per rank), 36 requests with 8192 input and 256 output tokens at concurrency 24 increased from 134.86 to 160.34 output tokens/s. Median time to first token fell from 15.93 to 10.17 s and median time per output token changed from 71.85 to 72.69 ms. With the same server settings, naturally sized GovReport prompts at concurrency 12 went from 35.85 to 28.07 output tokens/s. Both comparisons used BF16 weights, identical requests and the default model-precision cache as the baseline. With both the server batch and decode graph limits raised to 48, 72 requests at client concurrency 64 reached peak generation concurrency of 17 with BF16 and 34 with INT8. Throughput rose from 152.73 to 172.65 output tokens/s, and P95 TPOT increased from 100.25 to 180.82 ms.

The INT8 chunked and prefix-cache paths use CANN's high-performance IFA mode for the cached history. Across six observed Qwen3.6-35B-A3B prefill batches, this reduced the time to attend to history and merge the current chunk by 32–38% relative to the previous INT8 path. Two 910C servers replaying the same 192 multi-turn requests at client concurrency 32 gained 5.9% and 12.5% in output throughput over the previous INT8 path. On both servers, the two INT8 versions reached the same peak of 32 active generations. INT8 throughput on this workload remained 12.5–21.1% below the native BF16 cache.

On a 27B dense Qwen model with 3 GiB per rank, 32 GovReport requests each used 8192 input and 128 output tokens. At client concurrency 4, INT8 changed throughput by +12.1% on one 910C die and −5.7% with TP2 on two dies. Peak unpadded decode batch sizes (BF16 to INT8) were 3 to 4 and 4 to 4, respectively. At client concurrency 32 the peaks were 3 to 6 and 6 to 12, with throughput gains of 48.7% and 19.4%.

On 910C, bulk prefill uses CANN DynamicQuant and checks physical row continuity once per step. Full-attention layers copy contiguous runs per KV head and scatter fragmented rows individually. The Qwen BF16 Q/K norm and partial mRoPE producer can write INT8 K/V and FP32 scales directly during ACL graph decode. The separate head-parallel writer handles a single vector-core pair with more than two KV heads. The 910C kernels use xLLM’s Triton and TileLang implementations. DeepInfer’s Ascend kernels illustrate the run check and producer fusion. [Paged store](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py) · [Fused transform](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/tilelang_ops/asc/fused_transform.py)

Against xLLM INT8 commit `081b4eeb9`, two paired Qwen3.6-35B-A3B TP2 runs with 3 GiB of KV per rank measured +4.55% output throughput on 24 natural-length GovReport requests and +0.61% on 48 ShareGPT requests. Both used a client concurrency of 12, with fixed outputs of 64 and 128 tokens respectively. With 40 GovReport requests fixed at 8192 input and 16 output tokens, client concurrency 16, throughput was 0.16% lower and the two launch pairs moved in opposite directions. In a separate four-request profile, 30 prefill scatters including run preparation took 0.574 ms on rank 0, down from 3.547 ms. Decode projection and cache writing took 0.159 ms, down from 0.218 ms.

For BF16 Qwen3.5-family MoE weights on 910C, small routed batches can pass sparse expert counts to CANN GroupedMatmul. The Qwen loader packs aligned expert matrices once in FRACTAL_NZ. Against INT8 commit `c47456917`, four independent Qwen3.6-35B-A3B service launches on one physical card (TP2) measured 3.4%, 3.6% and 2.1% higher ShareGPT output throughput at actual peak concurrency 1, 4 and 16. GovReport at actual concurrency 8 differed by 0.2%, within the variation between launches.

With the same expert implementation and 3 GiB per rank on TP4, 96 GovReport requests of 8192 input and 256 output tokens each reached a peak unpadded decode batch of 19 with BF16 KV and 38 with INT8 KV. Throughput rose from 350.80 to 403.60 output tokens/s while median TPOT increased from 37.53 to 53.79 ms. Both used 94 linear-state slots, client concurrency 64 and a server limit of 48. With 66 slots the throughput was 436.29 and 424.40 output tokens/s, respectively.

On 910C TP8, Qwen3.5-122B-A10B used its original BF16 weights and a 3 GiB cache budget per rank. The client submitted 56 GovReport requests at concurrency 48, each with 8192 input and 128 output tokens. Peak decode batches were 16 for native BF16 KV, 32 for the previous INT8 implementation (`c47456917`), and 32 for this INT8 revision. Output throughput was 185.99, 203.02, and 200.15 tok/s respectively. From native BF16 to this revision, median TTFT fell from 15.85 to 10.71 s and median TPOT rose from 50.60 to 85.44 ms. On ShareGPT at actual decode peaks of 1, 4, and 16, output throughput improved by 4.12%, 2.16%, and 1.35% over the previous INT8 implementation. Each TP8 configuration used one independent service launch.

All three 122B configurations passed the same 30 of 32 HumanEval cases through both the native client and AIPerf. In native BF16, previous INT8, and current INT8 order, strict GSM8K scores were 28/32, 28/32, and 27/32. ROUGE-L on 16 LongBench GovReport documents was 31.55, 31.27, and 31.15.

On one 64 GiB 910C die, all three Qwen3-30B-A3B configurations used the same BF16 row-parallel weight loading adaptation, a 1 GiB cache budget, and a decode limit of 8. The client submitted 48 ShareGPT requests with 128 output tokens each. All three reached 8 sequences. Native BF16 experienced preemption and averaged 6.82 sequences per decode step. Both INT8 versions averaged 8. Output throughput was 128.28 tok/s for this revision, 126.56 for previous INT8, and 115.27 for BF16. At concurrency 4 the corresponding results were 71.03, 73.48, and 72.10 tok/s.

### DeepSeek V4.1-Flash on Ascend 910C

The text model uses xLLM's CSA2 cache layout. The BF16 shifted mHC path passes the previous sublayer's mixing coefficients to the A3 kernel and keeps the new projection in FP32. With CANN 9.1, paired device profiles of the first fused implementation and the FP32 revision measured 34.27 and 30.33 µs at one token, 192.04 and 170.09 µs at 512 tokens, and 337.26 and 297.92 µs at 1,024 tokens. Each value combines two same-die launches with 12 measured calls per size in each launch.

The complete first decoder block, using all 384 published experts and the model's native attention, preserved the native top-six expert set on all 1,325 tested prefill and decode rows. For the original-weight expert path on a single EP16 partition, reusing the valid route indices for both weight packing and CANN finalization reduced registered FFN graph time from 1,734.49 to 1,613.46 µs at 1,024 tokens versus the finalization-only revision. The two versions produced bitwise-identical FFN outputs. W4A8 and W8A8 exports use their own quantized expert implementation.

On the public V4.1-Flash W4A8 export, the A3 path uses CANN ClippedSwiglu and quantizes each token before dispatch to the routed and shared experts. Reusing these inputs reduced full FFN graph time on one EP8 partition from 1,408 to 1,332 µs at 1,024 tokens. At one token it went from 343 to 347 µs. At the service level, native xLLM and revision `bc60eb3cb` on the same eight dies delivered 5.517 and 5.867 output tokens/s for 16 ShareGPT requests with 24 output tokens each. Both averaged 7.83 active decode sequences and peaked at 8. Median TTFT was 6.48 and 6.81 s, and P95 TTFT was 17.14 and 15.60 s. Each used one eager launch, TP8/EP8, 4 GiB of cache per rank and identical host placement for the layer 14 Engram table.

For V4.1 CSA2 on A3, xLLM preserves stable score ordering, sorts the selected column numbers on vector cores and rounds large index tensors directly on the model's E2M1 grid. Compared with `bc60eb3cb` in the same eager TP8/EP8 W4A8 process, the two changes together raised throughput from 0.422 to 0.537 output tokens/s (+27.3%) across three groups of four 4K GovReport requests. Each request generated eight tokens, actual decode concurrency stayed at four, and median TTFT fell from 37.26 to 25.21 s. On 16 ShareGPT requests at actual peak eight and 12 output tokens per request, two independent same-process comparisons measured gains of 33.2% and 2.9% on different 910C hosts. In paired four-request device traces, each of the eight ranks eliminated 328 AiCPU sorts of selected columns, 41 block-mask expansions and 61 large boundary searches. Those kernels had occupied 3.03–3.05 s per rank without overlapping another kernel.

With native xLLM and revision `2ceb6e1cf` on the same loaded V4.1 W4A8 checkpoint, 16 ShareGPT requests with 12 output tokens each went from 0.608 to 0.865 output tokens/s. Both runs peaked at eight active decode sequences and averaged 7.65. Median TTFT fell from 36.82 to 19.99 s and median TPOT from 10.68 to 8.19 s. This comparison includes the mHC, MoE and CSA2 changes. Both sides use the model's native CSA2 cache layout.

In eager execution, A3 shares the exact maximum context length across a forward. Decode layers that reuse the same sparse indices also share the per-sequence visibility masks until the next index selection. Two groups of four 4K GovReport requests compared `2ceb6e1cf`, length reuse alone, and both changes. Each request generated eight tokens and all decode steps had four active sequences. With a separate 4K warm-up, the first group measured 2.722, 2.934 and 3.021 output tokens/s. The second group used four different documents and reversed the execution order, measuring 2.723, 3.019 and 3.071 output tokens/s in the same version order. Median TPOT fell from 908 to 786 ms and from 783 to 673 ms across the two groups. On a second 910C host, eight ranks loaded the A3-scoped release code. Four further documents at the same actual concurrency went from 2.785 to 2.934 output tokens/s (+5.3%), with median TPOT decreasing from 878 to 806 ms.

Against `2ceb6e1cf`, output throughput rose by 7.2% on six serial ShareGPT requests, 14.9% on 16 ShareGPT requests averaging 7.65 active decode sequences, and 10.9% on 24 GovReport requests averaging 11.0. The latter two peaked at 8 and 12. At peak 8, median TPOT fell from 1,525 to 1,240 ms while median TTFT rose from 2.47 to 2.96 s. Paired four-request profiles on the release code measured 506 → 11 scalar stream synchronizations on rank 0 over 11 forwards. Each of the eight ranks issued 780 → 180 single-row boolean scatters for masks containing compressed columns.

On the official V4.1-Flash weights, the native BF16 routed experts alone require 1,012.5 GiB, exceeding the 976.29 GiB available across 16 idle dies. A separate layer-streamed evaluation compared native and shifted mHC over all 40 layers. On 543 reference continuation tokens from six GovReport and eight HumanEval examples, perplexity went from 3.0116 to 2.9832 and top-one matches against the reference went from 414 to 413. These scores cover short teacher-forced continuations on the original weights. The HTTP timings above use the public Eco-Tech W4A8 export.

In a small generation check with V4.1 W4A8, native xLLM and the full revision scored 26.81 and 26.84 ROUGE-L on four LongBench GovReport documents capped at 384 output tokens. Both passed 4/4 GSM8K tasks and 1/4 HumanEval tasks through the native client. Through AIPerf, native and the full revision passed 7/16 and 6/16 code tasks at actual peak concurrency eight. The absolute code pass rates warrant a separate evaluation of the deployment checkpoint for code workloads. In a reverse-order AIPerf round at peak eight, revision `2ceb6e1cf` and the release both passed 5/16, with two individual tasks changing outcomes.

For the separate V4-Flash-0731 W8A8 model, xLLM reuses interleaved rotary rows across the 43 decoder layers within each forward. With the existing ACL Graph path and shared-expert fusion enabled on both sides, this change raised ShareGPT throughput at actual concurrency 1 from 8.245 to 8.808 output tokens/s. On 4K GovReport at actual peak concurrency 4 and 12 the rates rose from 7.049 to 7.512 and from 10.463 to 11.022. Each configuration used a separate TP8/EP8 service launch on the same eight 910C dies.

## Verify the service

In another shell, wait for model loading to finish and query the rank-0 service (port `8010` in this example):

```bash
curl http://127.0.0.1:8010/health
curl http://127.0.0.1:8010/v1/models
```

The model list should include `Qwen3-8B`, as set by `--model_id`. Use that ID in requests to the [OpenAI-Compatible APIs](/en/basic_usage/openai_api/). If you change `PORT`, update the request URLs as well.

## Platform notes

- The example uses HCCL, `--block_size=128`, shared memory, chunked prefill, schedule overlap, and graph execution. Check the model recipe before changing these settings.
- For multiple independent services, use separate master addresses, service port ranges, log directories, and HCCL base ports.
- Multi-machine NPU deployments may also require `--rank_tablefile`. See [Multi-Machine Deployment](/en/basic_usage/multi_machine/) for network and rank-table preparation, and use the unified launcher described above.
- Kernel development is covered in [TileLang Kernel Development on Ascend NPU](/en/dev_guide/tilelang_ascend_kernel_dev/).
