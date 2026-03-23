# 使用 vLLM 部署并评测（以 Qwen/Qwen3.5-27B 为例）

本文档补齐 VLMEvalKit 在 “vLLM OpenAI 兼容服务” 场景下的使用流程，核心逻辑是：

1. 先把模型用 vLLM 起成一个（或多个）HTTP 服务，拿到可访问的 API 端点
2. 在 VLMEvalKit 中使用现有的 API 模型类（如 `GPT4V`）做评测，只需要把 API 端点替换为你的 vLLM 端点

VLMEvalKit 的 `GPT4V` 会把图像编码为 base64，并按 OpenAI 多模态 `image_url` schema 发送到 `/v1/chat/completions`（见 [base.py:message\_to\_openai\_message](file:///home/kenny.alan/vlmevalkit/vlmeval/api/base.py#L288-L323) 与 [gpt.py:generate\_inner](file:///home/kenny.alan/vlmevalkit/vlmeval/api/gpt.py#L161-L227)）。因此，你部署的 vLLM 服务需要支持 OpenAI 兼容的 Chat Completions 接口，并正确处理多模态 `content`。

## 0. 约定与前置条件

- 利用此教程进行部署测试前，请先确保你已在目标机器正确安装 `vllm` 工具
- 本文以 `Qwen/Qwen3.5-27B` 作为示例模型名（请根据你实际拉取/部署的 HuggingFace 或本地路径替换）
- 端点约定使用 OpenAI 兼容路径：`http://{host}:{port}/v1/chat/completions`
- 如果你的 vLLM 服务不需要鉴权，也需要给 VLMEvalKit 设置一个非空的 `OPENAI_API_KEY`（可用任意占位字符串），因为 API wrapper 会构造 `Authorization: Bearer ...` 头

## 1. 启动 vLLM OpenAI 兼容服务

### 1.1 单机单实例（最常用）

在一台机器上，用若干张 GPU 起一个 vLLM 实例，常用参数：

- `--host/--port`：服务监听地址与端口
- `--tensor-parallel-size`：张量并行（TP），通常设置为参与该实例的 GPU 数
  - 更多并行方式请参照 [vllm 文档](https://docs.vllm.ai/en/latest)
- `--gpu-memory-utilization`：显存使用上限（避免 OOM）
- `--max-model-len`：最大上下文长度（越大越吃显存）

示例（请按需替换 TP 与模型名）：

> 以下命令参考 `Qwen/Qwen3.5-27B` 官方提供的部署命令，运行机器为 2 x A100，请根据实际情况调整。

```bash
vllm serve Qwen/Qwen3.5-27B
  --port 12345
  --tensor-parallel-size 2  # 2 x A100
  --max-model-len 131072  # 128k context window
  --reasoning-parser qwen3
```

启动完成后，你需要记录用于评测的端点：

```text
http://{host}:12345/v1/chat/completions
```

### 1.2 不同卡型的配置建议（TP/DP 思路）

下表给出的是“如何思考配置”的建议，不绑定具体模型大小；请以你实际的模型参数量、上下文长度、KV cache 占用为准。

| 卡型   | 常见单卡显存 | 推荐起步策略                   | 典型调参方向                                                  |
| ---- | ------ | ------------------------ | ------------------------------------------------------- |
| H20  | 96GB   | 能单机放下优先单实例；吞吐不足再做 DP     | 增大 `--max-model-len` 前先确认 KV 占用；TP 一般取参与实例的 GPU 数       |
| A100 | 80GB   | 单实例（TP）优先；需要更大吞吐可多实例（DP） | `--gpu-memory-utilization` 适当保守；长上下文要同步降低并发与 batch 相关参数 |
| L20  | 48GB   | 更倾向于 TP 或量化；吞吐靠 DP 堆副本   | 适当降低 `--max-model-len`；必要时使用 vLLM 支持的量化/低精度加载能力         |

经验法则：

- TP（`--tensor-parallel-size`）解决“放不下/单实例需要更多卡”的问题
- DP（多实例 + 负载均衡）解决“吞吐不够/并发更高”的问题
- `--max-model-len` 是显存消耗大户，长上下文会显著抬高 KV cache 占用

## 2. 在 VLMEvalKit 中用 vLLM 端点评测（复用 GPT4V 类）

### 2.1 设置 API 端点

由于 VLMEvalKit 的 `supported_APIs` 里并未预置 `Qwen3.5-27B` 的条目，你需要手动进行添加。具体而言，你可以打开 `vlmeval/config/vlm_api.py`, 向其中添加条目：

```python
{
    "Qwen3.5-27B-vllm": partial(  # 模型名，用于在 `run.py` 中引用，不应与现存其他模型名冲突
        GPT4V,
        model='Qwen/Qwen3.5-27B',  # 此处的模型名需与 `vllm serve` 中使用的模型名一致
        api_base="http://localhost:12345/v1/chat/completions",  # 替换为你的 vLLM 端点
        key="sk-XXX",  # 如 vllm 无鉴权，随便填一个字符串即可
        temperature=0,
        timeout=1800,
        retry=10,
        verbose=False,
    ),
}
```

这里，我们直接复用 `GPT4V` 类，只是把 `api_base` 与 `key` 替换为你的 vLLM 端点与 API key。

### 2.2 用配置文件把模型名替换为 Qwen-3.5-VL

你也可以用 `run.py --config` 直接指定一组模型 x 评测集配置：

- `class`：使用现有 OpenAI schema 的 `GPT4V`
- `model`：填你在 vLLM 里部署的模型名（通常与 `vllm serve` 的第一个参数一致）
- 端点：通过 `OPENAI_API_BASE` 环境变量统一配置

示例：评测 `MMBench_DEV_EN_V11`（该数据集类是 `ImageMCQDataset`）：

```json
{
  "model": {
    "Qwen3.5-VL_vLLM": {
      "class": "GPT4V",
      "model": "Qwen/Qwen3.5-VL",
      "temperature": 0,
      "max_tokens": 1024
    }
  },
  "data": {
    "MMBench_DEV_EN_V11": {
      "class": "ImageMCQDataset",
      "dataset": "MMBench_DEV_EN_V11"
    }
  }
}
```

运行：

```bash
python run.py --config /abs/path/to/qwen3p5_vllm.json --api-nproc 32 --verbose
```

说明：

- `--api-nproc` 控制 VLMEvalKit 的并发调用数；如果你做了 DP（多副本），通常可以更高
- 使用 `--config` 时，CLI 里的 `--retry/--timeout` 等参数会被忽略；如需定制请在 `model` 配置里直接写入对应字段（`GPT4V` 支持 `retry/timeout/...` 等初始化参数）

### 2.3 快速连通性检查（推荐先做）

在正式跑 benchmark 前，先做一个最小可用性检查能快速定位 “端点/权限/多模态格式” 问题：

1. 先按 2.1 添加好模型配置
2. 用一个小数据集或少量样本跑一次推理（或用 `vlmutil check` 针对你定义的模型做检查，如 `vlmutil check Qwen3.5-27B-vllm`）

如果你看到大量 `Failed to obtain answer via API.`，通常需要检查：

- 端点路径是否包含 `/v1/chat/completions`
- vLLM 服务是否支持多模态 `image_url` 内容（以及是否接受 base64 data URL）
- 并发是否过高导致 429/超时（降低 `--api-nproc` 或增加 DP 副本）
