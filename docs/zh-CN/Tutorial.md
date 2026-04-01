# VLMEvalKit 评测教程

本教程将完整演示如何使用 VLMEvalKit 进行端到端评测：从启动推理到使用统一的 `report()` 接口读取结果。我们以 **Seed2.0-Lite**（API 推理模型）评测 **MMMU_DEV_VAL** 基准为例。

## 前置条件

1. 安装 VLMEvalKit：

```bash
git clone https://github.com/open-compass/VLMEvalKit.git
cd VLMEvalKit
pip install -e .
```

2. 设置 API 密钥。Seed2.0-Lite 使用 Doubao（火山引擎 Ark）后端，需要配置：

```bash
# 在仓库根目录的 .env 文件中添加，或直接 export：
export DOUBAO_VL_KEY=<your-api-key>
# LLM Judge 所需
export OPENAI_API_KEY=<your-api-key>
```

## 第一步：查看可用模型与数据集

VLMEvalKit 提供 `vlmutil`（别名 `ve`）命令行工具：

```bash
vlmutil mlist API          # 列出可用 API 模型（包含 Seed2.0-Lite）
vlmutil dlist all           # 列出所有支持的数据集（包含 MMMU_DEV_VAL）
```

也可通过代码验证：

```python
from vlmeval.config import supported_VLM
from vlmeval.dataset import SUPPORTED_DATASETS

assert 'Seed2.0-Lite' in supported_VLM
assert 'MMMU_DEV_VAL' in SUPPORTED_DATASETS
```

## 第二步：运行评测

主入口为 `run.py`，基本用法：

```bash
python run.py --model <model_name> --data <dataset_name> [options]
```

以本教程为例：

```bash
python run.py --model Seed2.0-Lite --data MMMU_DEV_VAL --work-dir examples --verbose --api-nproc 64
```

> **提示**：`--api-nproc 64` 可增大 API 并发数（默认为 4），显著缩短 API 模型的推理耗时。在后续运行中加上 `--reuse` 可复用已有的预测结果，跳过已完成的推理。

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--model` | 一个或多个模型名（需在 `vlmeval/config/` 中注册） |
| `--data` | 一个或多个数据集名（需在 `vlmeval/dataset/` 中注册） |
| `--work-dir` | 输出目录（默认 `./outputs`，可通过 `MMEVAL_ROOT` 环境变量覆盖） |
| `--verbose` | 开启详细日志 |
| `--mode` | `all`（默认，推理 + 评测）、`infer`（仅推理）、`eval`（仅评测） |
| `--api-nproc` | API 并发调用数（默认 4） |
| `--judge` | 显式指定评测所用的 judge 模型 |
| `--reuse` | 复用已有的预测文件和临时 pickle 文件 |

### 内部执行流程

`run.py` 对每个 (model, dataset) 组合执行以下步骤：

1. **生成运行 ID**：`T{date}_G{git_hash}`，便于复现追溯
2. **创建输出目录**：
   - `{work_dir}/{model_name}/{eval_id}/` -- 存放本次运行的全部产物
   - `{work_dir}/{model_name}/` -- 软链接指向最新产物，方便快速访问
3. **构建数据集**：将 TSV 数据文件下载到 `~/LMUData/`（若未缓存），构造数据集对象
4. **执行推理**：逐样本调用模型 API，将预测结果保存为 `{model}_{dataset}.tsv`
5. **执行评测**：通过 `dataset.evaluate(result_file, **judge_kwargs)` 计算指标，写入评分文件
6. **建立软链接**：将所有结果文件链接到 `{work_dir}/{model_name}/` 下

### 输出目录结构

运行完成后，`examples/` 目录结构如下：

```
examples/
  Seed2.0-Lite/
    T20260401_Gebe11036/                                  # 带时间戳的运行目录
      Seed2.0-Lite_MMMU_DEV_VAL.tsv                       # 模型预测结果（每行一个样本）
      Seed2.0-Lite_MMMU_DEV_VAL_chatgpt-0125.tsv          # 逐样本 judge 结果
      Seed2.0-Lite_MMMU_DEV_VAL_chatgpt-0125_acc.csv      # 汇总准确率指标
    Seed2.0-Lite_MMMU_DEV_VAL.tsv -> T.../...              # 指向最新预测的软链接
    Seed2.0-Lite_MMMU_DEV_VAL_chatgpt-0125.tsv -> ...
    Seed2.0-Lite_MMMU_DEV_VAL_chatgpt-0125_acc.csv -> ...
```

关于 judge 命名：对于 MMMU 等 MCQ（选择题）数据集，VLMEvalKit 使用 LLM judge（默认 `chatgpt-0125`）从模型的自由格式回复中提取答案，再与标准答案比对。若 judge API 不可用，则回退至精确匹配（`EM`）。judge 名称会出现在产物文件名中。

评测结果可从 https://opencompass.openxlab.space/utils/Seed2.0-Lite.tar 下载。

## 第三步：使用 `report()` 读取结果

每个数据集类都继承了 `ImageBaseDataset` 提供的统一 `report()` 类方法。它提供了一个统一的接口来汇总已有输出文件中的评测结果，无需手动解析 CSV。

### 基本用法

```python
from vlmeval.dataset import MMMUDataset

result = MMMUDataset.report(
    model_name='Seed2.0-Lite',
    dataset_name='MMMU_DEV_VAL',
    root='examples',              # 评测时使用的 --work-dir
    judge_name='chatgpt-0125',    # 使用的 judge（不确定时查看文件名）
)
print(result)
```

在本教程的评测结果上运行上述代码，输出为：

```python
{
    'model_name': 'Seed2.0-Lite',
    'dataset_name': 'MMMU_DEV_VAL',
    'response_err_rate': 0.0,
    'judge_err_rate': 0.0067,
    'response_err_rate (judge)': 0.0,
    'overall': 84.78,
}
```

Seed2.0-Lite 在 MMMU_DEV_VAL（validation 子集）上达到 **84.78% 总体准确率**，响应错误率为 0%，judge 错误率仅 0.67%。

### `report()` 返回值

`report()` 返回一个字典，包含以下字段：

| 字段 | 说明 |
| --- | --- |
| `model_name` | 模型名称 |
| `dataset_name` | 数据集名称 |
| `response_err_rate` | 模型未能产生有效响应的样本比例 |
| `judge_err_rate` | Judge 失败的样本比例（若未使用 judge 则为 None） |
| `overall` | 主指标（MCQ 数据集为准确率） |
| `rating` | （`verbose=True` 时）完整分类细项，以 dict 或 DataFrame 形式返回 |

### `report()` 内部原理

`report()` 是一个**类方法**，它读取已有的输出文件，**不会**重新执行评测。它整合了三部分信息：

1. **响应错误率** -- 读取预测文件（`{model}_{dataset}.tsv`），统计无效响应
2. **Judge 错误率** -- 读取 judge 结果文件，统计 judge 失败数
3. **得分** -- 读取评分文件（如 `_acc.csv`），提取总体指标

该方法根据数据集类定义的命名约定定位文件：

```python
PRED_FORMAT   = "{model_name}_{dataset_name}.tsv"
JUDGE_FORMAT  = "{model_name}_{dataset_name}_{judge_name}.tsv"      # MCQ 数据集
RATING_FORMAT = "{model_name}_{dataset_name}_{judge_name}_acc.csv"  # MCQ 数据集
```

它在 `{root}/{model_name}/` 下搜索这些文件（沿用 `run.py` 创建的软链接结构）。

### 使用 `build_dataset` 获取数据集类

如果不知道确切的类名，可以用 `build_dataset` 获取数据集对象，再调用其 `report()` 方法：

```python
from vlmeval.dataset import build_dataset

ds = build_dataset('MMMU_DEV_VAL')
result = ds.report(
    model_name='Seed2.0-Lite',
    dataset_name='MMMU_DEV_VAL',
    root='examples',
    judge_name='chatgpt-0125',
)
```

### 为 MCQ 数据集传入 `judge_name`

MCQ 数据集的产物文件名中包含 judge 名称，需向 `report()` 传入正确的 judge 名称：

```python
# 使用了 LLM judge（MCQ 数据集的默认行为）：
result = MMMUDataset.report('Seed2.0-Lite', 'MMMU_DEV_VAL', root='examples', judge_name='chatgpt-0125')

# 使用了精确匹配：
result = MMMUDataset.report('Seed2.0-Lite', 'MMMU_DEV_VAL', root='examples', judge_name='EM')
```

若未指定，`report()` 默认使用 `DEFAULT_JUDGE`（MCQ 数据集为 `chatgpt-0125`）。

**提示**：查看输出目录中的文件名即可确认实际使用的 judge。

## 第四步：拆分推理与评测

推理与评测可以分两步执行：

```bash
# 步骤 A：仅推理
python run.py --model Seed2.0-Lite --data MMMU_DEV_VAL --work-dir examples --mode infer

# 步骤 B：仅评测（读取已有预测）
python run.py --model Seed2.0-Lite --data MMMU_DEV_VAL --work-dir examples --mode eval --reuse
```

适用场景：
- 需要在评测前检查模型预测结果
- 需要用不同的 judge 重新评测（`--judge`）
- 推理成功但评测失败（如 judge API 暂不可用）

也可使用 `vlmutil` 直接评测单个预测文件：

```bash
vlmutil eval examples/Seed2.0-Lite/Seed2.0-Lite_MMMU_DEV_VAL.tsv
```

## 第五步：多卡并行与配置文件

### 多卡并行

对于在本地运行的开源模型，使用 `torchrun`：

```bash
torchrun --nproc-per-node=4 run.py --data MMMU_DEV_VAL --model InternVL3-8B --work-dir examples
```

### 配置文件用于复杂评测

当需要评测多个模型 x 数据集组合时，可使用 `--config`：

```json
{
    "model": {
        "Seed2.0-Lite": {},
        "Seed2.0-Pro": {}
    },
    "data": {
        "MMMU_DEV_VAL": {
            "class": "MMMUDataset",
            "dataset": "MMMU_DEV_VAL"
        }
    }
}
```

```bash
python run.py --config config.json --work-dir examples
```

已在 `supported_VLM` 中注册的模型可使用 `{}` 作为值。详见 [ConfigSystem](/docs/zh-CN/ConfigSystem.md)。

## 环境变量参考

| 变量名 | 用途 |
| --- | --- |
| `LMUData` | 数据集下载/缓存根目录（默认 `~/LMUData`） |
| `MMEVAL_ROOT` | 未指定 `--work-dir` 时的默认输出根目录 |
| `PRED_FORMAT` | 预测文件格式：`tsv`（默认）、`xlsx` 或 `json` |
| `EVAL_FORMAT` | 评测结果格式：`csv`（默认）或 `json` |
| `EVAL_PROXY` | 评测（judge）阶段的 HTTP 代理 |
| `SKIP_ERR=1` | 推理出错时跳过并记录，而非中止 |

## 总结

完整工作流：

```
1. 运行评测     ->  python run.py --model ... --data ... --work-dir examples
2. 读取结果     ->  DatasetClass.report(model_name, dataset_name, root='examples')
```

`report()` 接口是编程读取评测结果的推荐方式。它是数据集类的类方法，仅从输出文件中读取，在所有数据集类型上提供一致的字典输出。
