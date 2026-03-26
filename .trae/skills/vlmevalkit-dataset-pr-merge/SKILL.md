---
name: vlmevalkit-dataset-pr-merge
description: Merges upstream dataset PRs into this VLMEvalKit fork and adapts to local architecture. Invoke when user asks to integrate/port dataset changes or merge a dataset PR into a new branch.
---

# VLMEvalKit Dataset PR Merge

将上游（open-compass/VLMEvalKit）或其他来源的“评测集相关 PR”合入当前仓库，并按本仓库架构完成适配与验证。

## 适用场景

- 用户给出一个 PR 链接，要求合入当前仓库（通常先基于 main 建新分支再合入）
- 用户要求“把某个评测集/数据集实现从上游 port 过来”
- 合入后需要补齐本仓库约定：DEFAULT_JUDGE / JUDGE_FORMAT / RATING_FORMAT / 并发评测等

## 输入信息（尽量从上下文提取）

- PR 链接（GitHub URL）
- 目标分支名（默认按用户要求，如 feat_0325）
- 本仓库与 upstream 的差异点（优先读 docs/zh-CN/Quickstart.md 与 docs/zh-CN/README.md 等入口）
- 影响范围：新增/修改了哪些数据集类、注册表、评测逻辑

## 工作流程

### 1) 建分支并获取 PR 变更

- 基于 main 创建目标分支（例如 feat_0325）
- 获取 PR 的变更集：
  - 优先使用 git fetch PR 分支后 merge / cherry-pick
  - 如果冲突较多，按文件维度对齐本仓库结构进行手工迁移

产出标准：
- 目标分支包含 PR 核心改动，能在本仓库结构下导入与运行

### 2) 适配本仓库数据集规范（关键）

对每个新增/改动的数据集类，检查并补齐：

- `DEFAULT_JUDGE`
  - 语义：该数据集在需要 LLM Judge 时默认使用的 judge 模型名
  - 约束：值必须能被 `build_judge` 接受（例如 API judge 或内部路由名称）

- `JUDGE_FORMAT` 与 `RATING_FORMAT`
  - 用于规范 judge 文件与 metric 文件命名（避免散落拼接）
  - 路径获取必须尽量通过：
    - `get_judge_file_path(...)`
    - `get_rating_file_path(...)`

- 评测阶段并发
  - 需要并发调用 API/Judge 的地方，优先用 `track_progress_rich` 做并发调度与进度展示
  - 避免在单线程循环中逐条调用 API（性能过差）

产出标准：
- 数据集 evaluate/infer 相关逻辑不依赖硬编码路径
- Judge 与 rating 产物命名一致，可复用、可定位

### 3) 更新数据集注册/映射

- 确保数据集在 `vlmeval/dataset/__init__.py` 的注册/映射中可被发现：
  - `SUPPORTED_DATASETS`
  - 数据集组（如有）
  - 任何本仓库特有的 build_dataset 路由

产出标准：
- `from vlmeval.dataset import build_dataset` 可构建该数据集
- `vlmutil dlist` 能展示该数据集（如工具依赖该注册表）

### 4) 复用与断点恢复（如涉及）

- 评测/打分产物尽量遵循既有的复用逻辑：
  - 预测文件复用（--reuse）
  - 辅助文件复用（--reuse-aux）
- judge/rating 文件路径与命名必须稳定，否则复用失效

### 5) 快速验证（必须做）

在不引入额外大改动的前提下，至少验证：

- 导入与构建：
  - `python -c "from vlmeval.dataset import build_dataset; print(build_dataset('<DATASET_NAME>'))"`
- （可选）跑一个小规模 / 单数据集的 infer 或 eval：
  - `python run.py --data <DATASET_NAME> --model <MODEL_NAME> --mode eval --reuse`
- 如果 PR 涉及生成类数据集，使用对应入口（如 `run_gen.py`）

产出标准：
- 不因缺依赖、路径错误、注册缺失导致的即时崩溃

## 常见适配点速查

- 本仓库 run.py 可能会：
  - 从 dataset 读取 `DEFAULT_JUDGE` 作为默认 judge（未显式传 `--judge` 时）
  - 将 `--reuse-aux` 影响 judge/rating 复用策略

- 多进程/分布式：
  - 某些数据集 prepare 工作需要仅在 RANK0 执行，再 barrier 同步

## 输出要求（交付给用户）

- 列出实际修改的关键文件与目的（只列重要的）
- 给出一条可复现的最小命令（构建/评测）
- 如果存在与 upstream 行为差异，明确差异点与原因（但不展开长篇说明）
