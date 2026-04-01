# Evaluation Tutorial with VLMEvalKit

This tutorial walks through a complete evaluation using VLMEvalKit: from launching inference to reading results with the unified `report()` interface. We use **Seed2.0-Lite** (an API-based reasoning VLM) on the **MMMU_DEV_VAL** benchmark as a concrete example.

## Prerequisites

1. Install VLMEvalKit:

```bash
git clone https://github.com/open-compass/VLMEvalKit.git
cd VLMEvalKit
pip install -e .
```

2. Set your API key. Seed2.0-Lite uses the Doubao (Volcengine Ark) backend, so you need:

```bash
# In .env at the repo root, or export directly:
export DOUBAO_VL_KEY=<your-api-key>
# That is used by the LLM judge
export OPENAI_API_KEY=<your-api-key>
```

## Step 1: Discover Available Models and Datasets

VLMEvalKit provides `vlmutil` (alias `ve`) for discovery:

```bash
vlmutil mlist API          # list available API models (includes Seed2.0-Lite)
vlmutil dlist all           # list all supported datasets (includes MMMU_DEV_VAL)
```

You can also check programmatically:

```python
from vlmeval.config import supported_VLM
from vlmeval.dataset import SUPPORTED_DATASETS

assert 'Seed2.0-Lite' in supported_VLM
assert 'MMMU_DEV_VAL' in SUPPORTED_DATASETS
```

## Step 2: Run the Evaluation

The main entrypoint is `run.py`. The basic pattern is:

```bash
python run.py --model <model_name> --data <dataset_name> [options]
```

For our example:

```bash
python run.py --model Seed2.0-Lite --data MMMU_DEV_VAL --work-dir examples --verbose --api-nproc 64
```

> **Tip**: `--api-nproc 64` increases API parallelism (default is 4), dramatically reducing wall-clock time for API models. Add `--reuse` on subsequent runs to reuse existing predictions and skip already-completed inference.

Key arguments:

| Argument | Description |
| --- | --- |
| `--model` | One or more model names (as registered in `vlmeval/config/`) |
| `--data` | One or more dataset names (as registered in `vlmeval/dataset/`) |
| `--work-dir` | Output directory (default: `./outputs`, overridable via `MMEVAL_ROOT` env var) |
| `--verbose` | Enable verbose logging |
| `--mode` | `all` (default, inference + evaluation), `infer` (inference only), or `eval` (evaluation only) |
| `--api-nproc` | Number of parallel API calls (default: 4) |
| `--judge` | Explicitly set the judge model for evaluation |
| `--reuse` | Reuse existing prediction and temporary pickle files from previous runs |

### What Happens Under the Hood

`run.py` executes the following steps for each (model, dataset) pair:

1. **Generate a run ID**: `T{date}_G{git_hash}` for reproducibility
2. **Create output directories**:
   - `{work_dir}/{model_name}/{eval_id}/` -- stores all artifacts for this run
   - `{work_dir}/{model_name}/` -- symlinks to the latest artifacts for quick access
3. **Build the dataset**: downloads the TSV data file to `~/LMUData/` (if not cached), constructs the dataset object
4. **Run inference**: calls the model API for each sample, saves predictions to `{model}_{dataset}.tsv`
5. **Run evaluation**: computes metrics via `dataset.evaluate(result_file, **judge_kwargs)`, writes score files
6. **Symlink artifacts**: links all result files into `{work_dir}/{model_name}/` for easy access

### Output Directory Layout

After the run completes, the `examples/` directory looks like:

```
examples/
  Seed2.0-Lite/
    T20260401_Gebe11036/                                  # timestamped run directory
      Seed2.0-Lite_MMMU_DEV_VAL.tsv                       # predictions (one row per sample)
      Seed2.0-Lite_MMMU_DEV_VAL_chatgpt-0125.tsv          # per-sample judge results
      Seed2.0-Lite_MMMU_DEV_VAL_chatgpt-0125_acc.csv      # aggregated accuracy metrics
    Seed2.0-Lite_MMMU_DEV_VAL.tsv -> T.../...              # symlink to latest prediction
    Seed2.0-Lite_MMMU_DEV_VAL_chatgpt-0125.tsv -> ...
    Seed2.0-Lite_MMMU_DEV_VAL_chatgpt-0125_acc.csv -> ...
```

Note on judge naming: For MCQ datasets like MMMU, VLMEvalKit uses an LLM-based judge (default: `chatgpt-0125`) to extract the answer from free-form model responses before comparing against the ground truth. If the judge API is unavailable, it falls back to exact matching (`EM`). The judge name appears in the artifact filenames.

The generated results can be downloaded at https://opencompass.openxlab.space/utils/Seed2.0-Lite.tar

## Step 3: Read Results with `report()`

Every dataset class inherits a unified `report()` class method from `ImageBaseDataset`. It provides a single interface to summarize results from existing output files -- no need to manually parse CSVs.

### Basic Usage

```python
from vlmeval.dataset import MMMUDataset

result = MMMUDataset.report(
    model_name='Seed2.0-Lite',
    dataset_name='MMMU_DEV_VAL',
    root='examples',              # the --work-dir used during evaluation
    judge_name='chatgpt-0125',    # the judge used (check filenames if unsure)
)
print(result)
```

Running the above on our evaluation produces:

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

Seed2.0-Lite achieves **84.78% overall accuracy** on MMMU_DEV_VAL (validation split) with 0% response error rate and only 0.67% judge error rate.

### What `report()` Returns

`report()` returns a dict containing:

| Key | Description |
| --- | --- |
| `model_name` | The model name |
| `dataset_name` | The dataset name |
| `response_err_rate` | Fraction of samples where the model failed to produce a valid response |
| `judge_err_rate` | Fraction of samples where the judge failed (None if no judge was used) |
| `overall` | The primary metric (accuracy for MCQ datasets) |
| `rating` | (when `verbose=True`) Full breakdown: a dict or DataFrame with per-category scores |

### How `report()` Works Internally

`report()` is a **classmethod** that reads pre-existing output files -- it does NOT re-run evaluation. It combines three pieces of information:

1. **Response error rate** -- reads the prediction file (`{model}_{dataset}.tsv`) and counts invalid responses
2. **Judge error rate** -- reads the judge result file and counts judge failures
3. **Score** -- reads the rating file (e.g., `_acc.csv`) and extracts the overall metric

The method locates files using naming conventions defined by the dataset class:

```python
PRED_FORMAT   = "{model_name}_{dataset_name}.tsv"
JUDGE_FORMAT  = "{model_name}_{dataset_name}_{judge_name}.tsv"      # MCQ datasets
RATING_FORMAT = "{model_name}_{dataset_name}_{judge_name}_acc.csv"  # MCQ datasets
```

It searches under `{root}/{model_name}/` for these files (following the symlink structure created by `run.py`).

### Using `build_dataset` for the Class

If you don't know the exact class name, use `build_dataset` to get the dataset object, then call `report()` on its class:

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

### Passing `judge_name` for MCQ Datasets

MCQ dataset artifacts include the judge name in filenames. Pass the correct judge name to `report()`:

```python
# If an LLM judge was used (default for MCQ datasets):
result = MMMUDataset.report('Seed2.0-Lite', 'MMMU_DEV_VAL', root='examples', judge_name='chatgpt-0125')

# If exact matching was used:
result = MMMUDataset.report('Seed2.0-Lite', 'MMMU_DEV_VAL', root='examples', judge_name='EM')
```

If omitted, `report()` defaults to `DEFAULT_JUDGE` (which is `chatgpt-0125` for MCQ datasets).

**Tip**: Check the output directory to see which judge was actually used -- the judge name is part of the filename.

## Step 4: Separate Inference and Evaluation

You can split inference and evaluation into two steps:

```bash
# Step A: inference only
python run.py --model Seed2.0-Lite --data MMMU_DEV_VAL --work-dir examples --mode infer

# Step B: evaluation only (reads existing predictions)
python run.py --model Seed2.0-Lite --data MMMU_DEV_VAL --work-dir examples --mode eval --reuse
```

This is useful when:
- You want to inspect predictions before evaluation
- You need to re-evaluate with a different judge (`--judge`)
- Inference succeeded but evaluation failed (e.g., judge API was down)

You can also evaluate a single prediction file directly with `vlmutil`:

```bash
vlmutil eval examples/Seed2.0-Lite/Seed2.0-Lite_MMMU_DEV_VAL.tsv
```

## Step 5: Multi-GPU and Config File

### Multi-GPU Parallelism

For open-source models that run locally, use `torchrun`:

```bash
torchrun --nproc-per-node=4 run.py --data MMMU_DEV_VAL --model InternVL3-8B --work-dir examples
```

### Config File for Complex Evaluations

When evaluating multiple models x datasets with custom settings, use `--config`:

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

Models already registered in `supported_VLM` can use `{}` as their value. See [ConfigSystem](/docs/en/ConfigSystem.md) for details.

## Environment Variables Reference

| Variable | Purpose |
| --- | --- |
| `LMUData` | Dataset download/cache root (default: `~/LMUData`) |
| `MMEVAL_ROOT` | Default output root when `--work-dir` is not specified |
| `PRED_FORMAT` | Prediction file format: `tsv` (default), `xlsx`, or `json` |
| `EVAL_FORMAT` | Evaluation result format: `csv` (default) or `json` |
| `EVAL_PROXY` | HTTP proxy for the evaluation (judge) phase |
| `SKIP_ERR=1` | Skip and record inference errors instead of aborting |

## Summary

The complete workflow is:

```
1. Run evaluation     ->  python run.py --model ... --data ... --work-dir examples
2. Read results       ->  DatasetClass.report(model_name, dataset_name, root='examples')
```

The `report()` interface is the recommended way to programmatically read evaluation results. It is a classmethod on the dataset class, works purely from output files, and provides a consistent dict output across all dataset types.
