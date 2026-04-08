# Copyright VLMEvalKit eval result browser utilities
"""
Flask-based evaluation result browser: paginated table with inline image
carousel (images mapped from original dataset via ``index`` field),
category / substring filtering, and result file auto-detection.

Run from repo root::

    pip install flask pillow
    python scripts/eval_result_browser.py
    # optional: --root /path/to/results  (default root when omitted: ~/mmeval)
"""

from __future__ import annotations

import base64
import html as html_mod
import json
import math
import os
import os.path as osp
import traceback
import warnings
from io import BytesIO
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from vlmeval.dataset import build_dataset, DATASET_CLASSES, SUPPORTED_DATASETS
from vlmeval.smp import load as smp_load
from vlmeval.smp.misc import toliststr
from vlmeval.smp.vlm import decode_base64_to_image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TABLE_THUMB_MAX_SIDE = 260
DETAIL_IMG_MAX_SIDE = 560
FULL_RES_MAX_SIDE = 1600
CATEGORY_COL_KEYWORDS = {
    "category", "type", "split", "topic", "subject",
    "domain", "task", "subset", "skill", "source", "tag",
}
MAX_CATEGORY_UNIQUE = 32
MAX_CATEGORY_LENGTH = 64

_RESULT_PRIORITY_COLUMNS = [
    "prediction", "response", "res",
    "answer",
    "score", "match", "log", "hit",
    "question",
    "choices",
    "a", "b", "c", "d", "e", "f",
    "category", "l2-category", "l2_category", "sub_category",
    "type", "split", "topic", "subject", "domain", "task",
    "hint", "context",
]

# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def _safe_isna(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (list, np.ndarray)):
        return False
    try:
        return bool(pd.isna(val))
    except (ValueError, TypeError):
        return False


def _image_parts_from_row(row: pd.Series) -> list[str]:
    if "image" not in row.index:
        return []
    v = row["image"]
    if _safe_isna(v):
        return []
    if isinstance(v, str) and not v.strip():
        return []
    try:
        return toliststr(v)
    except (NotImplementedError, IndexError):
        if isinstance(v, list):
            return [str(x) for x in v]
        return [str(v)]


def _path_parts_from_row(row: pd.Series) -> list[str]:
    if "image_path" not in row.index:
        return []
    v = row["image_path"]
    if _safe_isna(v):
        return []
    if isinstance(v, str) and not v.strip():
        return []
    try:
        return toliststr(v)
    except (NotImplementedError, IndexError):
        if isinstance(v, list):
            return [str(x) for x in v]
        return [str(v)]


def _resolve_img_root(dataset: Any) -> str:
    return getattr(dataset, "img_root", "") or ""


def _get_image_parts(orig_row, orig_dataset):
    parts = _image_parts_from_row(orig_row)
    if not parts:
        parts = _path_parts_from_row(orig_row)
    return parts


def _load_one_image(raw: str, img_root: str, thumb: int) -> Image.Image | None:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = str(raw).strip()
    if not s:
        return None
    if s.startswith("data:image") and "base64," in s:
        s = s.split("base64,", 1)[1]
    if len(s) < 4096:
        for p in (s, osp.join(img_root, s) if img_root else s):
            if p and osp.isfile(p):
                try:
                    im = Image.open(p).convert("RGB")
                    if thumb > 0:
                        im = im.copy()
                        im.thumbnail((thumb, thumb))
                    return im
                except OSError:
                    pass
    im = decode_base64_to_image(s, target_size=thumb if thumb > 0 else -1)
    return im


def _pil_to_jpeg_data_uri(im: Image.Image, max_side: int = DETAIL_IMG_MAX_SIDE) -> str | None:
    try:
        if im.mode != "RGB":
            im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            im = im.copy()
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=88, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except OSError:
        return None


def _cell_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    if isinstance(val, (list, np.ndarray)):
        val = str(val)
    return str(val).replace("\r\n", "\n").replace("\r", "\n")


def _row_thumb_uris_from_orig(orig_row: pd.Series, orig_dataset: Any) -> list[str]:
    img_root = _resolve_img_root(orig_dataset)
    parts = _get_image_parts(orig_row, orig_dataset)
    uris: list[str] = []
    for p in parts:
        im = _load_one_image(str(p).strip(), img_root, thumb=TABLE_THUMB_MAX_SIDE)
        if im is None:
            continue
        uri = _pil_to_jpeg_data_uri(im, max_side=TABLE_THUMB_MAX_SIDE)
        if uri:
            uris.append(uri)
    return uris


def _row_images_html_from_orig(orig_row: pd.Series, orig_dataset: Any) -> str:
    img_root = _resolve_img_root(orig_dataset)
    parts = _get_image_parts(orig_row, orig_dataset)
    if not parts:
        return '<p class="muted">（原始数据集中未找到图片）</p>'
    chunks: list[str] = ['<div class="img-strip">']
    for p in parts:
        im = _load_one_image(str(p).strip(), img_root, thumb=0)
        if im is None:
            hint = html_mod.escape(str(p)[:80])
            chunks.append(f'<span class="img-miss">{hint} (无法加载)</span>')
            continue
        uri = _pil_to_jpeg_data_uri(im, max_side=DETAIL_IMG_MAX_SIDE)
        if not uri:
            chunks.append('<span class="img-miss">（编码失败）</span>')
            continue
        esc = html_mod.escape(uri, quote=True)
        chunks.append(
            f'<a href="{esc}" target="_blank" title="新标签查看大图">'
            f'<img src="{esc}" class="sample-img" /></a>'
        )
    chunks.append("</div>")
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# Scanning / file discovery utilities
# ---------------------------------------------------------------------------


def _find_dataset_class(dataset_name: str):
    for cls in DATASET_CLASSES:
        if dataset_name in cls.supported_datasets():
            return cls
    return None


def _scan_models(root: str) -> list[str]:
    if not osp.isdir(root):
        return []
    return sorted([
        d for d in os.listdir(root)
        if osp.isdir(osp.join(root, d)) and not d.startswith('.')
    ])


def _scan_datasets(root: str, model_name: str) -> list[str]:
    model_dir = osp.join(root, model_name)
    if not osp.isdir(model_dir):
        return []
    prefix = model_name + '_'
    datasets: set[str] = set()
    sorted_ds = sorted(SUPPORTED_DATASETS, key=len, reverse=True)
    for f in os.listdir(model_dir):
        if not f.startswith(prefix):
            continue
        rest = f[len(prefix):]
        for ds in sorted_ds:
            if rest.startswith(ds) and (
                len(rest) == len(ds)
                or rest[len(ds)] in ('.', '_')
            ):
                datasets.add(ds)
                break
    return sorted(datasets)


def _find_result_files(root: str, model_name: str, dataset_name: str) -> dict[str, Any]:
    model_dir = osp.join(root, model_name)
    if not osp.isdir(model_dir):
        return {}

    prefix = f"{model_name}_{dataset_name}"
    pred_basename = f"{prefix}.tsv"

    pred_path = osp.join(model_dir, pred_basename)
    result: dict[str, Any] = {}
    if osp.isfile(pred_path):
        result['pred'] = pred_path

    tsv_files: list[str] = []
    rating_files: list[str] = []
    for f in sorted(os.listdir(model_dir)):
        if not f.startswith(prefix):
            continue
        full = osp.join(model_dir, f)
        if not osp.isfile(full):
            continue
        if f == pred_basename:
            continue
        if f.endswith('.tsv'):
            tsv_files.append(full)
        elif f.endswith(('.csv', '.json')):
            rating_files.append(full)

    if tsv_files:
        result['judge'] = tsv_files[0]
        result['judge_files'] = tsv_files

    if rating_files:
        result['rating_files'] = rating_files

    return result


# ---------------------------------------------------------------------------
# Rating file rendering
# ---------------------------------------------------------------------------


def _fmt_number(val: Any) -> str:
    if isinstance(val, float):
        if val == 0:
            return "0"
        if abs(val) >= 100:
            return f"{val:.2f}"
        return f"{val:.4f}".rstrip('0').rstrip('.')
    return str(val)


def _render_json_value_html(data: Any, depth: int = 0) -> str:
    if isinstance(data, dict):
        rows: list[str] = []
        for k, v in data.items():
            key_esc = html_mod.escape(str(k))
            if isinstance(v, dict):
                rows.append(
                    f'<tr><td class="json-group" colspan="2">{key_esc}</td></tr>'
                    f'<tr><td class="json-nested" colspan="2">'
                    f'{_render_json_value_html(v, depth + 1)}</td></tr>'
                )
            elif isinstance(v, list):
                rows.append(
                    f'<tr><td class="json-group" colspan="2">{key_esc}</td></tr>'
                    f'<tr><td class="json-nested" colspan="2">'
                    f'{_render_json_value_html(v, depth + 1)}</td></tr>'
                )
            else:
                rows.append(
                    f'<tr><td class="json-key">{key_esc}</td>'
                    f'<td class="json-val">{html_mod.escape(_fmt_number(v))}</td></tr>'
                )
        return f'<table class="rating-table json-table">{"".join(rows)}</table>'
    elif isinstance(data, list):
        if data and isinstance(data[0], dict):
            cols = list(data[0].keys())
            hdr = "".join(f"<th>{html_mod.escape(str(c))}</th>" for c in cols)
            rows_html = ""
            for item in data:
                cells = "".join(
                    f"<td>{html_mod.escape(_fmt_number(item.get(c, '')))}</td>"
                    for c in cols
                )
                rows_html += f"<tr>{cells}</tr>"
            return (
                f'<table class="rating-table"><thead><tr>{hdr}</tr></thead>'
                f'<tbody>{rows_html}</tbody></table>'
            )
        items = "".join(f"<li>{html_mod.escape(_fmt_number(x))}</li>" for x in data)
        return f'<ul class="json-list">{items}</ul>'
    return html_mod.escape(str(data))


def _render_rating_html(rating_files: list[str]) -> str:
    if not rating_files:
        return ""
    chunks: list[str] = []
    for fpath in rating_files:
        fname = osp.basename(fpath)
        chunks.append('<div class="rating-file">')
        chunks.append(f'<h4 title="{html_mod.escape(fname)}">{html_mod.escape(fname)}</h4>')

        if fpath.endswith('.csv'):
            try:
                df = pd.read_csv(fpath)
                chunks.append('<div class="rating-table-wrap">')
                chunks.append('<table class="rating-table"><thead><tr>')
                for col in df.columns:
                    chunks.append(f'<th>{html_mod.escape(str(col))}</th>')
                chunks.append('</tr></thead><tbody>')
                for _, row in df.iterrows():
                    chunks.append('<tr>')
                    for col in df.columns:
                        val = row[col]
                        chunks.append(f'<td>{html_mod.escape(_fmt_number(val))}</td>')
                    chunks.append('</tr>')
                chunks.append('</tbody></table></div>')
            except Exception as e:
                chunks.append(f'<p class="error">加载失败：{html_mod.escape(str(e))}</p>')

        elif fpath.endswith('.json'):
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                chunks.append('<div class="rating-table-wrap">')
                chunks.append(_render_json_value_html(data))
                chunks.append('</div>')
            except Exception as e:
                chunks.append(f'<p class="error">加载失败：{html_mod.escape(str(e))}</p>')

        chunks.append('</div>')
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# Category detection & filtering
# ---------------------------------------------------------------------------


def _detect_category_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for col in df.columns:
        if col in ("image", "image_path"):
            continue
        col_lower = col.lower().replace("-", "_").replace(" ", "_")
        name_match = any(kw in col_lower for kw in CATEGORY_COL_KEYWORDS)
        try:
            nunique = df[col].nunique(dropna=True)
        except TypeError:
            continue
        if nunique < 1 or nunique > MAX_CATEGORY_UNIQUE:
            if not name_match or nunique > MAX_CATEGORY_UNIQUE:
                continue
        vals = df[col].dropna().unique()
        str_vals = sorted(set(str(v) for v in vals if str(v).strip()))
        if not str_vals or len(str_vals) > MAX_CATEGORY_UNIQUE:
            continue
        max_len = max((len(s) for s in str_vals), default=0)
        if max_len > MAX_CATEGORY_LENGTH and not name_match:
            continue
        result[col] = str_vals
    return result


def _apply_filters(
    df: pd.DataFrame,
    indices: np.ndarray,
    cat_filters: dict[str, str],
    search_col: str,
    search_str: str,
) -> np.ndarray:
    mask = pd.Series(True, index=df.index)
    for col, val in cat_filters.items():
        if col not in df.columns:
            continue
        col_str = df[col].apply(lambda x: str(x) if not _safe_isna(x) else "")
        mask &= col_str == val
    if search_col and search_str and search_col in df.columns:
        col_str = df[search_col].apply(lambda x: str(x) if not _safe_isna(x) else "")
        mask &= col_str.str.contains(search_str, case=False, na=False, regex=False)
    return np.array([i for i in indices if mask.iloc[i]], dtype=int)


# ---------------------------------------------------------------------------
# Column ordering for eval results
# ---------------------------------------------------------------------------


def _order_columns(base_cols: list[str]) -> list[str]:
    lower_map = {c.lower(): c for c in base_cols}
    ordered: list[str] = []
    seen: set[str] = set()
    for pat in _RESULT_PRIORITY_COLUMNS:
        if pat in lower_map and lower_map[pat] not in seen:
            ordered.append(lower_map[pat])
            seen.add(lower_map[pat])
    for c in base_cols:
        if c not in seen:
            ordered.append(c)
    return ordered


# ---------------------------------------------------------------------------
# Page data builder
# ---------------------------------------------------------------------------


def _page_data(state: dict, filtered_order: np.ndarray, page: int, page_size: int) -> dict:
    df = state['result_df']
    orig_dataset = state.get('orig_dataset')
    orig_data_map = state.get('orig_data_map', {})

    n = len(filtered_order)
    n_pages = max(1, math.ceil(n / page_size)) if n > 0 else 1
    page = max(0, min(page, n_pages - 1))
    start = page * page_size
    end = min(start + page_size, n)
    slice_idx = [int(filtered_order[i]) for i in range(start, end)]

    hide = {"image", "image_path"}
    idx_col = "index" if "index" in df.columns else None
    if idx_col:
        hide.add(idx_col)
    base_cols = _order_columns([c for c in df.columns if c not in hide])
    columns = ["index", "图片"] + base_cols

    rows = []
    for gidx in slice_idx:
        row = df.iloc[gidx]
        raw_idx = row[idx_col] if idx_col else gidx
        try:
            idx_val = int(raw_idx)
        except (ValueError, TypeError):
            idx_val = str(raw_idx)

        uris: list[str] = []
        if orig_dataset is not None:
            orig_iloc = orig_data_map.get(str(raw_idx))
            if orig_iloc is not None:
                orig_row = orig_dataset.data.iloc[orig_iloc]
                uris = _row_thumb_uris_from_orig(orig_row, orig_dataset)

        rec: dict[str, Any] = {
            "index": idx_val,
            "_gidx": gidx,
            "_images": uris,
        }
        for c in base_cols:
            rec[c] = _cell_text(row.get(c))
        rows.append(rec)

    return {
        "columns": columns,
        "rows": rows,
        "slice_idx": slice_idx,
        "page": page,
        "n_pages": n_pages,
        "total": n,
        "total_unfiltered": len(df),
        "page_size": page_size,
    }


# ---------------------------------------------------------------------------
# Flask app / blueprint (for standalone or hub with url_prefix)
# ---------------------------------------------------------------------------

from flask import Blueprint, Flask, Response, jsonify, request

eval_result_browser_bp = Blueprint("eval_result_browser", __name__)

_eval_browser_state: dict[str, Any] = {}


def _erb_get_filters_from_args(args):
    cat_filters: dict[str, str] = {}
    cat_json = args.get("cat_filters", "")
    if cat_json:
        try:
            cat_filters = json.loads(cat_json)
        except (json.JSONDecodeError, TypeError):
            pass
    search_col = args.get("search_col", "")
    search_str = args.get("search_str", "")
    return cat_filters, search_col, search_str


def _erb_compute_filtered(state, cat_filters, search_col, search_str):
    df = state["result_df"]
    order = state["order"]
    return _apply_filters(df, order, cat_filters, search_col, search_str)


@eval_result_browser_bp.route("/")
def eval_result_index():
    api_root = getattr(eval_result_browser_bp, "_api_root", "")
    html = INDEX_HTML.replace("__DEFAULT_ROOT__", html_mod.escape(_eval_browser_state.get("root", "")))
    html = html.replace("__API_ROOT__", json.dumps(api_root))
    return Response(html, content_type="text/html; charset=utf-8")


@eval_result_browser_bp.route("/api/scan_root", methods=["POST"])
def api_scan_root():
    body = request.get_json(force=True)
    root = (body.get("root") or "").strip()
    if not root:
        return jsonify(ok=False, error="请输入评测结果根目录路径。")
    root = osp.abspath(osp.expanduser(root))
    if not osp.isdir(root):
        return jsonify(ok=False, error=f"目录不存在：{root}")
    _eval_browser_state["root"] = root
    models = _scan_models(root)
    if not models:
        return jsonify(ok=False, error=f"目录下无模型子文件夹：{root}")
    return jsonify(ok=True, root=root, models=models)


@eval_result_browser_bp.route("/api/scan_model", methods=["POST"])
def api_scan_model():
    body = request.get_json(force=True)
    model = (body.get("model") or "").strip()
    root = _eval_browser_state.get("root", "")
    if not root or not model:
        return jsonify(ok=False, error="请先设置根目录并选择模型。")
    datasets = _scan_datasets(root, model)
    return jsonify(ok=True, datasets=datasets)


@eval_result_browser_bp.route("/api/load", methods=["POST"])
def api_load():
    body = request.get_json(force=True)
    root = _eval_browser_state.get("root", "")
    model = (body.get("model") or "").strip()
    dataset = (body.get("dataset") or "").strip()
    if not root or not model or not dataset:
        return jsonify(ok=False, error="请填写根目录、模型名、数据集名。")

    model_dir = osp.join(root, model)
    if not osp.isdir(model_dir):
        return jsonify(ok=False, error=f"模型目录不存在：{model_dir}")

    found = _find_result_files(root, model, dataset)
    if found.get("judge"):
        result_path = found["judge"]
    elif found.get("pred"):
        result_path = found["pred"]
    else:
        return jsonify(ok=False, error=f"未在 {model_dir} 中找到 {model}_{dataset} 相关结果文件。")

    if not osp.isfile(result_path):
        return jsonify(ok=False, error=f"文件不存在：{result_path}")

    try:
        result_df = smp_load(result_path)
        if not isinstance(result_df, pd.DataFrame):
            return jsonify(ok=False, error="文件加载结果不是 DataFrame。")
    except Exception:
        return jsonify(ok=False, error=f"加载文件失败：\n{traceback.format_exc()}")

    rating_html = ""
    rating_files = found.get("rating_files", [])
    if rating_files:
        try:
            rating_html = _render_rating_html(rating_files)
        except Exception:
            rating_html = '<p class="error">评分文件渲染失败</p>'

    orig_dataset = None
    orig_data_map: dict[str, int] = {}
    warn_txt = ""
    try:
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            orig_dataset = build_dataset(dataset)
        if wrec:
            warn_txt = "\n".join(str(w.message) for w in wrec[:5])
    except Exception as e:
        warn_txt = f"构建原始数据集失败（图片不可用）：{e}"

    if orig_dataset is not None:
        for i in range(len(orig_dataset.data)):
            idx_val = str(orig_dataset.data.iloc[i].get("index", i))
            orig_data_map[idx_val] = i

    if "index" in result_df.columns:
        result_df["index"] = [str(x) for x in result_df["index"]]

    n = len(result_df)
    page_size = int(body.get("page_size", 10))
    order_mode = body.get("order", "sequential")
    order = np.random.permutation(n) if order_mode == "shuffle" else np.arange(n)

    _eval_browser_state.update(
        model_name=model,
        dataset_name=dataset,
        result_file=result_path,
        result_df=result_df,
        orig_dataset=orig_dataset,
        orig_data_map=orig_data_map,
        order=order,
        page_size=page_size,
    )

    cat_cols = _detect_category_columns(result_df)
    all_cols = [c for c in result_df.columns if c not in ("image", "image_path")]

    file_type = "judge" if found.get("judge") else "pred"
    pd_info = _page_data(_eval_browser_state, order, 0, page_size)
    pd_info.update(
        ok=True,
        model=model,
        dataset=dataset,
        file=osp.basename(result_path),
        file_type=file_type,
        warn=warn_txt or None,
        has_images=orig_dataset is not None,
        category_columns=cat_cols,
        all_columns=all_cols,
        rating_html=rating_html,
    )
    return jsonify(pd_info)


@eval_result_browser_bp.route("/api/page", methods=["GET"])
def api_page():
    if "result_df" not in _eval_browser_state:
        return jsonify(ok=False, error="尚未加载评测结果。")
    page = int(request.args.get("page", 0))
    page_size = int(request.args.get("page_size", _eval_browser_state.get("page_size", 10)))
    order_mode = request.args.get("order")
    n = len(_eval_browser_state["result_df"])
    if order_mode == "shuffle":
        _eval_browser_state["order"] = np.random.permutation(n)
    elif order_mode == "sequential":
        _eval_browser_state["order"] = np.arange(n)
    _eval_browser_state["page_size"] = page_size

    cat_filters, search_col, search_str = _erb_get_filters_from_args(request.args)
    filtered = _erb_compute_filtered(_eval_browser_state, cat_filters, search_col, search_str)

    pd_info = _page_data(_eval_browser_state, filtered, page, page_size)
    pd_info.update(
        ok=True,
        model=_eval_browser_state.get("model_name", ""),
        dataset=_eval_browser_state.get("dataset_name", ""),
    )
    return jsonify(pd_info)


@eval_result_browser_bp.route("/api/row/<int:gidx>")
def api_row(gidx: int):
    if "result_df" not in _eval_browser_state:
        return jsonify(ok=False, error="尚未加载评测结果。")
    df = _eval_browser_state["result_df"]
    if gidx < 0 or gidx >= len(df):
        return jsonify(ok=False, error="行号越界。")

    row = df.iloc[gidx]
    raw_idx = str(row.get("index", gidx))

    images_html = '<p class="muted">（无原始数据集，图片不可用）</p>'
    orig_dataset = _eval_browser_state.get("orig_dataset")
    orig_data_map = _eval_browser_state.get("orig_data_map", {})
    if orig_dataset is not None:
        orig_iloc = orig_data_map.get(raw_idx)
        if orig_iloc is not None:
            orig_row = orig_dataset.data.iloc[orig_iloc]
            images_html = _row_images_html_from_orig(orig_row, orig_dataset)
        else:
            images_html = (
                f'<p class="muted">'
                f'（原始数据集中未找到 index={html_mod.escape(raw_idx)} 的行）</p>'
            )

    detail_chunks: list[str] = []
    for col in df.columns:
        if col in ("image", "image_path"):
            continue
        val = _cell_text(row.get(col))
        if not val:
            continue
        label = html_mod.escape(col)
        content = html_mod.escape(val).replace("\n", "<br/>\n")
        detail_chunks.append(
            f'<div class="detail-field">'
            f'<span class="detail-label">{label}</span>'
            f'<div class="detail-value">{content}</div>'
            f'</div>'
        )
    detail_html = "\n".join(detail_chunks) if detail_chunks else '<p class="muted">（空行）</p>'

    return jsonify(ok=True, gidx=gidx, images_html=images_html, detail_html=detail_html)


@eval_result_browser_bp.route("/api/full_image")
def api_full_image():
    """Return a high-resolution version of a specific image for lightbox."""
    gidx = int(request.args.get("gidx", -1))
    img_idx = int(request.args.get("idx", 0))

    orig_dataset = _eval_browser_state.get("orig_dataset")
    orig_data_map = _eval_browser_state.get("orig_data_map", {})
    result_df = _eval_browser_state.get("result_df")

    if orig_dataset is None or result_df is None:
        return jsonify(ok=False)
    if gidx < 0 or gidx >= len(result_df):
        return jsonify(ok=False)

    row = result_df.iloc[gidx]
    raw_idx = str(row.get("index", gidx))
    orig_iloc = orig_data_map.get(raw_idx)
    if orig_iloc is None:
        return jsonify(ok=False)

    orig_row = orig_dataset.data.iloc[orig_iloc]
    img_root = _resolve_img_root(orig_dataset)
    parts = _get_image_parts(orig_row, orig_dataset)

    if img_idx >= len(parts):
        return jsonify(ok=False)

    im = _load_one_image(str(parts[img_idx]).strip(), img_root, thumb=0)
    if im is None:
        return jsonify(ok=False)

    uri = _pil_to_jpeg_data_uri(im, max_side=FULL_RES_MAX_SIDE)
    if not uri:
        return jsonify(ok=False)

    return jsonify(ok=True, uri=uri)


def default_eval_results_root() -> str:
    """``$HOME/mmeval`` (expanded)."""
    return osp.abspath(osp.expanduser("~/mmeval"))


def register_eval_result_browser(
    app: Flask,
    url_prefix: str = "",
    *,
    default_root: str = "",
) -> None:
    """Mount the eval result browser blueprint.

    If *default_root* is empty, the root is ``~/mmeval`` (``$HOME/mmeval``).
    """
    eval_result_browser_bp._api_root = url_prefix.rstrip("/") if url_prefix else ""
    if default_root:
        _eval_browser_state["root"] = osp.abspath(osp.expanduser(default_root))
    else:
        _eval_browser_state["root"] = default_eval_results_root()
    if url_prefix:
        app.register_blueprint(eval_result_browser_bp, url_prefix=url_prefix)
    else:
        app.register_blueprint(eval_result_browser_bp)


def create_app(default_root: str = "", url_prefix: str = ""):
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    register_eval_result_browser(app, url_prefix, default_root=default_root)
    return app


# ---------------------------------------------------------------------------
# Full HTML page
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VLMEvalKit · 评测结果浏览器</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet" />
<style>
*,*::before,*::after{box-sizing:border-box}
:root{
  --bg:#f8fafc;--card:#fff;--border:#e2e8f0;--text:#1e293b;
  --muted:#64748b;--primary:#0f8ecf;--primary-hover:#0c719f;
  --accent:#059669;--accent-hover:#047857;
  --radius:10px;--shadow:0 1px 6px rgba(0,0,0,.06);
}
body{margin:0;font-family:'IBM Plex Sans',system-ui,sans-serif;background:var(--bg);color:var(--text);line-height:1.5}
code,pre{font-family:'IBM Plex Mono',monospace}
h1{font-size:1.75rem;font-weight:700;margin:0 0 .25rem}
.sub{color:var(--muted);font-size:.92rem;margin-bottom:1.25rem}
.container{max-width:1600px;margin:0 auto;padding:1.5rem 2rem 3rem}
/* Controls */
.ctrl-section{margin-bottom:.6rem;padding:.65rem .9rem;border:1px solid var(--border);border-radius:var(--radius);background:var(--card)}
.ctrl-section h3{margin:0 0 .5rem;font-size:.88rem;font-weight:600;color:var(--primary);text-transform:uppercase;letter-spacing:.04em}
.ctrl-row{display:flex;flex-wrap:wrap;gap:.75rem;align-items:flex-end}
.ctrl-row label{font-size:.82rem;font-weight:500;display:flex;flex-direction:column;gap:.2rem}
.ctrl-row input[type=text],.ctrl-row input[type=number]{padding:.42rem .6rem;border:1px solid var(--border);border-radius:6px;font-size:.88rem}
.ctrl-row input[type=number]{width:68px}
.ctrl-row select{padding:.38rem .5rem;border:1px solid var(--border);border-radius:6px;font-size:.84rem;max-width:320px}
.ctrl-row-full{display:flex;gap:.75rem;align-items:flex-end}
.ctrl-row-full label{font-size:.82rem;font-weight:500;display:flex;flex-direction:column;gap:.2rem;flex:1;min-width:0}
.ctrl-row-full input[type=text]{width:100%;padding:.42rem .6rem;border:1px solid var(--border);border-radius:6px;font-size:.88rem}
.btn{padding:.44rem 1rem;border:none;border-radius:6px;font-size:.84rem;font-weight:600;cursor:pointer;transition:background .15s;flex-shrink:0}
.btn-sm{padding:.3rem .65rem;font-size:.78rem}
.btn-primary{background:var(--primary);color:#fff}.btn-primary:hover{background:var(--primary-hover)}
.btn-accent{background:var(--accent);color:#fff}.btn-accent:hover{background:var(--accent-hover)}
.btn-outline{background:var(--card);border:1px solid var(--border);color:var(--text)}.btn-outline:hover{background:#f1f5f9}
.btn:disabled{opacity:.45;cursor:default}
.status{margin:.5rem 0;font-size:.88rem;color:var(--muted)}.status b{color:var(--text)}
.error{color:#dc2626;font-weight:500}
/* Two-column layout */
.content-layout{display:flex;gap:1rem;align-items:flex-start}
.content-main{flex:1;min-width:0}
.content-sidebar{width:380px;flex-shrink:0;position:sticky;top:1rem;max-height:calc(100vh - 2rem);overflow-y:auto}
/* Rating panel */
.rating-panel{border:1px solid var(--border);border-radius:var(--radius);background:var(--card);box-shadow:var(--shadow);padding:.65rem .9rem}
.rating-panel h3{margin:0 0 .5rem;font-size:.88rem;font-weight:600;color:var(--accent);text-transform:uppercase;letter-spacing:.04em}
.rating-file{margin-bottom:.8rem}
.rating-file:last-child{margin-bottom:0}
.rating-file h4{font-size:.78rem;font-weight:600;color:var(--muted);margin:0 0 .3rem;word-break:break-all;white-space:normal}
.rating-table-wrap{overflow-x:auto;max-width:100%}
.rating-table{border-collapse:collapse;font-size:.78rem;width:100%}
.rating-table th{background:#f1f5f9;padding:.3rem .45rem;text-align:left;border:1px solid var(--border);font-weight:600;font-size:.72rem;color:var(--muted);white-space:nowrap}
.rating-table td{padding:.25rem .45rem;border:1px solid var(--border);white-space:nowrap}
.rating-table .json-group{font-weight:600;color:var(--primary);padding:.35rem .45rem;background:#f8fafc;border:1px solid var(--border)}
.rating-table .json-nested{padding:0 0 0 .5rem;border:none}
.rating-table .json-key{font-weight:500;color:var(--text);min-width:80px}
.rating-table .json-val{color:var(--muted);font-family:'IBM Plex Mono',monospace;font-size:.76rem}
.json-list{margin:.2rem 0;padding-left:1.2rem;font-size:.78rem;color:var(--muted)}
/* File tag */
.file-tag{display:inline-block;font-size:.68rem;padding:.08rem .35rem;border-radius:3px;font-weight:600;margin-left:.3rem;vertical-align:middle}
.file-tag.pred{background:#dbeafe;color:#1d4ed8}
.file-tag.judge{background:#fef3c7;color:#92400e}
/* Filter bar */
.filter-bar{margin-bottom:.75rem;padding:.6rem .8rem;border:1px solid var(--border);border-radius:var(--radius);background:var(--card)}
.filter-bar label{font-size:.8rem;font-weight:500;display:inline-flex;flex-direction:column;gap:.2rem}
.filter-bar select,.filter-bar input{font-size:.82rem;padding:.3rem .45rem;border:1px solid var(--border);border-radius:5px}
.filter-row{display:flex;flex-wrap:wrap;gap:.6rem;align-items:flex-end}
.filter-divider{border:none;border-top:1px solid var(--border);margin:.5rem 0}
/* Pager */
.pager{display:flex;gap:.5rem;margin:.5rem 0;align-items:center;flex-wrap:wrap}
.pager input[type=number]{width:60px;padding:.3rem .4rem;border:1px solid var(--border);border-radius:5px;font-size:.82rem;text-align:center}
/* Table */
.table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:var(--radius);background:var(--card);box-shadow:var(--shadow);margin-bottom:1rem}
table.data-table{width:max-content;min-width:100%;border-collapse:collapse;font-size:.85rem}
table.data-table thead{position:sticky;top:0;z-index:2}
table.data-table th{background:#f1f5f9;text-align:left;padding:.55rem .7rem;white-space:nowrap;border-bottom:2px solid var(--border);font-weight:600;font-size:.8rem;color:var(--muted);text-transform:uppercase;letter-spacing:.03em}
table.data-table td{padding:.45rem .7rem;border-bottom:1px solid var(--border);vertical-align:top;max-width:480px}
table.data-table td .cell{white-space:pre-wrap;word-break:break-word;max-height:7.5em;overflow-y:auto;display:block}
table.data-table td.img-cell{padding:.35rem .5rem;vertical-align:middle;white-space:nowrap;max-width:none}
table.data-table tr:hover td{background:#f8fafc}
table.data-table tr.selected td{background:#dbeafe !important}
table.data-table tr{cursor:pointer}
.carousel{display:inline-flex;align-items:center;gap:4px;position:relative}
.carousel img{max-height:200px;max-width:260px;border-radius:8px;border:1px solid var(--border);display:block;cursor:pointer;object-fit:contain;transition:box-shadow .15s}
.carousel img:hover{box-shadow:0 3px 14px rgba(0,0,0,.14)}
.carousel .c-btn{width:22px;height:22px;border-radius:50%;border:1px solid var(--border);background:var(--card);display:flex;align-items:center;justify-content:center;cursor:pointer;font-size:12px;font-weight:700;color:var(--muted);flex-shrink:0;user-select:none;line-height:1}
.carousel .c-btn:hover{background:#f1f5f9;color:var(--text)}
.carousel .c-counter{font-size:.72rem;color:var(--muted);position:absolute;bottom:-14px;left:50%;transform:translateX(-50%);white-space:nowrap}
.no-img{color:var(--muted);font-size:.8rem;font-style:italic}
/* Row detail */
.row-detail-panel{padding:.75rem 1rem;border:1px solid var(--border);border-radius:var(--radius);background:var(--card);box-shadow:var(--shadow);margin-bottom:1rem}
.row-detail-panel h2{font-size:1rem;font-weight:600;margin:0 0 .5rem}
.img-strip{display:flex;flex-wrap:wrap;gap:.6rem;align-items:center}
.sample-img{max-height:200px;max-width:360px;border-radius:8px;border:1px solid var(--border);cursor:pointer;box-shadow:var(--shadow)}
.sample-img:hover{box-shadow:0 3px 16px rgba(0,0,0,.12)}
.img-miss{font-size:.82rem;color:var(--muted);word-break:break-all;max-width:14rem}
.detail-field{margin-bottom:.6rem;padding:.5rem .7rem;border:1px solid var(--border);border-radius:8px;background:#fafbfc}
.detail-label{display:block;font-size:.76rem;font-weight:600;color:var(--primary);text-transform:uppercase;letter-spacing:.04em;margin-bottom:.2rem}
.detail-value{font-size:.92rem;line-height:1.6;word-break:break-word;white-space:pre-wrap}
.muted{color:var(--muted);font-size:.9rem}
/* Lightbox */
.lightbox{display:none;position:fixed;top:0;left:0;right:0;bottom:0;z-index:9999;background:rgba(0,0,0,.75);justify-content:center;align-items:center;cursor:zoom-out}
.lightbox.active{display:flex}
.lightbox img{max-width:92vw;max-height:92vh;border-radius:8px;box-shadow:0 8px 40px rgba(0,0,0,.4);transition:opacity .2s}
.lightbox .lb-loading{position:absolute;bottom:1.5rem;left:50%;transform:translateX(-50%);color:rgba(255,255,255,.7);font-size:.82rem;font-weight:500;pointer-events:none}
.loading{display:none;position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(255,255,255,.6);z-index:999;justify-content:center;align-items:center}
.loading.active{display:flex}
.spinner{width:36px;height:36px;border:3px solid var(--border);border-top-color:var(--primary);border-radius:50%;animation:spin .6s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.tag{display:inline-block;font-size:.72rem;padding:.1rem .4rem;border-radius:4px;background:#e0f2fe;color:#0369a1;margin-left:.4rem;font-weight:500}
</style>
</head>
<body>
<div class="loading" id="loading"><div class="spinner"></div></div>
<div class="lightbox" id="lightbox" onclick="closeLightbox()">
  <img id="lb-img" src="" />
  <span class="lb-loading" id="lb-loading" style="display:none">加载高清图片…</span>
</div>

<div class="container">
  <h1>VLMEvalKit · 评测结果浏览器</h1>
  <p class="sub">分页浏览评测结果，自动关联原始数据集图片（点击查看原图）。支持按类别筛选、子串搜索。</p>

  <!-- Step 1: Root directory (full width, wide input) -->
  <div class="ctrl-section">
    <h3>1. 评测结果根目录</h3>
    <div class="ctrl-row-full">
      <label>根目录路径
        <input type="text" id="root-path" value="__DEFAULT_ROOT__" placeholder="例如 mmeval/ 或 /path/to/results" />
      </label>
      <button class="btn btn-primary" onclick="scanRoot()">扫描</button>
    </div>
  </div>

  <!-- Two-column layout: main + rating sidebar -->
  <div class="content-layout" id="content-layout">
    <div class="content-main">

      <!-- Step 2: Model & Dataset (no file selector) -->
      <div class="ctrl-section" id="model-section" style="display:none">
        <h3>2. 选择模型与数据集</h3>
        <div class="ctrl-row">
          <label>模型
            <select id="model-select"><option value="">-- 请先扫描根目录 --</option></select>
          </label>
          <label>数据集
            <select id="dataset-select"><option value="">-- 请先选择模型 --</option></select>
          </label>
          <label>每页条数
            <select id="page-size">
              <option value="10" selected>10</option>
              <option value="20">20</option>
              <option value="50">50</option>
            </select>
          </label>
          <label>浏览顺序
            <select id="order-mode">
              <option value="sequential" selected>顺序浏览</option>
              <option value="shuffle">随机打乱</option>
            </select>
          </label>
          <button class="btn btn-accent" onclick="loadResult()">加载</button>
          <button class="btn btn-outline" onclick="reshuffle()">刷新 / 重新打乱</button>
        </div>
      </div>

      <!-- Filter bar -->
      <div class="filter-bar" id="filter-bar" style="display:none">
        <div class="filter-row" id="cat-filters"></div>
        <hr class="filter-divider" id="filter-divider" style="display:none" />
        <div class="filter-row">
          <label>字段
            <select id="search-col"><option value="">—</option></select>
          </label>
          <label>包含
            <input type="text" id="search-str" placeholder="子串搜索…" style="min-width:140px" />
          </label>
          <button class="btn btn-sm btn-primary" onclick="applyFilters()">筛选</button>
          <button class="btn btn-sm btn-outline" onclick="clearFilters()">清除筛选</button>
        </div>
      </div>

      <div class="status" id="status">请先扫描根目录，选择模型和数据集后加载结果。</div>

      <!-- Pager -->
      <div class="pager" id="pager" style="display:none">
        <button class="btn btn-outline btn-sm" id="btn-first" onclick="gotoPage(0)">首页</button>
        <button class="btn btn-outline btn-sm" id="btn-prev" onclick="gotoPage(S.page-1)">上一页</button>
        <span class="status" id="page-info" style="margin:0 .3rem"></span>
        <button class="btn btn-outline btn-sm" id="btn-next" onclick="gotoPage(S.page+1)">下一页</button>
        <button class="btn btn-outline btn-sm" id="btn-last" onclick="gotoPage(S.n_pages-1)">末页</button>
        <span style="margin-left:.6rem;font-size:.82rem;color:var(--muted)">跳转到第</span>
        <input type="number" id="page-jump" min="1" value="1" />
        <span style="font-size:.82rem;color:var(--muted)">页</span>
        <button class="btn btn-outline btn-sm" onclick="jumpPage()">Go</button>
      </div>

      <div class="table-wrap" id="table-wrap" style="display:none">
        <table class="data-table" id="data-table"><thead id="thead"></thead><tbody id="tbody"></tbody></table>
      </div>

      <div id="row-images-panel" class="row-detail-panel" style="display:none">
        <h2>原始数据集图片</h2>
        <div id="row-images"></div>
      </div>

      <div id="detail-panel" class="row-detail-panel" style="display:none">
        <h2>评测结果详情</h2>
        <div id="detail-body"></div>
      </div>
    </div>

    <!-- Rating sidebar -->
    <div class="content-sidebar" id="rating-sidebar" style="display:none">
      <div class="rating-panel">
        <h3>评测得分</h3>
        <div id="rating-body"></div>
      </div>
    </div>
  </div>
</div>

<script>
const API_ROOT = __API_ROOT__;
const S={page:0,n_pages:0,total:0,totalUnfiltered:0,slice_idx:[],columns:[],selectedRow:-1,
         catCols:{},allCols:[]};
const $=id=>document.getElementById(id);
function showLoading(on){$('loading').classList.toggle('active',on)}
function setStatus(msg){$('status').innerHTML=msg}
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}

function closeLightbox(){$('lightbox').classList.remove('active');$('lb-loading').style.display='none'}

async function openFullImage(thumbSrc, gidx, imgIdx){
  const lb=$('lightbox'), img=$('lb-img'), hint=$('lb-loading');
  img.src=thumbSrc;
  lb.classList.add('active');
  hint.style.display='inline';
  try{
    const r=await fetch(API_ROOT+'/api/full_image?gidx='+gidx+'&idx='+imgIdx);
    const d=await r.json();
    if(d.ok && lb.classList.contains('active')){
      img.src=d.uri;
    }
  }catch(e){}
  hint.style.display='none';
}

async function api(path,opts){
  showLoading(true);
  const u=(path.startsWith('http')||path.startsWith('//'))?path:(API_ROOT+path);
  try{const r=await fetch(u,opts);return await r.json()}
  catch(e){return{ok:false,error:String(e)}}
  finally{showLoading(false)}
}

/* ---- Step 1: Scan root ---- */
async function scanRoot(){
  const root=$('root-path').value.trim();
  if(!root){setStatus('<span class="error">请输入根目录路径。</span>');return}
  setStatus('正在扫描根目录…');
  const d=await api('/api/scan_root',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({root})});
  if(!d.ok){setStatus('<span class="error">'+esc(d.error)+'</span>');return}
  const sel=$('model-select');
  sel.innerHTML='<option value="">-- 请选择模型 ('+d.models.length+') --</option>';
  d.models.forEach(m=>{sel.innerHTML+='<option value="'+esc(m)+'">'+esc(m)+'</option>'});
  $('model-section').style.display='';
  $('dataset-select').innerHTML='<option value="">-- 请先选择模型 --</option>';
  setStatus('已扫描 <b>'+esc(d.root)+'</b>，发现 '+d.models.length+' 个模型。');
}

/* ---- Step 2: Scan model -> datasets ---- */
$('model-select').addEventListener('change',async function(){
  const model=this.value;
  const dsSel=$('dataset-select');
  dsSel.innerHTML='<option value="">加载中…</option>';
  if(!model){dsSel.innerHTML='<option value="">-- 请先选择模型 --</option>';return}
  const d=await api('/api/scan_model',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model})});
  if(!d.ok){dsSel.innerHTML='<option value="">'+esc(d.error)+'</option>';return}
  dsSel.innerHTML='<option value="">-- 请选择数据集 ('+d.datasets.length+') --</option>';
  d.datasets.forEach(ds=>{dsSel.innerHTML+='<option value="'+esc(ds)+'">'+esc(ds)+'</option>'});
  setStatus('模型 <b>'+esc(model)+'</b> 下发现 '+d.datasets.length+' 个数据集。');
});

/* ---- Filters ---- */
function buildFilterUI(){
  const wrap=$('cat-filters');
  wrap.innerHTML='';
  const hasCats=Object.keys(S.catCols).length>0;
  Object.keys(S.catCols).forEach(col=>{
    const vals=S.catCols[col];
    const lbl=document.createElement('label');
    lbl.textContent=col;
    const sel=document.createElement('select');
    sel.dataset.catcol=col;
    sel.innerHTML='<option value="">全部</option>'+vals.map(v=>'<option value="'+esc(v)+'">'+esc(v)+'</option>').join('');
    sel.addEventListener('change',()=>applyFilters());
    lbl.appendChild(sel);
    wrap.appendChild(lbl);
  });
  $('filter-divider').style.display=hasCats?'':'none';
  const sc=$('search-col');
  sc.innerHTML='<option value="">—</option>'+S.allCols.map(c=>'<option value="'+esc(c)+'">'+esc(c)+'</option>').join('');
}
function getActiveFilters(){
  const cats={};
  document.querySelectorAll('#cat-filters select[data-catcol]').forEach(sel=>{
    if(sel.value) cats[sel.dataset.catcol]=sel.value;
  });
  return {cat_filters:JSON.stringify(cats),search_col:$('search-col').value,search_str:$('search-str').value.trim()};
}
function filterQS(){
  const f=getActiveFilters();
  let qs='';
  if(f.cat_filters!=='{}') qs+='&cat_filters='+encodeURIComponent(f.cat_filters);
  if(f.search_col&&f.search_str){
    qs+='&search_col='+encodeURIComponent(f.search_col);
    qs+='&search_str='+encodeURIComponent(f.search_str);
  }
  return qs;
}
async function applyFilters(){await gotoPage(0)}
function clearFilters(){
  document.querySelectorAll('#cat-filters select').forEach(s=>s.value='');
  $('search-col').value='';$('search-str').value='';
  applyFilters();
}

/* ---- Load result ---- */
async function loadResult(){
  const model=$('model-select').value;
  const dataset=$('dataset-select').value;
  if(!model||!dataset){setStatus('<span class="error">请选择模型和数据集。</span>');return}
  setStatus('正在加载评测结果…（首次构建原始数据集可能需下载数据，请耐心等待）');
  const d=await api('/api/load',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model,dataset,order:$('order-mode').value,page_size:+$('page-size').value})});
  if(!d.ok){setStatus('<span class="error">'+d.error.replace(/\n/g,'<br/>')+'</span>');return}
  S.totalUnfiltered=d.total_unfiltered||d.total;
  S.catCols=d.category_columns||{};
  S.allCols=d.all_columns||[];
  buildFilterUI();
  $('filter-bar').style.display='block';
  applyPageResponse(d);

  /* Status line */
  const ftag=d.file_type==='judge'
    ?'<span class="file-tag judge">judge</span>'
    :'<span class="file-tag pred">pred</span>';
  let msg='已加载 <b>'+esc(d.model)+' / '+esc(d.dataset)+'</b>';
  msg+=' · <code>'+esc(d.file)+'</code>'+ftag;
  msg+=' · '+S.totalUnfiltered+' 条';
  if(!d.has_images) msg+=' <span class="tag" style="background:#fef3c7;color:#92400e">图片不可用</span>';
  if(d.warn) msg+='<br/><span style="color:var(--muted);font-size:.82rem">'+esc(d.warn)+'</span>';
  setStatus(msg);

  /* Rating sidebar */
  if(d.rating_html){
    $('rating-body').innerHTML=d.rating_html;
    $('rating-sidebar').style.display='';
  } else {
    $('rating-sidebar').style.display='none';
    $('rating-body').innerHTML='';
  }

  $('pager').style.display='flex';
  $('table-wrap').style.display='';
  clearRowDetail();
}

function applyPageResponse(d){
  S.page=d.page;S.n_pages=d.n_pages;S.total=d.total;S.slice_idx=d.slice_idx;S.columns=d.columns;S.selectedRow=-1;
  $('page-info').innerHTML='第 <b>'+(d.page+1)+'</b> / '+d.n_pages+' 页'
    +(d.total<S.totalUnfiltered?' <span class="tag">筛选后 '+d.total+' 条</span>':'');
  $('page-jump').value=d.page+1;
  $('page-jump').max=d.n_pages;
  $('btn-prev').disabled=d.page<=0;
  $('btn-first').disabled=d.page<=0;
  $('btn-next').disabled=d.page>=d.n_pages-1;
  $('btn-last').disabled=d.page>=d.n_pages-1;
  renderTable(d.columns,d.rows);
}

/* ---- Table ---- */
function buildCarouselHTML(images, gidx){
  if(!images||images.length===0) return '<span class="no-img">—</span>';
  if(images.length===1){
    return '<img src="'+images[0]+'" style="max-height:200px;max-width:260px;border-radius:8px;border:1px solid var(--border);cursor:pointer;object-fit:contain" onclick="event.stopPropagation();openFullImage(this.src,'+gidx+',0)" />';
  }
  const id='car'+Math.random().toString(36).slice(2,8);
  let h='<div class="carousel" id="'+id+'" data-idx="0" data-gidx="'+gidx+'">';
  h+='<span class="c-btn" onclick="event.stopPropagation();carNav(\''+id+'\',-1)">&#9664;</span>';
  images.forEach((u,i)=>{
    h+='<img src="'+u+'" data-ci="'+i+'" style="display:'+(i===0?'block':'none')+'" onclick="event.stopPropagation();openFullImage(this.src,'+gidx+','+i+')" />';
  });
  h+='<span class="c-btn" onclick="event.stopPropagation();carNav(\''+id+'\',1)">&#9654;</span>';
  h+='<span class="c-counter">1 / '+images.length+'</span></div>';
  return h;
}
function carNav(id,dir){
  const el=document.getElementById(id);if(!el)return;
  const imgs=el.querySelectorAll('img[data-ci]');
  let idx=parseInt(el.dataset.idx)||0;
  imgs[idx].style.display='none';
  idx=(idx+dir+imgs.length)%imgs.length;
  imgs[idx].style.display='block';
  el.dataset.idx=idx;
  el.querySelector('.c-counter').textContent=(idx+1)+' / '+imgs.length;
}

function renderTable(cols,rows){
  const thead=$('thead'),tbody=$('tbody');
  thead.innerHTML='<tr>'+cols.map(c=>'<th>'+esc(c)+'</th>').join('')+'</tr>';
  tbody.innerHTML='';
  rows.forEach((row,ri)=>{
    const tr=document.createElement('tr');
    tr.dataset.ri=ri;
    cols.forEach(c=>{
      const td=document.createElement('td');
      if(c==='图片'){
        td.className='img-cell';
        td.innerHTML=buildCarouselHTML(row._images, row._gidx);
      } else {
        const span=document.createElement('span');
        span.className='cell';
        span.textContent=row[c]!=null?String(row[c]):'';
        td.appendChild(span);
      }
      tr.appendChild(td);
    });
    tr.addEventListener('click',()=>selectRow(ri,tr));
    tbody.appendChild(tr);
  });
}

/* ---- Row detail ---- */
async function selectRow(ri,trEl){
  document.querySelectorAll('#tbody tr.selected').forEach(t=>t.classList.remove('selected'));
  trEl.classList.add('selected');
  S.selectedRow=ri;
  const gidx=S.slice_idx[ri];
  if(gidx==null)return;
  $('row-images-panel').style.display='';
  $('detail-panel').style.display='';
  $('row-images').innerHTML='<p class="muted">加载中…</p>';
  $('detail-body').innerHTML='<p class="muted">加载中…</p>';
  const d=await api('/api/row/'+gidx);
  if(!d.ok){$('row-images').innerHTML='<p class="error">'+esc(d.error)+'</p>';$('detail-body').innerHTML='';return}
  $('row-images').innerHTML=d.images_html;
  $('detail-body').innerHTML=d.detail_html;
  document.querySelectorAll('#row-images img.sample-img').forEach(img=>{
    img.style.cursor='pointer';
    img.onclick=function(e){e.preventDefault();openFullImage(this.src,gidx,0)};
  });
}
function clearRowDetail(){$('row-images-panel').style.display='none';$('detail-panel').style.display='none'}

/* ---- Paging ---- */
async function gotoPage(p){
  p=Math.max(0,Math.min(p,Math.max(S.n_pages-1,0)));
  const d=await api('/api/page?page='+p+'&page_size='+$('page-size').value+filterQS());
  if(!d.ok){setStatus('<span class="error">'+d.error+'</span>');return}
  applyPageResponse(d);
  clearRowDetail();
}
function jumpPage(){
  const v=parseInt($('page-jump').value);
  if(isNaN(v))return;
  gotoPage(v-1);
}
async function reshuffle(){
  const d=await api('/api/page?page=0&page_size='+$('page-size').value+'&order='+$('order-mode').value+filterQS());
  if(!d.ok){setStatus('<span class="error">'+d.error+'</span>');return}
  S.n_pages=d.n_pages;
  applyPageResponse(d);
  clearRowDetail();
}

/* ---- Events ---- */
$('root-path').addEventListener('keydown',e=>{if(e.key==='Enter')scanRoot()});
$('page-size').addEventListener('change',()=>{if(S.totalUnfiltered)gotoPage(0)});
$('search-str').addEventListener('keydown',e=>{if(e.key==='Enter')applyFilters()});
$('page-jump').addEventListener('keydown',e=>{if(e.key==='Enter')jumpPage()});

/* Auto-scan if default root is set */
if($('root-path').value.trim()) scanRoot();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------


def main():
    import argparse

    parser = argparse.ArgumentParser(description="VLMEvalKit eval result browser")
    parser.add_argument(
        "--root",
        default="",
        help="Eval results root (default when omitted: ~/mmeval, i.e. $HOME/mmeval)",
    )
    parser.add_argument("--host", default=os.environ.get("FLASK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FLASK_PORT", "7861")))
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    app = create_app(default_root=args.root)
    print(f"\n  VLMEvalKit Eval Result Browser → http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
