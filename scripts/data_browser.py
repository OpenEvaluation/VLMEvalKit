# Copyright VLMEvalKit data browser utilities
"""
Flask-based dataset browser: paginated table with inline image carousel,
category / substring filtering, page jump, build_prompt inspection.

Run from repo root::

    pip install flask pillow
    python -m vlmeval.tools.data_browser_gradio
    # or: python scripts/gradio_data_browser.py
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
import string
from PIL import Image

from vlmeval.dataset.VideoBench.video_dataset_config import supported_video_datasets
from vlmeval.dataset import build_dataset
from vlmeval.smp.misc import toliststr
from vlmeval.smp.vlm import decode_base64_to_image

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROMPT_IMG_MAX_SIDE = 560
TABLE_THUMB_MAX_SIDE = 260
CATEGORY_COL_KEYWORDS = {
    "category", "type", "split", "topic", "subject",
    "domain", "task", "subset", "skill", "source", "tag",
}
MAX_CATEGORY_UNIQUE = 32
MAX_CATEGORY_LENGTH = 64

# Curated dataset groups for the hint panel
_CURATED_GROUPS: dict[str, list[str]] = {
    "L1 (核心)": [
        "MMVet", "MMMU_DEV_VAL", "MathVista_MINI", "HallusionBench",
        "OCRBench", "AI2D_TEST", "MMStar", "MMBench_V11", "MMBench_CN_V11",
    ],
    "L2 (常用)": [
        "MME", "RealWorldQA", "MMBench", "MMBench_CN", "CCBench",
        "SEEDBench_IMG", "POPE", "ScienceQA_VAL", "MTVQA_TEST",
    ],
    "L3 (OCR/Chart/Doc)": [
        "OCRVQA_TESTCORE", "TextVQA_VAL", "ChartQA_TEST",
        "DocVQA_VAL", "InfoVQA_VAL",
    ],
    "数学推理": [
        "MathVision", "MathVerse_MINI_Vision_Only", "DynaMath",
        "WeMath", "LogicVista",
    ],
    "空间理解": [
        "BLINK_circular", "MMSIBench_circular", "3DSRBench",
    ],
    "更多 (SEED20 等)": [
        "MMMU_Pro_10c", "MMMU_Pro_V", "EMMA", "SFE", "HiPhO",
        "SimpleVQA", "ChartQAPro", "CountBenchQA",
        "VisuLogic", "PuzzleWorld", "BabyVision",
    ],
    "生成评测": [
        "GenEvalPP", "GenExam", "ImagineBench", "WISE",
    ],
}


def _list_local_tsvs() -> list[str]:
    candidates = [
        os.path.expanduser("~/LMUData"),
        os.path.expanduser("~/.cache/huggingface/datasets"),
    ]
    names: set[str] = set()
    for d in candidates:
        if not osp.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith(".tsv"):
                names.add(f[:-4])
    return sorted(names)


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _resolve_img_root(dataset: Any) -> str:
    return getattr(dataset, "img_root", "") or ""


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


def _pil_to_jpeg_data_uri(im: Image.Image, max_side: int = PROMPT_IMG_MAX_SIDE) -> str | None:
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
    """Convert any cell value to a display string (no truncation; scrollable in UI)."""
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    if isinstance(val, (list, np.ndarray)):
        val = str(val)
    return str(val).replace("\r\n", "\n").replace("\r", "\n")


def _row_thumb_uris(row: pd.Series, dataset: Any) -> list[str]:
    img_root = _resolve_img_root(dataset)
    parts = _image_parts_from_row(row)
    if not parts:
        parts = _path_parts_from_row(row)
    uris: list[str] = []
    for p in parts:
        im = _load_one_image(str(p).strip(), img_root, thumb=TABLE_THUMB_MAX_SIDE)
        if im is None:
            continue
        uri = _pil_to_jpeg_data_uri(im, max_side=TABLE_THUMB_MAX_SIDE)
        if uri:
            uris.append(uri)
    return uris


# ---------------------------------------------------------------------------
# Detect category-like columns
# ---------------------------------------------------------------------------

def _detect_category_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return {col_name: sorted_unique_values} for columns suitable as category filters."""
    result: dict[str, list[str]] = {}
    for col in df.columns:
        if col in ("image", "image_path"):
            continue
        if len(col) == 1 and col in string.ascii_uppercase:
            continue
        col_lower = col.lower().replace("-", "_").replace(" ", "_")
        name_match = any(kw in col_lower for kw in CATEGORY_COL_KEYWORDS)
        try:
            nunique = df[col].nunique(dropna=True)
        except TypeError:
            continue
        if nunique < 1 or nunique > MAX_CATEGORY_UNIQUE:
            if not name_match:
                continue
            if nunique > MAX_CATEGORY_UNIQUE:
                continue
        if not name_match and nunique > MAX_CATEGORY_UNIQUE:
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


# ---------------------------------------------------------------------------
# Row images → HTML for detail panel
# ---------------------------------------------------------------------------

def _row_images_html(row: pd.Series, dataset: Any) -> str:
    img_root = _resolve_img_root(dataset)
    parts = _image_parts_from_row(row)
    if not parts:
        parts = _path_parts_from_row(row)
    if not parts:
        return '<p class="muted">（本行无 image / image_path）</p>'
    chunks: list[str] = ['<div class="img-strip">']
    for p in parts:
        im = _load_one_image(str(p).strip(), img_root, thumb=0)
        if im is None:
            hint = html_mod.escape(str(p)[:80])
            chunks.append(f'<span class="img-miss">{hint} (无法加载)</span>')
            continue
        uri = _pil_to_jpeg_data_uri(im, max_side=PROMPT_IMG_MAX_SIDE)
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
# build_prompt → HTML
# ---------------------------------------------------------------------------

def _build_prompt_html(msgs: list[dict[str, Any]], img_root: str = "") -> str:
    blocks: list[str] = []
    if not msgs:
        return "<p>（空消息列表）</p>"
    for i, m in enumerate(msgs):
        t = m.get("type", "?")
        v = m.get("value", "")
        blocks.append('<hr class="prompt-hr" />')
        if t == "text":
            txt = html_mod.escape(str(v), quote=False).replace("\n", "<br/>\n")
            blocks.append(f'<h3>[{i + 1}] · text</h3><div class="prompt-text">{txt}</div>')
        elif t == "image":
            path_str = str(v) if v is not None else ""
            blocks.append(f"<h3>[{i + 1}] · image</h3>")
            blocks.append(f'<p><strong>路径：</strong><code>{html_mod.escape(path_str)}</code></p>')
            im = _load_one_image(path_str.strip(), img_root, thumb=0)
            if im is not None:
                uri = _pil_to_jpeg_data_uri(im, max_side=PROMPT_IMG_MAX_SIDE)
                if uri:
                    esc = html_mod.escape(uri, quote=True)
                    blocks.append(
                        f'<a href="{esc}" target="_blank" title="新标签查看大图">'
                        f'<img src="{esc}" class="prompt-img" /></a>'
                    )
                else:
                    blocks.append("<p>（无法生成预览）</p>")
            else:
                blocks.append("<p>（文件不存在或无法解码）</p>")
        else:
            blocks.append(f"<h3>[{i + 1}] · {html_mod.escape(str(t))}</h3>")
            blocks.append(f'<pre class="prompt-pre">{html_mod.escape(str(v))}</pre>')
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------

def _apply_filters(
    df: pd.DataFrame,
    indices: np.ndarray,
    cat_filters: dict[str, str],
    search_col: str,
    search_str: str,
) -> np.ndarray:
    """Return subset of *indices* that pass all active filters."""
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
# Page data builder
# ---------------------------------------------------------------------------

def _get_index_col(df: pd.DataFrame) -> str | None:
    if "index" in df.columns:
        return "index"
    return None


# Columns that should appear early (in this priority order), matched case-insensitively
_PRIORITY_PATTERNS = [
    "question", "answer",
    # choices / options
    "a", "b", "c", "d", "e", "f",
    "choices", "options",
    # category-like
    "category", "l2-category", "l2_category", "sub_category",
    "type", "split", "topic", "subject", "domain", "task",
    "hint",
]


def _order_columns(base_cols: list[str]) -> list[str]:
    """Reorder columns: priority columns first (preserving priority order), then the rest."""
    lower_map = {c.lower(): c for c in base_cols}
    ordered: list[str] = []
    seen: set[str] = set()
    for pat in _PRIORITY_PATTERNS:
        if pat in lower_map and lower_map[pat] not in seen:
            ordered.append(lower_map[pat])
            seen.add(lower_map[pat])
    for c in base_cols:
        if c not in seen:
            ordered.append(c)
    return ordered


def _page_data(
    dataset: Any, filtered_order: np.ndarray, page: int, page_size: int
) -> dict:
    df = dataset.data
    n = len(filtered_order)
    n_pages = max(1, math.ceil(n / page_size)) if n > 0 else 1
    page = max(0, min(page, n_pages - 1))
    start = page * page_size
    end = min(start + page_size, n)
    slice_idx = [int(filtered_order[i]) for i in range(start, end)]

    idx_col = _get_index_col(df)
    hide = {"image", "image_path"}
    if idx_col:
        hide.add(idx_col)
    base_cols = _order_columns([c for c in df.columns if c not in hide])
    columns = ["index", "图片"] + base_cols

    rows = []
    for gidx in slice_idx:
        row = df.iloc[gidx]
        uris = _row_thumb_uris(row, dataset)
        raw_idx = row[idx_col] if idx_col else gidx
        try:
            idx_val = int(raw_idx)
        except (ValueError, TypeError):
            idx_val = str(raw_idx)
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

data_browser_bp = Blueprint("data_browser", __name__)

_data_browser_state: dict[str, Any] = {}


def _db_rebuild_order(state: dict[str, Any], shuffle: bool = False):
    ds = state["dataset"]
    n = len(ds.data)
    return np.random.permutation(n) if shuffle else np.arange(n)


def _db_get_filters_from_args(args):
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


def _db_compute_filtered(state, cat_filters, search_col, search_str):
    ds = state["dataset"]
    order = state["order"]
    return _apply_filters(ds.data, order, cat_filters, search_col, search_str)


@data_browser_bp.route("/")
def data_browser_index():
    api_root = getattr(data_browser_bp, "_api_root", "")
    html = INDEX_HTML.replace("__API_ROOT__", json.dumps(api_root))
    return Response(html, content_type="text/html; charset=utf-8")


@data_browser_bp.route("/api/datasets")
def api_datasets():
    local = _list_local_tsvs()
    return jsonify(ok=True, curated_groups=_CURATED_GROUPS, local=local)


@data_browser_bp.route("/api/load", methods=["POST"])
def api_load():
    body = request.get_json(force=True)
    name = (body.get("name") or "").strip()
    if not name:
        return jsonify(ok=False, error="请输入数据集名称。")
    try:
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            ds = build_dataset(name)
        warn_txt = ""
        if wrec:
            warn_txt = "\n".join(str(w.message) for w in wrec[:5])
    except Exception:
        return jsonify(ok=False, error=f"build_dataset 异常：\n{traceback.format_exc()}")
    if ds is None:
        msg = f"无法构建数据集「{name}」。请检查名称或本地 TSV 文件。"
        if warn_txt:
            msg += "\n" + warn_txt
        return jsonify(ok=False, error=msg)
    n = len(ds.data)
    order_mode = body.get("order", "sequential")
    order = np.random.permutation(n) if order_mode == "shuffle" else np.arange(n)
    page_size = int(body.get("page_size", 10))
    _data_browser_state.update(dataset=ds, order=order, name=name, page_size=page_size)

    cat_cols = _detect_category_columns(ds.data)
    all_cols = [c for c in ds.data.columns if c not in ("image", "image_path")]

    pd_info = _page_data(ds, order, 0, page_size)
    pd_info.update(
        ok=True,
        name=name,
        warn=warn_txt or None,
        category_columns=cat_cols,
        all_columns=all_cols,
    )
    return jsonify(pd_info)


@data_browser_bp.route("/api/page", methods=["GET"])
def api_page():
    if "dataset" not in _data_browser_state:
        return jsonify(ok=False, error="尚未加载数据集。")
    page = int(request.args.get("page", 0))
    page_size = int(request.args.get("page_size", _data_browser_state.get("page_size", 10)))
    order_mode = request.args.get("order")
    ds = _data_browser_state["dataset"]
    if order_mode == "shuffle":
        _data_browser_state["order"] = _db_rebuild_order(_data_browser_state, shuffle=True)
    elif order_mode == "sequential":
        _data_browser_state["order"] = _db_rebuild_order(_data_browser_state, shuffle=False)
    _data_browser_state["page_size"] = page_size

    cat_filters, search_col, search_str = _db_get_filters_from_args(request.args)
    filtered = _db_compute_filtered(_data_browser_state, cat_filters, search_col, search_str)

    pd_info = _page_data(ds, filtered, page, page_size)
    pd_info.update(ok=True, name=_data_browser_state.get("name", ""))
    return jsonify(pd_info)


@data_browser_bp.route("/api/row/<int:gidx>")
def api_row(gidx: int):
    if "dataset" not in _data_browser_state:
        return jsonify(ok=False, error="尚未加载数据集。")
    ds = _data_browser_state["dataset"]
    if gidx < 0 or gidx >= len(ds.data):
        return jsonify(ok=False, error="行号越界。")
    line = ds.data.iloc[gidx]
    img_root = _resolve_img_root(ds)
    images_html = _row_images_html(line, ds)
    try:
        msgs = ds.build_prompt(line)
        prompt_html = _build_prompt_html(msgs, img_root=img_root)
    except Exception as e:
        prompt_html = f'<p class="error">build_prompt 失败：{html_mod.escape(str(e))}</p>'
    return jsonify(ok=True, gidx=gidx, images_html=images_html, prompt_html=prompt_html)


def register_data_browser(app: Flask, url_prefix: str = "") -> None:
    """Mount the data browser blueprint (use *url_prefix* when embedding in a hub)."""
    data_browser_bp._api_root = url_prefix.rstrip("/") if url_prefix else ""
    if url_prefix:
        app.register_blueprint(data_browser_bp, url_prefix=url_prefix)
    else:
        app.register_blueprint(data_browser_bp)


def create_app(url_prefix: str = ""):
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    register_data_browser(app, url_prefix)
    return app


# ---------------------------------------------------------------------------
# Full HTML page
# ---------------------------------------------------------------------------

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VLMEvalKit · 数据集浏览器</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet" />
<style>
*,*::before,*::after{box-sizing:border-box}
:root{
  --bg:#f8fafc;--card:#fff;--border:#e2e8f0;--text:#1e293b;
  --muted:#64748b;--primary:#0f8ecf;--primary-hover:#0c719f;
  --radius:10px;--shadow:0 1px 6px rgba(0,0,0,.06);
}
body{margin:0;font-family:'IBM Plex Sans',system-ui,sans-serif;background:var(--bg);color:var(--text);line-height:1.5}
code,pre{font-family:'IBM Plex Mono',monospace}
h1{font-size:1.75rem;font-weight:700;margin:0 0 .25rem}
.sub{color:var(--muted);font-size:.92rem;margin-bottom:1.25rem}
.container{max-width:1600px;margin:0 auto;padding:1.5rem 2rem 3rem}
.controls{display:flex;flex-wrap:wrap;gap:.75rem;align-items:flex-end;margin-bottom:.6rem}
.controls label{font-size:.85rem;font-weight:500;display:flex;flex-direction:column;gap:.25rem}
.controls input[type=text],.controls input[type=number]{padding:.45rem .65rem;border:1px solid var(--border);border-radius:6px;font-size:.9rem}
.controls input[type=text]{min-width:220px}
.controls input[type=number]{width:72px}
.controls select{padding:.4rem .5rem;border:1px solid var(--border);border-radius:6px;font-size:.85rem}
.btn{padding:.48rem 1.1rem;border:none;border-radius:6px;font-size:.85rem;font-weight:600;cursor:pointer;transition:background .15s}
.btn-sm{padding:.32rem .7rem;font-size:.8rem}
.btn-primary{background:var(--primary);color:#fff}.btn-primary:hover{background:var(--primary-hover)}
.btn-outline{background:var(--card);border:1px solid var(--border);color:var(--text)}.btn-outline:hover{background:#f1f5f9}
.btn:disabled{opacity:.45;cursor:default}
.status{margin:.5rem 0;font-size:.88rem;color:var(--muted)}.status b{color:var(--text)}
.error{color:#dc2626;font-weight:500}
/* Hint panel */
.hint-wrap{margin-bottom:.75rem}
.hint-toggle{font-size:.82rem;color:var(--primary);cursor:pointer;user-select:none;font-weight:500;display:inline-flex;align-items:center;gap:.3rem}
.hint-toggle:hover{text-decoration:underline}
.hint-body{display:none;margin-top:.4rem;padding:.6rem .9rem;border:1px solid var(--border);border-radius:var(--radius);background:var(--card);font-size:.8rem;line-height:1.6;max-height:400px;overflow-y:auto}
.hint-body.open{display:block}
.hint-body h4{margin:.6rem 0 .2rem;font-size:.82rem;color:var(--primary);font-weight:600}
.hint-body h4:first-child{margin-top:0}
.hint-body .ds-tag{display:inline-block;padding:.1rem .4rem;margin:.15rem .2rem .15rem 0;border-radius:4px;background:#f1f5f9;border:1px solid var(--border);cursor:pointer;transition:background .12s}
.hint-body .ds-tag:hover{background:#dbeafe}
.hint-local{color:var(--muted);font-size:.78rem;margin-top:.4rem}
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
table{width:max-content;min-width:100%;border-collapse:collapse;font-size:.85rem}
thead{position:sticky;top:0;z-index:2}
th{background:#f1f5f9;text-align:left;padding:.55rem .7rem;white-space:nowrap;border-bottom:2px solid var(--border);font-weight:600;font-size:.8rem;color:var(--muted);text-transform:uppercase;letter-spacing:.03em}
td{padding:.45rem .7rem;border-bottom:1px solid var(--border);vertical-align:top;max-width:480px}
td .cell{white-space:pre-wrap;word-break:break-word;max-height:7.5em;overflow-y:auto;display:block}
td.img-cell{padding:.35rem .5rem;vertical-align:middle;white-space:nowrap;max-width:none}
tr:hover td{background:#f8fafc}
tr.selected td{background:#dbeafe !important}
tr{cursor:pointer}
.carousel{display:inline-flex;align-items:center;gap:4px;position:relative}
.carousel img{max-height:200px;max-width:260px;border-radius:8px;border:1px solid var(--border);display:block;cursor:pointer;object-fit:contain;transition:box-shadow .15s}
.carousel img:hover{box-shadow:0 3px 14px rgba(0,0,0,.14)}
.carousel .c-btn{width:22px;height:22px;border-radius:50%;border:1px solid var(--border);background:var(--card);display:flex;align-items:center;justify-content:center;cursor:pointer;font-size:12px;font-weight:700;color:var(--muted);flex-shrink:0;user-select:none;line-height:1}
.carousel .c-btn:hover{background:#f1f5f9;color:var(--text)}
.carousel .c-counter{font-size:.72rem;color:var(--muted);position:absolute;bottom:-14px;left:50%;transform:translateX(-50%);white-space:nowrap}
.no-img{color:var(--muted);font-size:.8rem;font-style:italic}
.row-images-panel{padding:.75rem 1rem;border:1px solid var(--border);border-radius:var(--radius);background:var(--card);box-shadow:var(--shadow);margin-bottom:1rem}
.row-images-panel h2{font-size:1rem;font-weight:600;margin:0 0 .5rem}
.img-strip{display:flex;flex-wrap:wrap;gap:.6rem;align-items:center}
.sample-img{max-height:200px;max-width:360px;border-radius:8px;border:1px solid var(--border);cursor:pointer;box-shadow:var(--shadow)}
.sample-img:hover{box-shadow:0 3px 16px rgba(0,0,0,.12)}
.img-miss{font-size:.82rem;color:var(--muted);word-break:break-all;max-width:14rem}
.prompt-panel{padding:1rem 1.25rem;border:1px solid var(--border);border-radius:var(--radius);background:var(--card);box-shadow:var(--shadow);font-size:1.05rem;line-height:1.65}
.prompt-panel h2{font-size:1.35rem;font-weight:700;margin:0 0 .5rem}
.prompt-panel h3{font-size:1.1rem;margin:1rem 0 .35rem;font-weight:600}
.prompt-panel code{font-size:.9em;word-break:break-all;background:rgba(0,0,0,.04);padding:.15em .35em;border-radius:4px}
.prompt-hr{border:none;border-top:1px solid var(--border);margin:1rem 0}
.prompt-img{max-width:min(100%,680px);height:auto;border-radius:var(--radius);border:1px solid var(--border);margin:.5rem 0;display:block;cursor:pointer;box-shadow:var(--shadow)}
.prompt-img:hover{box-shadow:0 3px 16px rgba(0,0,0,.12)}
.prompt-pre{overflow-x:auto;padding:.6rem;background:rgba(0,0,0,.03);border-radius:8px;font-size:.9em}
.prompt-text{font-size:1.05rem;line-height:1.65}
.muted{color:var(--muted);font-size:.9rem}
.lightbox{display:none;position:fixed;top:0;left:0;right:0;bottom:0;z-index:9999;background:rgba(0,0,0,.75);justify-content:center;align-items:center;cursor:zoom-out}
.lightbox.active{display:flex}
.lightbox img{max-width:92vw;max-height:92vh;border-radius:8px;box-shadow:0 8px 40px rgba(0,0,0,.4)}
.loading{display:none;position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(255,255,255,.6);z-index:999;justify-content:center;align-items:center}
.loading.active{display:flex}
.spinner{width:36px;height:36px;border:3px solid var(--border);border-top-color:var(--primary);border-radius:50%;animation:spin .6s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.tag{display:inline-block;font-size:.72rem;padding:.1rem .4rem;border-radius:4px;background:#e0f2fe;color:#0369a1;margin-left:.4rem;font-weight:500}
</style>
</head>
<body>
<div class="loading" id="loading"><div class="spinner"></div></div>
<div class="lightbox" id="lightbox" onclick="this.classList.remove('active')"><img id="lb-img" src="" /></div>

<div class="container">
  <h1>VLMEvalKit · 数据集浏览器</h1>
  <p class="sub">分页浏览 <code>build_dataset</code> 加载的样本。表格内直接展示缩略图（点击放大）；选中行查看全尺寸图与 <code>build_prompt</code>。支持按类别筛选、按字段子串搜索。</p>

  <!-- Collapsible dataset hint -->
  <div class="hint-wrap">
    <span class="hint-toggle" id="hint-toggle" onclick="toggleHint()">▶ 可用数据集名称参考（点击展开）</span>
    <div class="hint-body" id="hint-body"></div>
  </div>

  <!-- Load controls -->
  <div class="controls">
    <label>数据集名称
      <input type="text" id="ds-name" placeholder="例如 MMMU_DEV_VAL、MMBench_V11 …" />
    </label>
    <button class="btn btn-primary" onclick="loadDS()">加载</button>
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
    <button class="btn btn-outline" onclick="reshuffle()">刷新 / 重新打乱</button>
  </div>

  <!-- Filter bar (shown after dataset load) -->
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

  <div class="status" id="status">加载数据集后开始浏览。</div>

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
    <table id="data-table"><thead id="thead"></thead><tbody id="tbody"></tbody></table>
  </div>

  <div id="row-images-panel" class="row-images-panel" style="display:none">
    <h2>本行样本图（全尺寸）</h2>
    <div id="row-images"></div>
  </div>

  <div id="prompt-panel" class="prompt-panel" style="display:none">
    <h2>build_prompt(line)</h2>
    <div id="prompt-body"></div>
  </div>
</div>

<script>
const API_ROOT = __API_ROOT__;
const S={page:0,n_pages:0,total:0,totalUnfiltered:0,slice_idx:[],columns:[],selectedRow:-1,
         catCols:{},allCols:[]};
const $=id=>document.getElementById(id);
function showLoading(on){$('loading').classList.toggle('active',on)}
function setStatus(msg){$('status').innerHTML=msg}
function openLightbox(src){$('lb-img').src=src;$('lightbox').classList.add('active')}
function esc(s){const d=document.createElement('div');d.textContent=s;return d.innerHTML}

async function api(path,opts){
  showLoading(true);
  const u=(path.startsWith('http')||path.startsWith('//'))?path:(API_ROOT+path);
  try{const r=await fetch(u,opts);return await r.json()}
  catch(e){return{ok:false,error:String(e)}}
  finally{showLoading(false)}
}

/* ---- Dataset hint panel ---- */
let hintLoaded=false;
function toggleHint(){
  const body=$('hint-body');
  const open=body.classList.toggle('open');
  $('hint-toggle').textContent=(open?'▼ ':'▶ ')+'可用数据集名称参考（点击'+(open?'折叠':'展开')+'）';
  if(!hintLoaded){hintLoaded=true;loadHint()}
}
async function loadHint(){
  const d=await api('/api/datasets');
  if(!d.ok){$('hint-body').innerHTML='<p class="error">加载失败</p>';return}
  let h='';
  const groups=d.curated_groups||{};
  Object.keys(groups).forEach(g=>{
    h+='<h4>'+esc(g)+'</h4><div>';
    groups[g].forEach(name=>{
      h+='<span class="ds-tag" onclick="pickDS(\''+name.replace(/'/g,"\\'")+'\')">'+esc(name)+'</span>';
    });
    h+='</div>';
  });
  if(d.local&&d.local.length){
    h+='<h4>本机已有 TSV（~/LMUData）· '+d.local.length+' 个</h4><div>';
    d.local.forEach(name=>{
      h+='<span class="ds-tag" onclick="pickDS(\''+name.replace(/'/g,"\\'")+'\')">'+esc(name)+'</span>';
    });
    h+='</div>';
  }
  $('hint-body').innerHTML=h;
}
function pickDS(name){$('ds-name').value=name}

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
  return {
    cat_filters:JSON.stringify(cats),
    search_col:$('search-col').value,
    search_str:$('search-str').value.trim()
  };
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

async function applyFilters(){
  await gotoPage(0);
}
function clearFilters(){
  document.querySelectorAll('#cat-filters select').forEach(s=>s.value='');
  $('search-col').value='';
  $('search-str').value='';
  applyFilters();
}

/* ---- Load ---- */
async function loadDS(){
  const name=$('ds-name').value.trim();
  if(!name){setStatus('<span class="error">请输入数据集名称。</span>');return}
  setStatus('正在加载…（首次可能需下载数据，请耐心等待）');
  const d=await api('/api/load',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name,order:$('order-mode').value,page_size:+$('page-size').value})});
  if(!d.ok){setStatus('<span class="error">'+d.error.replace(/\n/g,'<br/>')+'</span>');return}
  S.totalUnfiltered=d.total_unfiltered||d.total;
  S.catCols=d.category_columns||{};
  S.allCols=d.all_columns||[];
  buildFilterUI();
  $('filter-bar').style.display='block';
  applyPageResponse(d);
  setStatus('已加载 <b>'+esc(d.name)+'</b> · '+S.totalUnfiltered+' 条样本。'+(d.warn?'<br/>'+esc(d.warn):''));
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
function buildCarouselHTML(images){
  if(!images||images.length===0) return '<span class="no-img">—</span>';
  if(images.length===1){
    return '<img src="'+images[0]+'" style="max-height:200px;max-width:260px;border-radius:8px;border:1px solid var(--border);cursor:pointer;object-fit:contain" onclick="event.stopPropagation();openLightbox(this.src)" />';
  }
  const id='car'+Math.random().toString(36).slice(2,8);
  let h='<div class="carousel" id="'+id+'" data-idx="0">';
  h+='<span class="c-btn" onclick="event.stopPropagation();carNav(\''+id+'\',-1)">◀</span>';
  images.forEach((u,i)=>{
    h+='<img src="'+u+'" data-ci="'+i+'" style="display:'+(i===0?'block':'none')+'" onclick="event.stopPropagation();openLightbox(this.src)" />';
  });
  h+='<span class="c-btn" onclick="event.stopPropagation();carNav(\''+id+'\',1)">▶</span>';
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
        td.innerHTML=buildCarouselHTML(row._images);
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
  $('prompt-panel').style.display='';
  $('row-images').innerHTML='<p class="muted">加载中…</p>';
  $('prompt-body').innerHTML='<p class="muted">加载中…</p>';
  const d=await api('/api/row/'+gidx);
  if(!d.ok){$('row-images').innerHTML='<p class="error">'+esc(d.error)+'</p>';$('prompt-body').innerHTML='';return}
  $('row-images').innerHTML=d.images_html;
  $('prompt-body').innerHTML=d.prompt_html;
  document.querySelectorAll('#row-images img.sample-img, #prompt-body img.prompt-img').forEach(img=>{
    img.style.cursor='pointer';
    img.onclick=function(e){e.preventDefault();openLightbox(this.src)};
  });
}
function clearRowDetail(){$('row-images-panel').style.display='none';$('prompt-panel').style.display='none'}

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
$('ds-name').addEventListener('keydown',e=>{if(e.key==='Enter')loadDS()});
$('page-size').addEventListener('change',()=>{if(S.totalUnfiltered)gotoPage(0)});
$('search-str').addEventListener('keydown',e=>{if(e.key==='Enter')applyFilters()});
$('page-jump').addEventListener('keydown',e=>{if(e.key==='Enter')jumpPage()});
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="VLMEvalKit Flask data browser")
    parser.add_argument("--host", default=os.environ.get("FLASK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FLASK_PORT", "7860")))
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    app = create_app()
    print(f"\n  VLMEvalKit Data Browser → http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
