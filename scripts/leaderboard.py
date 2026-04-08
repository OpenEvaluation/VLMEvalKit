#!/usr/bin/env python3
"""VLM Evaluation Leaderboard — Flask Edition.

Usage:
    python scripts/leaderboard.py [--data path/to/summarize.json] [--port 7865]

On startup, if ``--data`` is not used (or file missing), the app loads
``summarize.json`` from the default ByteDance TOS URL unless that fetch fails.

You can reload from the UI (local path, URL, or file upload).
"""

import argparse
import importlib.util
import json
import os
import sys
import traceback
import urllib.error
import urllib.request

from flask import Blueprint, Flask, jsonify, render_template_string, request

# ── Import SEED20_GROUPS without pulling in the full vlmeval package ─────────

def _load_seed20_groups():
    cfg = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "vlmeval", "config", "dataset_groups.py",
    )
    if not os.path.exists(cfg):
        return {}
    spec = importlib.util.spec_from_file_location("_dg", cfg)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, "SEED20_GROUPS", {})


SEED20_GROUPS = _load_seed20_groups()

DEFAULT_SUMMARIZE_JSON_URL = (
    "https://tosv.byted.org/obj/vlmeval-data/data/summarize.json"
)


def fetch_summarize_raw_from_url(url: str, timeout: int = 120):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "VLMEvalKit-Leaderboard/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        return json.loads(resp.read().decode(charset))


# ── Data helpers ─────────────────────────────────────────────────────────────


def load_and_preprocess_from_raw(raw):
    if not isinstance(raw, dict):
        raise ValueError("JSON root must be an object (dict).")

    models, datasets = set(), set()
    entries = {}
    for val in raw.values():
        m, d = val["model_name"], val["dataset_name"]
        models.add(m)
        datasets.add(d)
        key = f"{m}\t{d}"
        entries[key] = {
            "overall": val.get("overall"),
            "resp_err": val.get("response_err_rate") or 0,
            "judge_err": val.get("judge_err_rate") or 0,
            "ts": val.get("timestamp"),
            "rating": val.get("rating", {}),
        }

    models = sorted(models)
    datasets = sorted(datasets)

    grouped = set()
    for ds_list in SEED20_GROUPS.values():
        grouped.update(ds_list)
    uncat = sorted(d for d in datasets if d not in grouped)

    groups = {}
    for gname, ds_list in SEED20_GROUPS.items():
        present = [d for d in ds_list if d in datasets]
        if present:
            groups[gname] = present
    if uncat:
        groups["Uncategorized"] = uncat

    cov = {}
    for m in models:
        for d in datasets:
            if f"{m}\t{d}" in entries:
                cov[d] = cov.get(d, 0) + 1
    half = max(len(models) // 2, 1)
    default_ds = sorted(d for d in datasets if cov.get(d, 0) >= half) or datasets[:10]

    return {
        "models": models,
        "datasets": datasets,
        "groups": groups,
        "entries": entries,
        "default_selected": default_ds,
        "loaded": True,
    }


def load_and_preprocess(json_path):
    with open(json_path) as f:
        return load_and_preprocess_from_raw(json.load(f))


EMPTY_DATA = {
    "models": [],
    "datasets": [],
    "groups": {},
    "entries": {},
    "default_selected": [],
    "loaded": False,
}

_leaderboard_state: dict = {"app_data": None}

leaderboard_bp = Blueprint("leaderboard", __name__)


@leaderboard_bp.route("/")
def leaderboard_index():
    api_root = getattr(leaderboard_bp, "_api_root", "")
    data = _leaderboard_state["app_data"] or EMPTY_DATA
    return render_template_string(
        TEMPLATE,
        data_json=json.dumps(data, ensure_ascii=False),
        api_root_json=json.dumps(api_root),
        default_summarize_url=DEFAULT_SUMMARIZE_JSON_URL,
    )


@leaderboard_bp.route("/api/load", methods=["POST"])
def leaderboard_api_load():
    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            f = request.files.get("file")
            if f is None or not f.filename:
                return jsonify(ok=False, error="请选择要上传的 JSON 文件。")
            raw = json.load(f.stream)
        else:
            body = request.get_json(force=True, silent=True) or {}
            path = (body.get("path") or "").strip()
            url = (body.get("url") or "").strip()
            if path:
                path = os.path.abspath(os.path.expanduser(path))
                if not os.path.isfile(path):
                    return jsonify(ok=False, error=f"文件不存在：{path}")
                with open(path, encoding="utf-8") as fp:
                    raw = json.load(fp)
            elif url:
                raw = fetch_summarize_raw_from_url(url)
            else:
                return jsonify(
                    ok=False,
                    error="请提供本机路径、可访问的 URL，或上传 summarize JSON 文件。",
                )

        app_data = load_and_preprocess_from_raw(raw)
    except urllib.error.URLError as e:
        return jsonify(ok=False, error=f"无法从 URL 加载：{e}")
    except json.JSONDecodeError as e:
        return jsonify(ok=False, error=f"JSON 解析失败：{e}")
    except Exception:
        return jsonify(ok=False, error=traceback.format_exc())

    _leaderboard_state["app_data"] = app_data
    return jsonify(ok=True, data=app_data)


def register_leaderboard(
    app: Flask,
    url_prefix: str = "",
    *,
    initial_json_path: str | None = None,
) -> None:
    """Mount the leaderboard blueprint on *app*.

    *url_prefix* is the URL prefix (e.g. ``"/leaderboard"``) and must match
    how the hub registers this tool. *initial_json_path* optionally preloads
    from a local file (same as ``--data``). If no data is loaded yet, the
    default TOS URL is fetched once at startup.
    """
    leaderboard_bp._api_root = url_prefix.rstrip("/") if url_prefix else ""
    if initial_json_path:
        p = os.path.abspath(os.path.expanduser(initial_json_path))
        if os.path.isfile(p):
            _leaderboard_state["app_data"] = load_and_preprocess(p)
        else:
            print(f"Warning: --data file not found: {p}", file=sys.stderr)
    if _leaderboard_state["app_data"] is None:
        try:
            raw = fetch_summarize_raw_from_url(DEFAULT_SUMMARIZE_JSON_URL)
            _leaderboard_state["app_data"] = load_and_preprocess_from_raw(raw)
        except Exception as e:
            print(
                f"Warning: could not load default summarize JSON from "
                f"{DEFAULT_SUMMARIZE_JSON_URL!r}: {e}",
                file=sys.stderr,
            )
    if url_prefix:
        app.register_blueprint(leaderboard_bp, url_prefix=url_prefix)
    else:
        app.register_blueprint(leaderboard_bp)


def create_leaderboard_app(*, initial_json_path: str | None = None) -> Flask:
    """Standalone Flask app (leaderboard only, served at site root)."""
    app = Flask(__name__)
    register_leaderboard(app, "", initial_json_path=initial_json_path)
    return app


# ── HTML template ────────────────────────────────────────────────────────────

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>VLM Eval Leaderboard</title>
<style>
:root{
  --bg:#f5f6f8;--card:#fff;--text:#24292f;--muted:#656d76;--border:#d0d7de;
  --accent:#0969da;--accent-bg:#ddf4ff;--hover:#f6f8fa;
  --err-hi-bg:#ffcccc;--err-hi:#cc0000;--err-w-bg:#fff3cd;--err-w:#856404;
  --ok-bg:#d4edda;--ok:#155724;
}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,sans-serif;
     background:var(--bg);color:var(--text);font-size:14px;line-height:1.5}

/* Header */
.hdr{background:var(--card);padding:18px 28px;border-bottom:1px solid var(--border);
     display:flex;align-items:baseline;gap:16px;flex-wrap:wrap}
.hdr h1{font-size:22px;font-weight:700}
.hdr .st{color:var(--muted);font-size:13px}

/* Tabs */
.tabs{display:flex;background:var(--card);border-bottom:2px solid var(--border);padding:0 28px}
.tab{padding:10px 22px;cursor:pointer;font-weight:500;font-size:14px;
     border-bottom:2px solid transparent;margin-bottom:-2px;user-select:none}
.tab:hover{background:var(--accent-bg)}
.tab.active{color:var(--accent);border-bottom-color:var(--accent)}

/* Main content */
.wrap{padding:20px 28px;max-width:100%}
.panel{display:none}.panel.active{display:block}

/* Collapsible dataset selector */
details.ds-box{background:var(--card);border:1px solid var(--border);
               border-radius:8px;margin-bottom:16px}
details.ds-box summary{padding:12px 18px;cursor:pointer;font-weight:600;
                       font-size:14px;list-style:none;display:flex;
                       align-items:center;justify-content:space-between;user-select:none}
details.ds-box summary::before{content:'▶';margin-right:8px;font-size:10px;
                                transition:transform .15s}
details.ds-box[open] summary::before{transform:rotate(90deg)}
.ds-body{padding:4px 18px 14px}
.ds-grp{margin-bottom:10px}
.ds-grp-hd{font-weight:600;font-size:13px;color:var(--accent);
            margin-bottom:4px;display:flex;align-items:center;gap:8px}
.ds-grp-hd .g-btns{display:flex;gap:4px}
.ds-grp-hd .g-btns button{font-size:10px;padding:1px 6px;border:1px solid var(--border);
                            border-radius:3px;background:var(--card);cursor:pointer}
.ds-grp-hd .g-btns button:hover{background:var(--accent-bg)}
.ds-items{display:flex;flex-wrap:wrap;gap:5px}
.ds-items label{display:flex;align-items:center;gap:3px;padding:3px 8px;
                background:var(--bg);border:1px solid var(--border);border-radius:4px;
                font-size:12px;cursor:pointer;transition:all .12s;white-space:nowrap}
.ds-items label:hover{border-color:var(--accent);background:var(--accent-bg)}
.ds-items label.on{background:var(--accent-bg);border-color:var(--accent)}
.ds-items input{accent-color:var(--accent)}

.ds-actions{display:flex;gap:8px;padding:10px 18px 14px;border-top:1px solid var(--border)}

/* Controls bar */
.ctrl{display:flex;flex-wrap:wrap;gap:14px;align-items:center;
      background:var(--card);border:1px solid var(--border);border-radius:8px;
      padding:10px 18px;margin-bottom:12px;font-size:13px}
.ctrl label{font-weight:500}
.ctrl input[type=text],.ctrl select,.ctrl textarea{
  padding:5px 8px;border:1px solid var(--border);border-radius:4px;font-size:13px}
.ctrl input[type=range]{width:110px;vertical-align:middle}
.ctrl .sep{width:1px;height:24px;background:var(--border)}

/* Legend */
.legend{display:flex;gap:6px;margin-bottom:10px;flex-wrap:wrap}
.legend span{padding:3px 10px;border-radius:4px;font-size:11px;font-weight:500}
.lg-ok{background:var(--ok-bg);color:var(--ok)}
.lg-w{background:var(--err-w-bg);color:var(--err-w)}
.lg-h{background:var(--err-hi-bg);color:var(--err-hi);font-weight:700}

/* Table */
.tbl-wrap{overflow:auto;background:var(--card);border:1px solid var(--border);
          border-radius:8px;max-height:calc(100vh - 120px)}
table{border-collapse:collapse;width:100%;font-size:12.5px}
thead{position:sticky;top:0;z-index:10}
th{background:#f1f3f5;padding:7px 10px;text-align:left;border-bottom:2px solid var(--border);
   white-space:nowrap;font-weight:600;cursor:pointer;user-select:none;font-size:12px}
th:hover{background:#e2e6ea}
th .arrow{font-size:9px;margin-left:3px;color:var(--muted)}
td{padding:5px 10px;border-bottom:1px solid #eee;white-space:nowrap}
tr:hover td{background:var(--hover)}
td.hi{background:var(--err-hi-bg);color:var(--err-hi);font-weight:700}
td.wr{background:var(--err-w-bg);color:var(--err-w)}
tr:hover td.hi{background:#ffbbbb}
tr:hover td.wr{background:#ffedaa}
td.md{font-weight:500;position:sticky;left:0;background:var(--card);z-index:5;
      border-right:1px solid var(--border)}
tr:hover td.md{background:var(--hover)}
th.md{position:sticky;left:0;z-index:12;border-right:1px solid var(--border)}

/* Buttons */
.btn{padding:5px 12px;border-radius:4px;border:1px solid var(--border);
     background:var(--card);cursor:pointer;font-size:12px}
.btn:hover{background:var(--accent-bg);border-color:var(--accent)}
.btn-p{background:var(--accent);color:#fff;border-color:var(--accent)}
.btn-p:hover{background:#0558b7}

/* Tooltip */
#tt{display:none;position:fixed;z-index:9999;background:var(--card);
    border:1px solid var(--border);border-radius:8px;
    box-shadow:0 6px 24px rgba(0,0,0,.14);padding:14px 16px;
    max-width:420px;max-height:80vh;overflow-y:auto;font-size:12.5px;
    pointer-events:none;line-height:1.6}
#tt .th{font-weight:700;font-size:14px;margin-bottom:6px;padding-bottom:6px;
        border-bottom:1px solid var(--border)}
#tt .sec{margin-bottom:5px}
#tt .sl{font-weight:600;color:var(--muted);font-size:11px;text-transform:uppercase;
        margin-bottom:1px}
#tt .kv{display:flex;justify-content:space-between;gap:10px}
#tt .k{color:var(--muted)}
#tt .v{font-weight:500;text-align:right;font-variant-numeric:tabular-nums}
#tt .sub{margin-left:14px}
#tt .err-hi{color:var(--err-hi);font-weight:700}
#tt .err-w{color:var(--err-w)}

.hidden{display:none}
.load-strip{background:var(--card);border-bottom:1px solid var(--border);padding:12px 28px;
            display:flex;flex-wrap:wrap;gap:12px;align-items:flex-end;font-size:13px}
.load-strip label{display:flex;flex-direction:column;gap:4px;font-weight:500;color:var(--text)}
.load-strip input[type=text]{min-width:220px;padding:6px 10px;border:1px solid var(--border);border-radius:6px}
.load-strip input[type=file]{max-width:240px;font-size:12px}
.load-strip .lb-msg{flex:1;min-width:200px;color:var(--muted);font-size:12px}
.load-strip .lb-err{color:var(--err-hi);font-weight:600}
</style>
</head>
<body>

<div class="load-strip">
  <label>本机路径
    <input type="text" id="lb-path" placeholder="/path/to/summarize.json" />
  </label>
  <label>Web URL
    <input type="text" id="lb-url" placeholder="https://…/summarize.json" value="{{ default_summarize_url }}" />
  </label>
  <label>上传 JSON
    <input type="file" id="lb-file" accept=".json,application/json" />
  </label>
  <button class="btn btn-p" type="button" onclick="loadSummarize()">加载</button>
  <span class="lb-msg" id="lb-msg">启动时会尝试从默认 TOS URL 加载；也可在上方改路径、URL 或上传后点「加载」。命令行 <code>--data</code> 可指定本地文件并跳过默认 URL。</span>
</div>

<div class="hdr">
  <h1>🏆 VLM Evaluation Leaderboard</h1>
  <span class="st" id="stats"></span>
</div>

<div class="tabs">
  <div class="tab active" onclick="switchTab('main')">📊 Main Leaderboard</div>
  <div class="tab" onclick="switchTab('detail')">🔍 Dataset Details</div>
</div>

<div class="wrap">
<!-- ── Tab 1: Main ──────────────────────────────────────────── -->
<div class="panel active" id="p-main">
  <details class="ds-box" open>
    <summary><span>Dataset Selection</span><span id="sel-count" style="font-weight:400;color:var(--muted);font-size:12px"></span></summary>
    <div class="ds-body" id="ds-body"></div>
    <div class="ds-actions">
      <button class="btn" onclick="dsAll(true)">Select All</button>
      <button class="btn" onclick="dsAll(false)">Clear All</button>
      <button class="btn btn-p" onclick="dsDefault()">Reset Default</button>
    </div>
  </details>

  <div class="ctrl">
    <label>Average:
      <select id="avg-mode" onchange="render()">
        <option value="simple">Simple Average</option>
        <option value="weighted">Weighted Average</option>
      </select>
    </label>
    <div id="wt-wrap" class="hidden">
      <label>Weights JSON:
        <input type="text" id="wt-json" style="width:260px"
               placeholder='{"MMStar":2,"AI2D_TEST":-0.5}' oninput="render()">
      </label>
    </div>
    <div class="sep"></div>
    <label>Error Threshold:
      <input type="range" id="thr" min="0" max="1" step="0.005" value="0.05"
             oninput="document.getElementById('thr-v').textContent=this.value;render()">
      <span id="thr-v">0.05</span>
    </label>
    <div class="sep"></div>
    <label>Filter Model:
      <input type="text" id="mfilter" placeholder="substring…" oninput="render()">
    </label>
  </div>

  <div class="legend">
    <span class="lg-ok">✓ Normal</span>
    <span class="lg-w">⚠ Warn (≥ thr/2)</span>
    <span class="lg-h">✗ High Error (≥ thr)</span>
  </div>
  <div class="tbl-wrap"><table id="tbl-main"><thead></thead><tbody></tbody></table></div>
</div>

<!-- ── Tab 2: Dataset Details ───────────────────────────────── -->
<div class="panel" id="p-detail">
  <div class="ctrl">
    <label>Dataset:
      <select id="ds-sel" onchange="renderDetail()" style="min-width:200px"></select>
    </label>
    <div class="sep"></div>
    <label>Error Threshold:
      <input type="range" id="thr2" min="0" max="1" step="0.005" value="0.05"
             oninput="document.getElementById('thr2-v').textContent=this.value;renderDetail()">
      <span id="thr2-v">0.05</span>
    </label>
  </div>
  <div class="legend">
    <span class="lg-ok">✓ Normal</span>
    <span class="lg-w">⚠ Warn (≥ thr/2)</span>
    <span class="lg-h">✗ High Error (≥ thr)</span>
  </div>
  <div class="tbl-wrap"><table id="tbl-detail"><thead></thead><tbody></tbody></table></div>
</div>
</div>

<div id="tt"></div>

<script>
const API_ROOT = {{ api_root_json | safe }};
let D = {{ data_json | safe }};
let MODELS, DATASETS, GROUPS, E;
function bindData(){
  MODELS = D.models;
  DATASETS = D.datasets;
  GROUPS = D.groups;
  E = D.entries;
}
bindData();
let selected = new Set(D.default_selected || []);
let sortCol = 'Avg Score', sortAsc = false;
let sortCol2 = 'Overall', sortAsc2 = false;

function refreshStats(){
  document.getElementById('stats').textContent =
    `${MODELS.length} Models · ${DATASETS.length} Datasets · ${Object.keys(E).length} Evaluations`;
}
refreshStats();

async function loadSummarize(){
  const pathEl = document.getElementById('lb-path');
  const urlEl = document.getElementById('lb-url');
  const fileEl = document.getElementById('lb-file');
  const msg = document.getElementById('lb-msg');
  const path = pathEl.value.trim();
  const url = urlEl.value.trim();
  msg.textContent = '加载中…';
  msg.className = 'lb-msg';
  let res;
  try{
    if(fileEl.files && fileEl.files.length){
      const fd = new FormData();
      fd.append('file', fileEl.files[0]);
      res = await fetch(API_ROOT + '/api/load', {method:'POST', body: fd});
    } else if(url){
      res = await fetch(API_ROOT + '/api/load', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({url}),
      });
    } else if(path){
      res = await fetch(API_ROOT + '/api/load', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify({path}),
      });
    } else {
      msg.innerHTML = '<span class="lb-err">请填写本机路径或 URL，或选择文件。</span>';
      return;
    }
    const j = await res.json();
    if(!j.ok){
      msg.innerHTML = '<span class="lb-err">' + esc(String(j.error||'未知错误')).replace(/\n/g,'<br/>') + '</span>';
      return;
    }
    D = j.data;
    bindData();
    selected = new Set(D.default_selected || []);
    pathEl.value = '';
    urlEl.value = '';
    fileEl.value = '';
    buildCheckboxes();
    initDetailDropdown();
    sortCol = 'Avg Score'; sortAsc = false;
    sortCol2 = 'Overall'; sortAsc2 = false;
    render();
    renderDetail();
    refreshStats();
    msg.textContent = '已加载 summarize 数据。';
  }catch(e){
    msg.innerHTML = '<span class="lb-err">' + esc(String(e)) + '</span>';
  }
}

/* ── Tabs ─────────────────────────────────────────────────── */
function switchTab(id){
  document.querySelectorAll('.tab').forEach((t,i)=>t.classList.toggle('active',
    (id==='main'?i===0:i===1)));
  document.getElementById('p-main').classList.toggle('active',id==='main');
  document.getElementById('p-detail').classList.toggle('active',id==='detail');
}

/* ── Dataset selector ─────────────────────────────────────── */
function buildCheckboxes(){
  const body=document.getElementById('ds-body');
  let html='';
  const order = Object.keys(GROUPS);
  for(const gname of order){
    const ds=GROUPS[gname];
    html+=`<div class="ds-grp"><div class="ds-grp-hd">${esc(gname)} (${ds.length})
      <span class="g-btns">
        <button onclick="grpSel('${esc(gname)}',true)">all</button>
        <button onclick="grpSel('${esc(gname)}',false)">none</button>
      </span></div><div class="ds-items">`;
    for(const d of ds){
      const chk=selected.has(d)?'checked':'';
      const on=selected.has(d)?' on':'';
      html+=`<label class="${on}" id="lbl-${d}"><input type="checkbox" value="${esc(d)}"
        ${chk} onchange="toggleDs(this)"> ${esc(d)}</label>`;
    }
    html+='</div></div>';
  }
  body.innerHTML=html;
  updCount();
}

function toggleDs(cb){
  if(cb.checked) selected.add(cb.value); else selected.delete(cb.value);
  cb.parentElement.classList.toggle('on',cb.checked);
  updCount(); render();
}
function grpSel(gname,on){
  for(const d of GROUPS[gname]){
    if(on) selected.add(d); else selected.delete(d);
    const lbl=document.getElementById('lbl-'+d);
    if(lbl){lbl.classList.toggle('on',on); lbl.querySelector('input').checked=on;}
  }
  updCount(); render();
}
function dsAll(on){
  for(const d of DATASETS){
    if(on) selected.add(d); else selected.delete(d);
    const lbl=document.getElementById('lbl-'+d);
    if(lbl){lbl.classList.toggle('on',on); lbl.querySelector('input').checked=on;}
  }
  updCount(); render();
}
function dsDefault(){
  selected=new Set(D.default_selected || []);
  document.querySelectorAll('.ds-items input').forEach(cb=>{
    cb.checked=selected.has(cb.value);
    cb.parentElement.classList.toggle('on',cb.checked);
  });
  updCount(); render();
}
function updCount(){
  document.getElementById('sel-count').textContent=`(${selected.size} / ${DATASETS.length} selected)`;
}

/* ── Helpers ──────────────────────────────────────────────── */
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
function fmt(v){return v==null?'—':(typeof v==='number'?v.toFixed(2):String(v));}
function maxErr(e){return Math.max(e.resp_err||0, e.judge_err||0);}
function errCls(er,thr){return er>=thr?'hi':er>=thr/2?'wr':'';}
function parseWt(){
  try{return JSON.parse(document.getElementById('wt-json').value||'{}')}
  catch(e){return {}}
}

/* ── Main table ───────────────────────────────────────────── */
function render(){
  const mode=document.getElementById('avg-mode').value;
  document.getElementById('wt-wrap').classList.toggle('hidden',mode!=='weighted');
  const thr=parseFloat(document.getElementById('thr').value);
  const filt=document.getElementById('mfilter').value.toLowerCase().trim();
  const wt=mode==='weighted'?parseWt():null;
  const sel=[...selected].sort();
  if(!sel.length){
    document.querySelector('#tbl-main thead').innerHTML='';
    document.querySelector('#tbl-main tbody').innerHTML='<tr><td>No datasets selected</td></tr>';
    return;
  }

  let rows=[];
  for(const m of MODELS){
    if(filt && !m.toLowerCase().includes(filt)) continue;
    let scores={}, missing=false;
    for(const d of sel){
      const e=E[m+'\t'+d];
      if(e && e.overall!=null){scores[d]=e.overall;}
      else{missing=true;}
    }
    let avg=null;
    if(!missing && sel.length){
      if(wt){
        let num=0,den=0;
        for(const d in scores){num+=(wt[d]??1)*scores[d]; den+=(wt[d]??1);}
        avg=Math.abs(den)>1e-9?num/den:null;
      } else {
        let s=0; for(const d in scores) s+=scores[d]; avg=s/sel.length;
      }
    }
    rows.push({model:m, avg:avg, scores:scores});
  }

  const col=sortCol, asc=sortAsc;
  rows.sort((a,b)=>{
    let va,vb;
    if(col==='Model'){va=a.model;vb=b.model;return asc?va.localeCompare(vb):vb.localeCompare(va);}
    if(col==='Avg Score'){va=a.avg;vb=b.avg;}
    else{va=a.scores[col]??null;vb=b.scores[col]??null;}
    if(va==null&&vb==null)return 0;if(va==null)return 1;if(vb==null)return -1;
    return asc?va-vb:vb-va;
  });

  let hh='<tr><th onclick="setSort(\'Model\')" class="md">Model'+sa('Model')+'</th>';
  hh+='<th onclick="setSort(\'Avg Score\')">Avg Score'+sa('Avg Score')+'</th>';
  for(const d of sel) hh+='<th onclick="setSort(\''+esc(d)+'\')">'+esc(d)+sa(d)+'</th>';
  hh+='</tr>';
  document.querySelector('#tbl-main thead').innerHTML=hh;

  let bb='';
  rows.forEach((r,i)=>{
    bb+='<tr><td class="md">'+esc(r.model)+'</td>';
    bb+='<td>'+fmt(r.avg!=null?Math.round(r.avg*100)/100:null)+'</td>';
    for(const d of sel){
      const v=r.scores[d]??null;
      const e=E[r.model+'\t'+d];
      const cl=e?errCls(maxErr(e),thr):'';
      bb+='<td class="'+cl+'" data-m="'+esc(r.model)+'" data-d="'+esc(d)+'"'
         +' onmouseenter="showTT(event)" onmousemove="moveTT(event)" onmouseleave="hideTT()">'
         +fmt(v!=null?Math.round(v*100)/100:null)+'</td>';
    }
    bb+='</tr>';
  });
  document.querySelector('#tbl-main tbody').innerHTML=bb;
}
function sa(col){
  if(col!==sortCol)return'<span class="arrow"> ⇅</span>';
  return'<span class="arrow">'+(sortAsc?' ▲':' ▼')+'</span>';
}
function setSort(col){
  if(sortCol===col) sortAsc=!sortAsc; else{sortCol=col;sortAsc=false;}
  render();
}

/* ── Detail table ─────────────────────────────────────────── */
function initDetailDropdown(){
  const sel=document.getElementById('ds-sel');
  sel.innerHTML=DATASETS.map(d=>'<option>'+esc(d)+'</option>').join('');
}

function renderDetail(){
  const ds=document.getElementById('ds-sel').value;
  const thr=parseFloat(document.getElementById('thr2').value);
  if(!ds){return;}

  let fgSet=new Set();
  for(const m of MODELS){
    const e=E[m+'\t'+ds]; if(!e)continue;
    for(const k of Object.keys(e.rating||{})) if(k.toLowerCase()!=='overall') fgSet.add(k);
  }
  let fgCols=[...fgSet].sort();

  function flatVal(rating,k){
    const v=rating[k];
    if(v==null)return null;
    if(typeof v==='object'){
      if(v.overall!=null)return v.overall;
      if(v.Overall!=null)return v.Overall;
      const nums=Object.values(v).filter(x=>typeof x==='number');
      return nums.length?nums.reduce((a,b)=>a+b,0)/nums.length:null;
    }
    return typeof v==='number'?v:null;
  }

  let rows=[];
  for(const m of MODELS){
    const e=E[m+'\t'+ds]; if(!e)continue;
    let row={model:m,overall:e.overall,resp:e.resp_err*100,judge:e.judge_err*100,fg:{}};
    for(const c of fgCols) row.fg[c]=flatVal(e.rating||{},c);
    rows.push(row);
  }

  const col=sortCol2,asc=sortAsc2;
  rows.sort((a,b)=>{
    let va,vb;
    if(col==='Model'){va=a.model;vb=b.model;return asc?va.localeCompare(vb):vb.localeCompare(va);}
    if(col==='Overall'){va=a.overall;vb=b.overall;}
    else if(col==='Resp Err%'){va=a.resp;vb=b.resp;}
    else if(col==='Judge Err%'){va=a.judge;vb=b.judge;}
    else{va=a.fg[col]??null;vb=b.fg[col]??null;}
    if(va==null&&vb==null)return 0;if(va==null)return 1;if(vb==null)return -1;
    return asc?va-vb:vb-va;
  });

  function sa2(c){
    if(c!==sortCol2)return'<span class="arrow"> ⇅</span>';
    return'<span class="arrow">'+(sortAsc2?' ▲':' ▼')+'</span>';
  }

  let hh='<tr><th onclick="setSort2(\'Model\')" class="md">Model'+sa2('Model')+'</th>'
    +'<th onclick="setSort2(\'Overall\')">Overall'+sa2('Overall')+'</th>'
    +'<th onclick="setSort2(\'Resp Err%\')">Resp Err%'+sa2('Resp Err%')+'</th>'
    +'<th onclick="setSort2(\'Judge Err%\')">Judge Err%'+sa2('Judge Err%')+'</th>';
  for(const c of fgCols) hh+='<th onclick="setSort2(\''+esc(c)+'\')">'+esc(c)+sa2(c)+'</th>';
  hh+='</tr>';
  document.querySelector('#tbl-detail thead').innerHTML=hh;

  let bb='';
  rows.forEach(r=>{
    const e=E[r.model+'\t'+ds];
    const er=e?maxErr(e):0;
    const scCl=errCls(er,thr);
    bb+='<tr><td class="md">'+esc(r.model)+'</td>';
    bb+='<td class="'+scCl+'" data-m="'+esc(r.model)+'" data-d="'+esc(ds)+'"'
       +' onmouseenter="showTT(event)" onmousemove="moveTT(event)" onmouseleave="hideTT()">'
       +fmt(r.overall!=null?Math.round(r.overall*100)/100:null)+'</td>';
    bb+='<td>'+fmt(r.resp)+'</td><td>'+fmt(r.judge)+'</td>';
    for(const c of fgCols){
      const v=r.fg[c];
      bb+='<td class="'+scCl+'" data-m="'+esc(r.model)+'" data-d="'+esc(ds)+'"'
         +' onmouseenter="showTT(event)" onmousemove="moveTT(event)" onmouseleave="hideTT()">'
         +fmt(v!=null?Math.round(v*100)/100:null)+'</td>';
    }
    bb+='</tr>';
  });
  document.querySelector('#tbl-detail tbody').innerHTML=bb;
}
function setSort2(col){
  if(sortCol2===col) sortAsc2=!sortAsc2; else{sortCol2=col;sortAsc2=false;}
  renderDetail();
}

/* ── Tooltip ──────────────────────────────────────────────── */
function showTT(ev){
  const td=ev.currentTarget;
  const m=td.dataset.m, d=td.dataset.d;
  const e=E[m+'\t'+d];
  if(!e)return;
  const tt=document.getElementById('tt');

  let h='<div class="th">'+esc(m)+' — '+esc(d)+'</div>';
  h+='<div class="sec"><div class="sl">Summary</div>';
  h+='<div class="kv"><span class="k">Overall</span><span class="v">'+fmt(e.overall)+'</span></div>';
  const er=maxErr(e);
  const eCl=er>=0.05?'err-hi':er>=0.025?'err-w':'';
  h+='<div class="kv"><span class="k">Response Err</span><span class="v '+eCl+'">'
    +(e.resp_err*100).toFixed(2)+'%</span></div>';
  h+='<div class="kv"><span class="k">Judge Err</span><span class="v '+eCl+'">'
    +(e.judge_err*100).toFixed(2)+'%</span></div>';
  if(e.ts){
    const dt=new Date(e.ts*1000);
    h+='<div class="kv"><span class="k">Timestamp</span><span class="v">'
      +dt.toLocaleString()+'</span></div>';
  }
  h+='</div>';

  const rat=e.rating;
  if(rat && Object.keys(rat).length>0){
    h+='<div class="sec"><div class="sl">Scores</div>';
    h+=renderRating(rat);
    h+='</div>';
  }
  tt.innerHTML=h;
  tt.style.display='block';
  posTT(ev);
}
function renderRating(obj){
  let h='';
  for(const[k,v]of Object.entries(obj)){
    if(typeof v==='object'&&v!==null){
      const ov=v.overall??v.Overall??null;
      h+='<div class="kv"><span class="k" style="font-weight:600">'+esc(k)+'</span>'
        +'<span class="v">'+(ov!=null?Number(ov).toFixed(2):'')+'</span></div>';
      for(const[sk,sv]of Object.entries(v)){
        if(sk.toLowerCase()==='overall')continue;
        if(typeof sv==='number')
          h+='<div class="kv sub"><span class="k">'+esc(sk)+'</span>'
            +'<span class="v">'+sv.toFixed(2)+'</span></div>';
      }
    }else if(typeof v==='number'){
      h+='<div class="kv"><span class="k">'+esc(k)+'</span>'
        +'<span class="v">'+v.toFixed(2)+'</span></div>';
    }
  }
  return h;
}
function moveTT(ev){posTT(ev);}
function hideTT(){document.getElementById('tt').style.display='none';}
function posTT(ev){
  const tt=document.getElementById('tt');
  const r=tt.getBoundingClientRect();
  let x=ev.clientX+14, y=ev.clientY+14;
  if(x+r.width>window.innerWidth) x=ev.clientX-r.width-14;
  if(y+r.height>window.innerHeight) y=ev.clientY-r.height-14;
  if(x<0)x=4; if(y<0)y=4;
  tt.style.left=x+'px'; tt.style.top=y+'px';
}

/* ── Init ─────────────────────────────────────────────────── */
buildCheckboxes();
initDetailDropdown();
render();
renderDetail();
</script>
</body>
</html>"""

# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="VLM Evaluation Leaderboard (Flask)")
    p.add_argument(
        "--data",
        default=None,
        help="Optional path to summarize.json (preloaded at startup; UI can reload)",
    )
    p.add_argument("--port", type=int, default=7865)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    app = create_leaderboard_app(initial_json_path=args.data)
    if _leaderboard_state["app_data"]:
        ad = _leaderboard_state["app_data"]
        data_path = (
            os.path.abspath(os.path.expanduser(args.data)) if args.data else None
        )
        if data_path and os.path.isfile(data_path):
            src = f"file {data_path}"
        else:
            src = f"default URL {DEFAULT_SUMMARIZE_JSON_URL}"
        print(
            f"Loaded {len(ad['models'])} models, "
            f"{len(ad['datasets'])} datasets, "
            f"{len(ad['entries'])} entries ({src})"
        )
    else:
        print(
            "No leaderboard data loaded (default URL failed). "
            "Use the UI or --data to load summarize.json."
        )
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
