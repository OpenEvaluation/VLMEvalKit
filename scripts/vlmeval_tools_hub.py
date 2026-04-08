#!/usr/bin/env python3
"""Unified entry for VLMEvalKit web tools (leaderboard, data browser, eval result browser).

Run from the repository root::

    python scripts/vlmeval_tools_hub.py [--port 7860]

Each tool stays implemented in its own module; this file only composes them as
separate URL prefixes and a small launcher page with tabs (iframes).

- Leaderboard: by default loads summarize JSON from the TOS URL at startup;
  ``--leaderboard-data`` preloads from a local file instead (if the file exists).
- Eval result browser: default results root is ``~/mmeval``; override with
  ``--eval-root`` (same semantics as ``eval_result_browser.py --root``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

from data_browser import register_data_browser
from eval_result_browser import register_eval_result_browser
from flask import Flask, render_template_string
from leaderboard import register_leaderboard

PREFIX_LEADERBOARD = "/leaderboard"
PREFIX_DATA_BROWSER = "/data_browser"
PREFIX_EVAL_RESULTS = "/eval_results"

HUB_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VLMEvalKit · 工具集</title>
<style>
:root{--bg:#f1f5f9;--card:#fff;--border:#cbd5e1;--text:#0f172a;--muted:#64748b;--accent:#0f8ecf;--accent2:#0969da}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--text);height:100vh;display:flex;flex-direction:column}
.top{background:var(--card);border-bottom:1px solid var(--border);padding:10px 18px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;flex-shrink:0}
.top h1{font-size:1.05rem;font-weight:700}
.top .sub{font-size:.78rem;color:var(--muted);margin-left:auto}
.tabs{display:flex;gap:4px;flex-wrap:wrap}
.tabs button{border:1px solid var(--border);background:var(--card);padding:7px 14px;border-radius:8px;font-size:.82rem;font-weight:600;cursor:pointer;color:var(--text)}
.tabs button:hover{background:#f8fafc;border-color:#94a3b8}
.tabs button.on{background:var(--accent);color:#fff;border-color:var(--accent)}
.frame-wrap{flex:1;min-height:0;background:#e2e8f0}
iframe{width:100%;height:100%;border:none;display:block;background:var(--card)}
</style>
</head>
<body>
<div class="top">
  <h1>VLMEvalKit 工具集</h1>
  <div class="tabs" id="tabs"></div>
  <span class="sub">各工具在独立子路径中运行；状态互不共享。</span>
</div>
<div class="frame-wrap">
  <iframe id="tool-frame" title="tool"></iframe>
</div>
<script>
const TOOLS = {{ tools_json | safe }};
const frame = document.getElementById('tool-frame');
const tabWrap = document.getElementById('tabs');
let active = 0;
function selectTab(i){
  active = i;
  TOOLS.forEach((t, j) => {
    const b = tabWrap.children[j];
    if (b) b.classList.toggle('on', j === i);
  });
  frame.src = TOOLS[i].src;
}
TOOLS.forEach((t, i) => {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = t.label;
  b.onclick = () => selectTab(i);
  tabWrap.appendChild(b);
});
selectTab(0);
</script>
</body>
</html>"""


def create_hub_app(
    *,
    leaderboard_data: str | None = None,
    eval_default_root: str = "",
) -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False

    register_leaderboard(
        app,
        PREFIX_LEADERBOARD,
        initial_json_path=leaderboard_data,
    )
    register_data_browser(app, PREFIX_DATA_BROWSER)
    register_eval_result_browser(
        app,
        PREFIX_EVAL_RESULTS,
        default_root=eval_default_root,
    )

    tools = [
        {"label": "Leaderboard", "src": f"{PREFIX_LEADERBOARD}/"},
        {"label": "数据集浏览器", "src": f"{PREFIX_DATA_BROWSER}/"},
        {"label": "评测结果浏览器", "src": f"{PREFIX_EVAL_RESULTS}/"},
    ]

    @app.route("/")
    def hub_index():
        return render_template_string(
            HUB_HTML,
            tools_json=json.dumps(tools, ensure_ascii=False),
        )

    return app


def main():
    p = argparse.ArgumentParser(description="VLMEvalKit unified web tools hub")
    p.add_argument(
        "--leaderboard-data",
        default=None,
        help="Optional local summarize.json (if set and valid, skips default TOS URL)",
    )
    p.add_argument(
        "--eval-root",
        default="",
        help="Eval results root (default when omitted: ~/mmeval)",
    )
    p.add_argument("--host", default=os.environ.get("FLASK_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(os.environ.get("FLASK_PORT", "7860")))
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    app = create_hub_app(
        leaderboard_data=args.leaderboard_data,
        eval_default_root=args.eval_root,
    )
    print(f"\n  VLMEvalKit Tools Hub → http://{args.host}:{args.port}/\n")
    print(f"    Leaderboard:        {PREFIX_LEADERBOARD}/")
    print(f"    Data browser:       {PREFIX_DATA_BROWSER}/")
    print(f"    Eval result browser:{PREFIX_EVAL_RESULTS}/\n")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
