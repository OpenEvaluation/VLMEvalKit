import base64
import json
import os
import os.path as osp
import subprocess
import threading
import time
from pathlib import Path

from huggingface_hub import snapshot_download

from ...smp import *
from .video_base import VideoBaseDataset
from .utils.webvr_capture import (
    default_record_args,
    extract_web_page_code,
    has_video_for_html,
    record_task,
)

REPLICATE_VIDEO_PROMPT = (
    "Act as an expert Full-Stack Web Developer and Senior Motion Designer. "
    "Your goal is to reverse-engineer the provided video into a pixel-perfect, interactive web implementation.\n\n"
    "### Task Guidelines:\n"
    "1. **Visual Analysis**: Deconstruct the video to identify exact typography, color schemes (hex codes), "
    "spacing, and component hierarchy.\n"
    "2. **Layout**: Use semantic HTML5 and modern CSS (Flexbox/Grid). The result must be responsive and "
    "visually indistinguishable from the video frames.\n"
    "3. **Motion & Interaction**:\n"
    "    - Replicate all animations: hover states, scroll-triggered reveals, and micro-interactions.\n"
    "    - Match the 'easing' and 'duration' of transitions (e.g., cubic-bezier curves).\n"
    "    - Use CSS Animations, GSAP, or Framer Motion for high-fidelity motion.\n"
    "4. **Assets**: Use high-quality placeholders from Unsplash or Lucide icons if specific assets are not extractable.\n\n"  # noqa: E501
    "### Technical Constraints:\n"
    "- Provide a SINGLE, self-contained file unless otherwise specified.\n"
    "- Ensure all external libraries (e.g., Tailwind CSS, Google Fonts, GSAP) are linked via reliable CDNs.\n"
    "- You may use any modern front-end technology stack, including HTML, CSS, JavaScript, React, or similar frameworks.\n\n"  # noqa: E501
    "## Output Format\n\n"
    "Wrap the entire implementation inside the following custom tags:\n"
    "<web_page_code>\n"
    "[Complete, self-contained front-end code including styles and scripts]\n"
    "</web_page_code>\n"
)

JUDGE_SYSTEM_PROMPT = (
    "You are an expert Full-Stack Visual QA Engineer and Code Auditor. "
    "Your task is to evaluate a generated UI against a strict visual rubric.\n"
    "### Context\n"
    "You will be provided with:\n"
    "1. A **Video** showing the visual rendering of the webpage.\n"
    "2. The **Source Code** (HTML/CSS/JS) used to generate the page.\n"
    "3. A **Rubric** (in JSON format) containing atomic Yes/No questions about the UI.\n"
    "### Task\n"
    "Evaluate every question in the rubric. You MUST strictly follow this visual-first hierarchy:\n"
    "* **Primary Truth (Visuals)**: The Video is your absolute primary source of truth. "
    "Evaluate layout, overall appearance, aesthetics, and animations based SOLELY on what is visible. "
    "What the user actually sees is all that matters.\n"
    "* **Fallback Verification (Code)**: Use the Source Code ONLY as a fallback to verify exact details "
    "that cannot be judged purely by video (e.g., exact HEX color codes, specific font-family names, "
    "or unseen interactive states like `hover` effects). Do NOT use the code to override a poor visual result.\n"
    "### Critical Guidelines\n"
    "1. **Zero Tolerance for Rendering Failures**: If the video displays a nearly blank screen, severe layout breakage, "  # noqa: E501
    "overlapping unreadable elements, or clearly missing CSS styling, you MUST grade the aesthetic and layout criteria as `false`.\n"  # noqa: E501
    "2. **Visual Precedence**: If the code contains an implementation, but it is invisible, broken, or visually poor "  # noqa: E501
    "in the video, it is a FAILURE. The Video always overrides the Code.\n"
    "3. **Exhaustive Evaluation**: You MUST evaluate every single criterion in the input rubric. Do not skip any.\n"
    "4. **Binary Judgment**: Determine if the criterion is completely met (`true`) or not (`false`).\n"
    "5. **Factual Reasoning**: Write a concise `reason`. Explicitly state what you observed in the **video** first. "
    "Only mention the code if it was necessary to verify an invisible or ambiguous detail.\n"
    "### Output Format\n"
    "1. Output ONLY a valid JSON object.\n"
    "2. WRAP the JSON content strictly between `<evaluation>` and `</evaluation>` tags.\n"
    "3. Your output JSON must mirror the exact category structure of the input rubric.\n"
    "4. Replace the original criterion strings with an object containing `criterion`, `met` (boolean), and `reason` (string).\n"  # noqa: E501
)

CATEGORY_NAMES = [
    "Global_Aesthetics",
    "Navigation_and_Footer",
    "Section_Specific_Layouts",
    "Interaction_and_Motion",
]

VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
}

_modelcard_client = None
_modelcard_init_lock = threading.Lock()


def _get_modelcard_client():
    global _modelcard_client
    if _modelcard_client is not None:
        return _modelcard_client
    with _modelcard_init_lock:
        if _modelcard_client is not None:
            return _modelcard_client
        from vlmeval.api.modelcard_api import ModelCardAPI

        _modelcard_client = ModelCardAPI(
            model_card_id="5gvgbr2mlb69789d1c",
            temperature=1.0,
            top_p=0.95,
            timeout=2400,
            retry=3,
            max_tokens=2**16,
            verbose=False,
        )
        return _modelcard_client


def _infer_via_modelcard(
    system_prompt, user_prompt, video_path=None, max_tokens=65536, temperature=1.0
):
    """Call kimi-k2.5 through vlmevalkit ModelCardAPI, with optional video."""
    client = _get_modelcard_client()

    if video_path is None or not Path(video_path).exists():
        message = [
            {"role": "system", "type": "text", "value": system_prompt},
            {"role": "user", "type": "text", "value": user_prompt},
        ]
        return client.generate(message, max_tokens=max_tokens, temperature=temperature)

    import copy as cp
    from vlmeval.api.seed_thirdparty.base import ModelSpec
    from vlmeval.api.seed_thirdparty.model import completion_query_dispatch

    video_bytes = Path(video_path).read_bytes()
    video_base64 = base64.b64encode(video_bytes).decode("utf-8")
    suffix = Path(video_path).suffix.lower()
    mime_type = VIDEO_MIME_TYPES.get(suffix, "video/mp4")

    oai_messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt},
                {
                    "type": "video_url",
                    "video_url": {"url": f"data:{mime_type};base64,{video_base64}"},
                },
            ],
        },
    ]

    eval_config = cp.deepcopy(client.eval_config)
    gen_param = {"max_tokens": max_tokens, "temperature": temperature}
    eval_config["external_api"]["generation_config"].update(gen_param)
    eval_config["external_api"]["http_timeout"] = client.timeout

    model_provider = client.model_card.model_provider
    model_spec = ModelSpec(
        name=client.model_card.name,
        model=client.model_card.name,
        config_dict=eval_config,
        provider=model_provider,
    )
    result, _, _ = completion_query_dispatch(model_spec, oai_messages)
    return result["choices"][0]["text"]


def _convert_webm_to_mp4(webm_path, mp4_path):
    if osp.exists(mp4_path) and osp.getsize(mp4_path) > 0:
        return mp4_path
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                webm_path,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                mp4_path,
            ],
            capture_output=True,
            timeout=120,
            check=True,
        )
        return mp4_path
    except Exception as e:
        logging.warning(f"ffmpeg conversion failed for {webm_path}: {e}")
        return webm_path


def _count_rubric_criteria(rubric):
    if isinstance(rubric, str):
        return 1
    if isinstance(rubric, list):
        return sum(_count_rubric_criteria(item) for item in rubric)
    if isinstance(rubric, dict):
        return sum(_count_rubric_criteria(v) for v in rubric.values())
    return 0


def _infer_category_from_check_id(check_id):
    normalized = (check_id or "").strip().lower().replace("-", "_")
    if not normalized:
        return None
    if normalized.startswith(("global", "ga_")):
        return "Global_Aesthetics"
    if normalized.startswith(("nav", "naf_", "header", "footer", "nf_")):
        return "Navigation_and_Footer"
    if normalized.startswith(
        ("section", "layout", "hero", "catalog", "lab", "ssl_", "sls_")
    ):
        return "Section_Specific_Layouts"
    if normalized.startswith(
        ("interaction", "motion", "iam_", "hover", "scroll", "im_")
    ):
        return "Interaction_and_Motion"
    if any(tok in normalized for tok in ("global", "aesthetic")):
        return "Global_Aesthetics"
    if any(tok in normalized for tok in ("navigation", "header", "footer", "menu")):
        return "Navigation_and_Footer"
    collapsed = normalized.replace("_", "")
    if (
        "ssl" in normalized
        or "sls" in normalized
        or collapsed.startswith("ssl")
        or collapsed.startswith("sls")
        or any(
            tok in normalized for tok in ("section", "layout", "hero", "catalog", "lab")
        )
    ):
        return "Section_Specific_Layouts"
    if any(
        tok in normalized
        for tok in ("interaction", "motion", "anim", "hover", "scroll", "transition")
    ):
        return "Interaction_and_Motion"
    return None


def _extract_checks_from_output(parsed, prefix=""):
    checks = []
    if isinstance(parsed, list):
        for i, item in enumerate(parsed, start=1):
            pfx = f"{prefix}.{i}" if prefix else f"c.{i}"
            if isinstance(item, dict) and "criterion" in item:
                met_raw = item.get("met", False)
                met = (
                    met_raw
                    if isinstance(met_raw, bool)
                    else str(met_raw).strip().lower() in {"1", "true", "yes", "met"}
                )
                checks.append(
                    {
                        "id": pfx,
                        "criterion": str(item.get("criterion", "")).strip(),
                        "met": met,
                        "evidence": str(item.get("reason", "")).strip(),
                    }
                )
            else:
                checks.extend(_extract_checks_from_output(item, pfx))
    elif isinstance(parsed, dict):
        for key, value in parsed.items():
            kpfx = f"{prefix}.{key}" if prefix else key
            checks.extend(_extract_checks_from_output(value, kpfx))
    return checks


def _normalize_judge_result(parsed, rubric):
    checks = parsed.get("checks") if isinstance(parsed, dict) else None
    normalized_checks = []

    if isinstance(checks, list):
        for i, item in enumerate(checks, start=1):
            if not isinstance(item, dict):
                continue
            cid = str(item.get("id", f"c.{i}")).strip() or f"c.{i}"
            met_raw = item.get("met", False)
            met = (
                met_raw
                if isinstance(met_raw, bool)
                else str(met_raw).strip().lower() in {"1", "true", "yes", "met"}
            )
            normalized_checks.append(
                {
                    "id": cid,
                    "criterion": str(item.get("criterion", "")).strip(),
                    "met": met,
                    "evidence": str(item.get("evidence", "")).strip(),
                }
            )

    if not normalized_checks and isinstance(parsed, dict):
        video_checks = _extract_checks_from_output(parsed)
        if video_checks:
            normalized_checks = video_checks

    total = len(normalized_checks) or _count_rubric_criteria(rubric)
    satisfied = sum(1 for c in normalized_checks if c["met"])
    score = (satisfied / total) if total > 0 else 0.0
    reason = str(parsed.get("reason", "")).strip() if isinstance(parsed, dict) else ""
    return {
        "checks": normalized_checks,
        "satisfied_count": satisfied,
        "total_count": total,
        "score": score,
        "reason": reason,
    }


def _parse_json_payload(text):
    import re

    content = (text or "").strip()
    # Strip code fences
    if content.startswith("```"):
        lines = content.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            content = "\n".join(lines[1:-1]).strip()

    if not content:
        raise ValueError("Empty evaluation result")

    try:
        return json.loads(content)
    except Exception:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(content):
        if ch not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(content[idx:])
            return obj
        except Exception:
            continue
    raise ValueError("Failed to parse JSON from judge output")


def _count_rubric_by_category(rubric):
    counts = {name: 0 for name in CATEGORY_NAMES}
    if not isinstance(rubric, dict):
        return counts
    for cat in CATEGORY_NAMES:
        counts[cat] = _count_rubric_criteria(rubric.get(cat))
    return counts


class WebVR(VideoBaseDataset):

    TYPE = "VQA"
    MODALITY = "VIDEO"
    DEFAULT_JUDGE = "kimi-k2.5-modelcard"

    def __init__(self, dataset="WebVR", nframe=0, fps=1):
        super().__init__(dataset=dataset, nframe=nframe, fps=fps)

    @classmethod
    def supported_datasets(cls):
        return ["WebVR"]

    def prepare_dataset(self, dataset_name="WebVR", repo_id="BroAlanTaps/WebVR"):
        lmu_root = LMUDataRoot()
        data_file = osp.join(lmu_root, f"{dataset_name}.tsv")
        video_root = osp.join(lmu_root, "WebVR_videos")
        rubric_file = osp.join(lmu_root, "WebVR_rubric.json")

        if osp.exists(data_file) and osp.exists(rubric_file) and osp.isdir(video_root):
            return dict(data_file=data_file, root=video_root)

        cache_path = get_cache_path(repo_id)
        if cache_path is None or not osp.exists(osp.join(cache_path, "rubric.jsonl")):
            cache_path = snapshot_download(repo_id=repo_id, repo_type="dataset")

        rubric_jsonl = osp.join(cache_path, "rubric.jsonl")
        input_json = osp.join(cache_path, "input_all_image_urls.json")
        test_dir = osp.join(cache_path, "test")

        with open(input_json, "r", encoding="utf-8") as f:
            input_data = json.load(f)

        rubric_map = {}
        with open(rubric_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                idx = str(row.get("idx") or row.get("line_index", "")).strip()
                if idx and row.get("rubric"):
                    rubric_map[idx] = row["rubric"]

        os.makedirs(video_root, exist_ok=True)

        rows = []
        sample_ids = sorted(
            input_data.keys(), key=lambda k: int(k) if k.isdigit() else k
        )
        for sid in sample_ids:
            sample_dir = osp.join(test_dir, sid)
            if not osp.isdir(sample_dir):
                logging.warning(f"WebVR: sample dir missing for {sid}")
                continue

            video_src = None
            for name in sorted(os.listdir(sample_dir)):
                if name.lower().endswith((".webm", ".mp4")) and "_recorded" in name:
                    video_src = osp.join(sample_dir, name)
                    break
            if video_src is None:
                for name in sorted(os.listdir(sample_dir)):
                    if name.lower().endswith((".webm", ".mp4")):
                        video_src = osp.join(sample_dir, name)
                        break
            if video_src is None:
                logging.warning(f"WebVR: no video found for sample {sid}")
                continue

            mp4_path = osp.join(video_root, f"{sid}.mp4")
            if video_src.lower().endswith(".mp4"):
                if not osp.exists(mp4_path):
                    import shutil

                    shutil.copy2(video_src, mp4_path)
            else:
                _convert_webm_to_mp4(video_src, mp4_path)

            if not osp.exists(mp4_path):
                logging.warning(f"WebVR: failed to create mp4 for sample {sid}")
                continue

            rows.append(
                {
                    "index": int(sid) if sid.isdigit() else sid,
                    "video": sid,
                    "question": REPLICATE_VIDEO_PROMPT,
                }
            )

        # Ground-truth recordings under HF cache (inference input only; judge uses rendered HTML video).
        self._video_source_map = {}
        for sid in sample_ids:
            sample_dir = osp.join(test_dir, sid)
            if osp.isdir(sample_dir):
                for name in sorted(os.listdir(sample_dir)):
                    if name.lower().endswith((".webm", ".mp4")) and "_recorded" in name:
                        self._video_source_map[sid] = osp.join(sample_dir, name)
                        break

        df = pd.DataFrame(rows)
        dump(df, data_file)

        dump(rubric_map, rubric_file)
        self._rubric_map = rubric_map
        self._rubric_file = rubric_file

        return dict(data_file=data_file, root=video_root)

    def _load_rubric_map(self):
        if hasattr(self, "_rubric_map") and self._rubric_map:
            return self._rubric_map
        rubric_file = osp.join(LMUDataRoot(), "WebVR_rubric.json")
        if osp.exists(rubric_file):
            self._rubric_map = load(rubric_file)
            return self._rubric_map
        return {}

    def _get_gt_video_path(self, sample_id):
        """Dataset ground-truth recording (inference only; not used for judge)."""
        sid = str(sample_id)
        if hasattr(self, "_video_source_map") and sid in self._video_source_map:
            return self._video_source_map[sid]
        mp4_path = osp.join(self.data_root, f"{sid}.mp4")
        if osp.exists(mp4_path):
            return mp4_path
        return None

    def build_prompt(self, line, video_llm=False):
        if isinstance(line, int):
            assert line < len(self.data)
            line = self.data.iloc[line]

        video_name = str(line["video"])
        question = line["question"]

        if video_llm:
            video_path = osp.join(self.data_root, f"{video_name}.mp4")
            return [
                dict(type="video", value=video_path),
                dict(type="text", value=question),
            ]
        else:
            frames = self.save_video_frames(video_name)
            message = [dict(type="image", value=im) for im in frames]
            message.append(dict(type="text", value=question))
            return message

    def evaluate(self, eval_file, **judge_kwargs):
        import re
        from multiprocessing import Pool, cpu_count

        data = load(eval_file)
        rubric_map = self._load_rubric_map()
        nproc = judge_kwargs.pop("nproc", 4)
        render_workers = int(judge_kwargs.pop("webvr_render_workers", min(16, max(1, cpu_count() // 2))))
        skip_existing_render = judge_kwargs.pop("webvr_skip_existing_render", True)
        record_overrides = judge_kwargs.pop("webvr_record_args", None) or {}
        record_args = default_record_args(**record_overrides)

        judge_tmp_file = get_intermediate_file_path(eval_file, "_webvr_judge", "pkl")
        judge_results = load(judge_tmp_file) if osp.exists(judge_tmp_file) else {}

        eval_stem = osp.splitext(osp.basename(eval_file))[0]
        artifact_root = osp.join(osp.dirname(osp.abspath(eval_file)), "WebVR_eval", eval_stem)
        os.makedirs(artifact_root, exist_ok=True)
        logging.info(f"[WebVR] Evaluation artifacts (HTML + rendered videos): {artifact_root}")

        tasks = []
        for _, row in data.iterrows():
            idx = str(row["index"])
            if idx in judge_results and judge_results[idx].get("status") == "ok":
                continue

            prediction = str(row.get("prediction", ""))
            rubric = rubric_map.get(idx)
            if not rubric:
                judge_results[idx] = {
                    "status": "skip",
                    "reason": "rubric not found",
                    "score": 0.0,
                }
                continue
            if not prediction or len(prediction.strip()) < 10:
                judge_results[idx] = {
                    "status": "skip",
                    "reason": "empty prediction",
                    "score": 0.0,
                }
                continue
            tasks.append((idx, prediction, rubric))

        if tasks:
            # 1) Write HTML under WebVR_eval/<tsv_stem>/<idx>/<idx>.html
            eval_items = []
            for idx, prediction, rubric in tasks:
                html_code = extract_web_page_code(prediction)
                if not html_code or len(html_code.strip()) < 10:
                    judge_results[idx] = {
                        "status": "skip",
                        "reason": "empty or invalid HTML after <web_page_code> extraction",
                        "score": 0.0,
                    }
                    continue
                sample_dir = osp.join(artifact_root, idx)
                os.makedirs(sample_dir, exist_ok=True)
                html_path = osp.join(sample_dir, f"{idx}.html")
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(html_code)
                eval_items.append(
                    {
                        "idx": idx,
                        "rubric": rubric,
                        "html_code": html_code,
                        "html_path": html_path,
                        "sample_dir": sample_dir,
                    }
                )

            # 2) Render each page to video with Playwright (scroll + hover), same as WebVR capture_video.sh
            render_jobs = []
            for it in eval_items:
                if skip_existing_render and has_video_for_html(it["html_path"]):
                    continue
                render_jobs.append((it["html_path"], vars(record_args)))

            if render_jobs:
                logging.info(
                    f"[WebVR] Rendering {len(render_jobs)} HTML pages to video "
                    f"(workers={min(render_workers, len(render_jobs))}, test_hover={record_args.test_hover})"
                )
                w = min(render_workers, len(render_jobs))
                with Pool(w) as pool:
                    outcomes = pool.map(record_task, render_jobs)
                for ok, html_path, err in outcomes:
                    if not ok:
                        logging.warning(f"[WebVR] record failed for {html_path}: {err or 'unknown'}")

            # 3) Judge uses rendered video + HTML (not dataset GT video)
            judge_tasks = []
            for it in eval_items:
                idx = it["idx"]
                mp4_p = osp.join(it["sample_dir"], f"{idx}_recorded.mp4")
                webm_p = osp.join(it["sample_dir"], f"{idx}_recorded.webm")
                video_path = mp4_p if osp.isfile(mp4_p) else webm_p if osp.isfile(webm_p) else None
                if not video_path:
                    judge_results[idx] = {
                        "status": "error",
                        "reason": "rendered video missing (install playwright+chromium, ffmpeg; check logs)",
                        "score": 0.0,
                        "html_path": it["html_path"],
                    }
                    continue
                judge_tasks.append(
                    (idx, it["html_code"], it["rubric"], video_path, it["html_path"])
                )

            if judge_tasks:
                logging.info(
                    f"[WebVR] Judging {len(judge_tasks)} samples with kimi-k2.5-modelcard "
                    "(rendered video + HTML code)"
                )

                def _judge_single(idx, html_code, rubric, video_path, html_path):
                    rubric_json = json.dumps(rubric, ensure_ascii=False, indent=2)
                    user_prompt = (
                        f"### Rubric JSON:\n{rubric_json}\n\n### HTML Code:\n{html_code}"
                    )

                    max_retries = 3
                    for attempt in range(1, max_retries + 1):
                        try:
                            raw = _infer_via_modelcard(
                                JUDGE_SYSTEM_PROMPT,
                                user_prompt,
                                video_path=video_path,
                                max_tokens=65536,
                                temperature=1.0,
                            )
                            eval_content = raw
                            match = re.search(
                                r"<evaluation>\s*(.*?)\s*</evaluation>",
                                raw,
                                re.DOTALL | re.IGNORECASE,
                            )
                            if match:
                                eval_content = match.group(1).strip()

                            parsed = _parse_json_payload(eval_content)
                            normalized = _normalize_judge_result(parsed, rubric)

                            result = {
                                "status": "ok",
                                "video_used": True,
                                "rendered_video_path": video_path,
                                "html_path": html_path,
                                "checks": normalized["checks"],
                                "satisfied_count": normalized["satisfied_count"],
                                "total_count": normalized["total_count"],
                                "score": normalized["score"],
                            }
                            if normalized["score"] > 0 or attempt == max_retries:
                                return result
                            logging.info(
                                f"[WebVR] idx={idx} score=0, retrying ({attempt}/{max_retries})"
                            )
                            time.sleep(2)
                        except Exception as e:
                            if attempt == max_retries:
                                return {
                                    "status": "error",
                                    "reason": str(e),
                                    "score": 0.0,
                                    "html_path": html_path,
                                    "rendered_video_path": video_path,
                                }
                            time.sleep(2)
                    return {
                        "status": "error",
                        "reason": "max retries",
                        "score": 0.0,
                        "html_path": html_path,
                        "rendered_video_path": video_path,
                    }

                results = track_progress_rich(_judge_single, judge_tasks, nproc=nproc)
                for task_row, result in zip(judge_tasks, results):
                    sample_idx = task_row[0]
                    judge_results[sample_idx] = result
                dump(judge_results, judge_tmp_file)

        # Aggregate scores
        ok_count = 0
        collected_scores = []
        category_met = {name: 0 for name in CATEGORY_NAMES}
        category_gt_total = {name: 0 for name in CATEGORY_NAMES}
        category_macro_sum = {name: 0.0 for name in CATEGORY_NAMES}

        for idx, res in judge_results.items():
            if res.get("status") != "ok":
                continue
            ok_count += 1
            collected_scores.append(res["score"])

            rubric = rubric_map.get(idx)
            if rubric is None:
                continue

            gt_counts = _count_rubric_by_category(rubric)
            for cat in CATEGORY_NAMES:
                category_gt_total[cat] += gt_counts[cat]

            case_cat_met = {name: 0 for name in CATEGORY_NAMES}
            for check in res.get("checks", []):
                if not isinstance(check, dict):
                    continue
                category = _infer_category_from_check_id(str(check.get("id", "")))
                if category and check.get("met", False):
                    category_met[category] += 1
                    case_cat_met[category] += 1

            for cat in CATEGORY_NAMES:
                gt = gt_counts[cat]
                if gt > 0:
                    category_macro_sum[cat] += case_cat_met[cat] / gt

        denominator = len(rubric_map) if rubric_map else max(len(collected_scores), 1)
        avg_score = (
            round(sum(collected_scores) / denominator * 100, 2)
            if denominator > 0
            else 0.0
        )

        result_dict = {
            "avg_score": avg_score,
            "ok_count": ok_count,
            "total_samples": len(rubric_map),
            "webvr_eval_artifacts": artifact_root,
        }
        for cat in CATEGORY_NAMES:
            macro_acc = (
                round(category_macro_sum[cat] / denominator * 100, 2)
                if denominator > 0
                else 0.0
            )
            result_dict[cat] = macro_acc

        score_file = get_intermediate_file_path(eval_file, "_webvr_score", "json")
        dump(result_dict, score_file)
        logging.info(f"[WebVR] Results: {json.dumps(result_dict, indent=2)}")
        return result_dict
