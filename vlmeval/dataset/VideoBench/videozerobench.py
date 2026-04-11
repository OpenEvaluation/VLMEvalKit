import os
import json
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ...smp import *
from .video_base import VideoBaseDataset


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SYS_QA = (
    "You are a video understanding assistant. Based on the user's question, "
    "answer according to the video content and strictly follow the required "
    "output format specified by the user."
)

THINKING_PROMPT_EN = (
    "\nFirstly provide your detailed reasoning between the <think> and </think> tags,"
    " and then give your final answer between the <answer> and </answer> tags."
)
THINKING_PROMPT_CN = (
    "\n请先在<think>和</think>标签之间详细阐述你的推理过程，"
    "之后在<answer>和</answer>标签之间直接给出问题最终答案。"
)

LEVELS = ["level-1", "level-2", "level-3", "level-4", "level-5"]

# Box coordinate format constants
BOX_FMT_ABSOLUTE = "absolute"        # gpt, qwen — absolute pixel [x1, y1, x2, y2]
BOX_FMT_REL999_XYXY = "rel999_xyxy"  # seed (default) — 0-999 relative [x1, y1, x2, y2]
BOX_FMT_REL999_YXYX = "rel999_yxyx"  # gemini — 0-999 relative [y1, x1, y2, x2]


# ---------------------------------------------------------------------------
# Helper functions (from the official VideoZeroBench evaluation repository)
# ---------------------------------------------------------------------------

def parse_json_field(x: Any, default: Any):
    if x is None:
        return default
    if isinstance(x, (list, dict)):
        return x
    if isinstance(x, str):
        x = x.strip()
        if not x:
            return default
        try:
            return json.loads(x)
        except Exception:
            return default
    return default


def safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def strip_code_fence(s: Any) -> str:
    if s is None:
        return ""
    s = str(s)
    m = re.search(
        r"```(?:json|python|bash|text)?\s*\n(.*?)\n```",
        s, flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        s = m.group(1)
    return s.strip()


def norm_answer(s: Any) -> str:
    if s is None:
        return ""
    s = strip_code_fence(s)
    s = s.strip()
    s = re.sub(
        r'^[\s"\'\u201c\u201d\u2018\u2019]+'
        r'|[\s"\'\u201c\u201d\u2018\u2019.\u3002]+$',
        "", s,
    )
    return s


def is_correct(gt: Any, pred: Any) -> bool:
    if pred is None:
        return False

    m = re.search(
        r"<answer>\s*(.*?)\s*</answer>",
        str(pred), flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        pred = m.group(1)

    gt = norm_answer(gt)
    pred = norm_answer(pred)

    if not gt:
        return False
    if re.fullmatch(r"\d+", gt) is not None:
        return pred == gt
    if re.search(r"[A-Za-z]", gt):
        return gt.lower() == pred.lower()
    if "\u8272" in gt:
        return pred in gt
    if gt == "\u8f66":
        return gt in pred
    return gt == pred


def probe_video_opencv(path: str) -> Tuple[int, float, float, int, int]:
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file {path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if total_frames <= 0 or video_fps <= 0:
        raise ValueError(f"Invalid video meta: {path}")

    duration = total_frames / video_fps
    return total_frames, video_fps, duration, w, h


def parse_pred_windows(s: Any) -> Optional[List[Tuple[float, float]]]:
    if s is None:
        return None

    text = strip_code_fence(s).strip()
    if not text:
        return None

    text = re.sub(r"[<>]", "", text)

    def _parse_time_token(tok: str) -> Optional[float]:
        t = (tok or "").strip()
        if not t:
            return None
        if ":" in t:
            m = re.fullmatch(r"(\d+)\s*:\s*(\d{2})(?:\.(\d+))?", t)
            if not m:
                return None
            mm = int(m.group(1))
            ss = int(m.group(2))
            if ss < 0 or ss >= 60:
                return None
            val = mm * 60 + ss
            frac = m.group(3)
            if frac:
                val += float("0." + frac)
            return float(val)
        if not re.fullmatch(r"\d+(?:\.\d+)?", t):
            return None
        return float(t)

    time_tok = r"(?:\d+:\d{2}(?:\.\d+)?|\d+(?:\.\d+)?)"
    pat_from_to = re.compile(
        rf"(?is)\b(?:from\s+)?({time_tok})\s*(?:[^\d:]+)?\s*to\s*({time_tok})\b"
    )
    pat_dash = re.compile(rf"(?is)\b({time_tok})\s*[-\u2013\u2014~]\s*({time_tok})\b")

    out: List[Tuple[float, float]] = []

    def _add_pair(a: str, b: str) -> None:
        s1 = _parse_time_token(a)
        s2 = _parse_time_token(b)
        if s1 is None or s2 is None or s2 <= s1:
            return
        out.append((float(s1), float(s2)))

    for m in pat_from_to.finditer(text):
        _add_pair(m.group(1), m.group(2))
    for m in pat_dash.finditer(text):
        _add_pair(m.group(1), m.group(2))

    return out or None


def extract_gt_windows(sample: Dict[str, Any]) -> List[Tuple[float, float]]:
    ws = parse_json_field(sample.get("evidence_windows"), [])
    if not isinstance(ws, list) or len(ws) == 0:
        return []

    out = []
    for w in ws:
        if not isinstance(w, dict):
            continue
        s = safe_float(w.get("start"))
        e = safe_float(w.get("end"))
        if s is None or e is None or e <= s:
            continue
        out.append((float(s), float(e)))
    return out


def merge_intervals(
    intervals: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def total_length(intervals: List[Tuple[float, float]]) -> float:
    return sum(max(0.0, e - s) for s, e in intervals)


def intersection_intervals(
    a: List[Tuple[float, float]], b: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    i, j = 0, 0
    out: List[Tuple[float, float]] = []
    while i < len(a) and j < len(b):
        s1, e1 = a[i]
        s2, e2 = b[j]
        s = max(s1, s2)
        e = min(e1, e2)
        if e > s:
            out.append((s, e))
        if e1 <= e2:
            i += 1
        else:
            j += 1
    return out


def tiou_multi(
    gt: List[Tuple[float, float]], pred: List[Tuple[float, float]],
) -> float:
    gt_m = merge_intervals(gt)
    pr_m = merge_intervals(pred)
    inter = intersection_intervals(gt_m, pr_m)
    inter_len = total_length(inter)
    union_len = total_length(gt_m) + total_length(pr_m) - inter_len
    if union_len <= 0:
        return 0.0
    return float(inter_len / union_len)


def extract_gt_boxes_by_time(
    sample: Dict[str, Any], time_round: int = 2,
) -> Dict[float, List[List[float]]]:
    boxes = parse_json_field(sample.get("evidence_boxes"), [])
    if not isinstance(boxes, list) or len(boxes) == 0:
        return {}

    out: Dict[float, List[List[float]]] = {}
    for b in boxes:
        if not isinstance(b, dict):
            continue
        t = safe_float(b.get("time"))
        box = b.get("box")
        if t is None or not (isinstance(box, list) and len(box) == 4):
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in box]
        except Exception:
            continue
        tt = round(float(t), time_round)
        out.setdefault(tt, []).append([x1, y1, x2, y2])
    return out


def parse_pred_spatial_json(
    s: Any,
    mode: str = BOX_FMT_REL999_XYXY,
    frame_size: Optional[List[int]] = None,
) -> Optional[Dict[float, List[List[float]]]]:
    """Parse model-predicted spatial bounding boxes back to normalised [0-1]
    ``[x1, y1, x2, y2]`` format.

    *mode* determines how to interpret raw coordinates:
    - ``BOX_FMT_REL999_XYXY`` / ``"normalized 0-1000"``: 0-999 relative, xyxy order
    - ``BOX_FMT_REL999_YXYX``: 0-999 relative, **yxyx** order (gemini)
    - ``BOX_FMT_ABSOLUTE`` / ``"absolute"``: absolute pixel coords, xyxy order
    """
    if s is None:
        return None

    s = strip_code_fence(s)
    if not s:
        return None

    if s[0] == "{" and s[-1] == "}":
        s = "[" + s + "]"

    try:
        arr = json.loads(s)
    except Exception:
        return None

    if not isinstance(arr, list):
        return None

    out: Dict[float, List[List[float]]] = {}
    for item in arr:
        if not isinstance(item, dict):
            return None

        t = safe_float(item.get("time"))
        if t is None:
            return None

        boxes = item.get("bbox_2d")
        if not isinstance(boxes, list) or len(boxes) == 0:
            return None

        if isinstance(boxes[0], list):
            raw_boxes = boxes
        elif len(boxes) == 4:
            raw_boxes = [boxes]
        else:
            return None

        parsed_boxes: List[List[float]] = []
        for b in raw_boxes:
            if not (isinstance(b, list) and len(b) == 4):
                return None
            try:
                if mode in (BOX_FMT_REL999_XYXY, "normalized 0-1000"):
                    x1, y1, x2, y2 = [float(v) / 1000.0 for v in b]
                elif mode == BOX_FMT_REL999_YXYX:
                    y1, x1, y2, x2 = [float(v) / 1000.0 for v in b]
                elif mode in (BOX_FMT_ABSOLUTE, "absolute"):
                    if frame_size is None:
                        return None
                    h, w = frame_size[0], frame_size[1]
                    x1 = float(b[0]) / w
                    y1 = float(b[1]) / h
                    x2 = float(b[2]) / w
                    y2 = float(b[3]) / h
                elif mode == "normalized 0-1":
                    x1, y1, x2, y2 = [float(v) for v in b]
                else:
                    return None
            except Exception:
                return None
            parsed_boxes.append([x1, y1, x2, y2])

        out[round(float(t), 2)] = parsed_boxes

    return out


def sanitize_box(
    box: List[float],
) -> Optional[Tuple[float, float, float, float]]:
    if not (isinstance(box, list) and len(box) == 4):
        return None
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in box]
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def union_area_rects(
    rects: List[Tuple[float, float, float, float]],
) -> float:
    rects = [r for r in rects if r is not None]
    if not rects:
        return 0.0

    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    area = 0.0

    for i in range(len(xs) - 1):
        xL, xR = xs[i], xs[i + 1]
        if xR <= xL:
            continue

        ys: List[Tuple[float, float]] = []
        for x1, y1, x2, y2 in rects:
            if x1 < xR and x2 > xL:
                ys.append((y1, y2))

        if not ys:
            continue

        ys.sort()
        y_merged = []
        cs, ce = ys[0]
        for s, e in ys[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                y_merged.append((cs, ce))
                cs, ce = s, e
        y_merged.append((cs, ce))
        y_len = sum(max(0.0, e - s) for s, e in y_merged)
        area += (xR - xL) * y_len

    return float(area)


def intersection_rect(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> Optional[Tuple[float, float, float, float]]:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def viou_for_time(
    gt_boxes: List[List[float]], pr_boxes: List[List[float]],
) -> float:
    gt_rects = [sanitize_box(b) for b in gt_boxes]
    gt_rects = [r for r in gt_rects if r is not None]
    if not gt_rects:
        return 1.0

    pr_rects = [sanitize_box(b) for b in pr_boxes]
    pr_rects = [r for r in pr_rects if r is not None]
    if not pr_rects:
        return 0.0

    area_gt = union_area_rects(gt_rects)
    area_pr = union_area_rects(pr_rects)

    inter_rects: List[Tuple[float, float, float, float]] = []
    for ga in gt_rects:
        for pb in pr_rects:
            r = intersection_rect(ga, pb)
            if r is not None:
                inter_rects.append(r)

    inter_area = union_area_rects(inter_rects)
    union = area_gt + area_pr - inter_area
    if union <= 0:
        return 0.0
    return float(inter_area / union)


def viou_avg(
    sample: Dict[str, Any],
    pred_map: Optional[Dict[float, List[List[float]]]],
) -> float:
    gt_map = extract_gt_boxes_by_time(sample, time_round=2)
    if not gt_map:
        return 1.0
    if pred_map is None:
        return 0.0

    times = sorted(gt_map.keys())
    scores = []
    for t in times:
        gt_boxes = gt_map.get(t, [])
        pr_boxes = pred_map.get(t, [])
        scores.append(viou_for_time(gt_boxes, pr_boxes) if pr_boxes else 0.0)

    if not scores:
        return 1.0
    return float(sum(scores) / len(scores))


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class VideoZeroBench(VideoBaseDataset):
    """VideoZeroBench: Probing the Limits of Video MLLMs with
    Spatio-Temporal Evidence Verification.

    Paper: arXiv:2604.01569
    GitHub: https://github.com/marinero4972/VideoZeroBench

    Requires env var ``VideoZeroBench`` pointing to the dataset root that
    contains ``compressed/`` (or ``compressed.zip``) and
    ``VideoZeroBench_500_v0.tsv``.

    Supported models for full 5-level evaluation:
    - GPT / Qwen-2.5: absolute pixel coordinates [x1, y1, x2, y2]
    - Gemini (OpenRouter): 0-999 relative coordinates [y1, x1, y2, x2]
    - Seed / Doubao (default): 0-999 relative coordinates [x1, y1, x2, y2]
    """

    TYPE = "Video-VQA"

    def __init__(
        self,
        dataset="VideoZeroBench",
        nframe=-1,
        fps=-1,
        use_think=True,
        image_size_h=480,
    ):
        self.use_think = use_think
        self.image_size_h = image_size_h
        self.box_type: Optional[str] = None
        self.root = os.environ.get(
            "VideoZeroBench", get_cache_path('marinero4972/VideoZeroBench'),
        )
        if self.root is None:
            raise NotImplementedError(
                "VideoZeroBench path is not set, "
                "and the HF cache path of `marinero4972/VideoZeroBench` "
                "is not available"
            )
        super().__init__(dataset=dataset, nframe=nframe, fps=fps)

    @classmethod
    def supported_datasets(cls):
        return ["VideoZeroBench"]

    # ------------------------------------------------------------------
    # Model-dependent box format detection
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_box_format(model) -> str:
        """Detect spatial box coordinate format from *model*.

        Returns one of the ``BOX_FMT_*`` constants.  Falls back to
        ``BOX_FMT_REL999_XYXY`` (seed format) for unrecognised models.
        """
        tokens: List[str] = []
        for attr in ("model", "model_name", "model_path"):
            v = getattr(model, attr, None)
            if v:
                tokens.append(str(v).lower())
        tokens.append(model.__class__.__name__.lower())
        name = " ".join(tokens)

        if "gemini" in name:
            return BOX_FMT_REL999_YXYX
        if any(k in name for k in ("gpt", "o1-", "o3-", "o4-", "qwen")):
            return BOX_FMT_ABSOLUTE
        return BOX_FMT_REL999_XYXY

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def prepare_dataset(self, dataset_name="VideoZeroBench"):
        root = self.root

        compressed_dir = os.path.join(root, "compressed")
        compressed_zip = os.path.join(root, "compressed.zip")

        if not os.path.isdir(compressed_dir):
            if os.path.isfile(compressed_zip):
                from filelock import FileLock
                lock_path = os.path.join(root, ".prepare_dataset.lock")
                with FileLock(lock_path):
                    if not os.path.isdir(compressed_dir):
                        unzip_bin = shutil.which("unzip")
                        if unzip_bin is None:
                            raise RuntimeError(
                                "'unzip' not available. Please install it or "
                                "manually extract compressed.zip."
                            )
                        subprocess.run(
                            [unzip_bin, "-o", compressed_zip, "-d", root],
                            check=True,
                        )
            else:
                raise FileNotFoundError(
                    f"Neither 'compressed/' nor 'compressed.zip' "
                    f"found under: {root}"
                )

        if not os.path.isdir(compressed_dir):
            raise RuntimeError(
                f"'compressed/' still missing after extraction under: {root}"
            )

        data_file = os.path.join(root, "VideoZeroBench_500_v0.tsv")
        if not os.path.isfile(data_file):
            raise FileNotFoundError(f"Annotation file not found: {data_file}")

        self.video_root = compressed_dir
        return dict(root=compressed_dir, data_file=data_file)

    # ------------------------------------------------------------------
    # Standard VLMEvalKit interface
    # ------------------------------------------------------------------

    def _video_path(self, video):
        path = osp.join(self.data_root, video)
        if osp.exists(path):
            return path
        if not path.endswith(".mp4"):
            alt = path + ".mp4"
            if osp.exists(alt):
                return alt
        return path

    def _video_key(self, video):
        return video.replace(".mp4", "").replace("/", "_").replace("\\", "_")

    def save_video_frames(self, video, video_llm=False):
        vid_path = self._video_path(video)
        cache_key = self._video_key(video)
        frame_paths, _, _ = self._save_video_frames_core(
            vid_path, cache_key, lock_timeout=60,
        )
        return frame_paths

    def _build_sampling_info(
        self, video_path: str,
    ) -> Tuple[str, List[float], Tuple[int, int]]:
        """Build video metadata and per-frame timestamps.

        Returns ``(header_text, frame_timestamps, (height, width))``.

        *header_text* contains basic video properties (duration, resolution,
        sampling mode) and is placed **before** all video frames in the
        message.  *frame_timestamps* is a list of per-frame second values
        that should be interleaved with the corresponding frame images.
        """
        total_frames, video_fps, duration, w, h = probe_video_opencv(
            video_path,
        )

        lines = [
            "[Video Info]",
            f"- Duration: {duration:.2f} seconds",
            f"- Resolution: {w}x{h} (width x height)",
            f"- FPS: {video_fps:.2f}",
            f"- Total frames: {total_frames}",
        ]

        timestamps: List[float] = []

        if self.nframe > 0 and self.fps <= 0:
            step_size = total_frames / (self.nframe + 1)
            indices = [
                int(i * step_size) for i in range(1, self.nframe + 1)
            ]
            timestamps = [round(idx / video_fps, 2) for idx in indices]
            lines.append(
                f"- Sampling mode: fixed frame count = {len(indices)}"
            )
        elif self.fps > 0:
            required_frames = int(duration * self.fps)
            step_size = video_fps / self.fps
            indices = [int(i * step_size) for i in range(required_frames)]
            timestamps = [round(idx / video_fps, 2) for idx in indices]
            lines.append(f"- Sampling mode: fixed FPS = {self.fps}")
            lines.append(f"- Sampled frames: {required_frames}")

        return "\n".join(lines), timestamps, (h, w)

    def build_prompt(self, line, video_llm):
        """Standard VLMEvalKit single-question prompt (level-3 QA)."""
        if isinstance(line, int):
            assert line < len(self)
            line = self.data.iloc[line]

        question = str(line.get("question", "")).strip()
        language = line.get("language", "")
        video = line["video"]

        vid_path = self._video_path(video)
        header, frame_ts, _ = self._build_sampling_info(vid_path)

        message = [dict(type="text", value=SYS_QA)]
        message.append(dict(type="text", value=header))

        if video_llm:
            if frame_ts:
                message.append(dict(
                    type="text",
                    value="Frame timestamps (seconds): "
                          + str(frame_ts),
                ))
            message.append(dict(type="video", value=vid_path))
        else:
            frames = self.save_video_frames(video)
            for i, fp in enumerate(frames):
                if i < len(frame_ts):
                    message.append(dict(
                        type="text",
                        value=f"Timestamp: {frame_ts[i]}s",
                    ))
                message.append(dict(type="image", value=fp))

        user_text = f"Question: {question}"
        if self.use_think:
            user_text += (
                THINKING_PROMPT_CN if language == "cn"
                else THINKING_PROMPT_EN
            )
        else:
            if language == "cn":
                user_text += "\n请直接输出问题的最终答案。"
            else:
                user_text += "\nPlease directly output the final answer."

        message.append(dict(type="text", value=user_text))
        return message

    # ------------------------------------------------------------------
    # Full 5-level evaluation support
    # ------------------------------------------------------------------

    @staticmethod
    def has_temporal_windows(sample: Dict[str, Any]) -> bool:
        w = parse_json_field(sample.get("evidence_windows"), [])
        return isinstance(w, list) and len(w) > 0

    @staticmethod
    def has_spatial_boxes(sample: Dict[str, Any]) -> bool:
        b = parse_json_field(sample.get("evidence_boxes"), [])
        return isinstance(b, list) and len(b) > 0

    def format_temporal_evidence(self, evidence_windows: Any) -> Optional[str]:
        evidence_windows = parse_json_field(evidence_windows, [])
        if not isinstance(evidence_windows, list) or len(evidence_windows) == 0:
            return None

        parts = []
        for w in evidence_windows:
            if not isinstance(w, dict):
                continue
            s = safe_float(w.get("start"))
            e = safe_float(w.get("end"))
            if s is None or e is None:
                continue
            parts.append(f"From <{s:.2f} seconds> to <{e:.2f} seconds>")

        if not parts:
            return None
        return (
            "The temporal evidence for answering the question is: "
            + "; ".join(parts) + "."
        )

    def format_spatial_evidence(
        self, evidence_boxes: Any, video_hw: Any = None,
    ) -> Optional[str]:
        """Format GT spatial boxes as a hint string in the model's expected
        coordinate system (determined by ``self.box_type``)."""
        evidence_boxes = parse_json_field(evidence_boxes, [])
        if not isinstance(evidence_boxes, list) or len(evidence_boxes) == 0:
            return None

        bt = self.box_type or BOX_FMT_REL999_XYXY
        parts: List[str] = []
        for b in evidence_boxes:
            if not isinstance(b, dict):
                continue
            t = safe_float(b.get("time"))
            box = b.get("box")
            if t is None or not (isinstance(box, list) and len(box) == 4):
                continue
            try:
                x1n, y1n, x2n, y2n = [float(v) for v in box]

                if bt == BOX_FMT_REL999_XYXY:
                    c = [int(999 * v) for v in (x1n, y1n, x2n, y2n)]
                    parts.append(
                        f"Time=<{t:.2f} seconds>, "
                        f"Normalized Box=[{c[0]},{c[1]},{c[2]},{c[3]}]"
                    )
                elif bt == BOX_FMT_REL999_YXYX:
                    c = [int(999 * v) for v in (y1n, x1n, y2n, x2n)]
                    parts.append(
                        f"Time=<{t:.2f} seconds>, "
                        f"Normalized Box=[{c[0]},{c[1]},{c[2]},{c[3]}]"
                    )
                elif bt == BOX_FMT_ABSOLUTE:
                    if video_hw is None:
                        continue
                    H, W = int(video_hw[0]), int(video_hw[1])
                    x1 = int(round(x1n * W))
                    y1 = int(round(y1n * H))
                    x2 = int(round(x2n * W))
                    y2 = int(round(y2n * H))
                    parts.append(
                        f"Time=<{t:.2f} seconds>, Box=[{x1},{y1},{x2},{y2}]"
                    )
            except Exception:
                continue

        if not parts:
            return None
        return (
            "The spatial evidence for answering the question is: "
            + "; ".join(parts) + "."
        )

    def get_unique_key_times_from_evidence_boxes(
        self, sample: Dict[str, Any],
    ) -> List[float]:
        boxes = parse_json_field(sample.get("evidence_boxes"), [])
        seen: set = set()
        out: List[float] = []

        for b in boxes:
            if not isinstance(b, dict):
                continue
            t = safe_float(b.get("time"))
            if t is None:
                continue
            k = round(float(t), 3)
            if k in seen:
                continue
            seen.add(k)
            out.append(float(t))

        return out

    def build_user_prompt_qa(
        self,
        question: str,
        sample: Dict[str, Any],
        use_temporal_hint: bool,
        use_spatial_hint: bool,
        video_hw: Any = None,
    ) -> str:
        lines = [f"Question: {question}"]

        if use_temporal_hint:
            te = self.format_temporal_evidence(sample.get("evidence_windows"))
            if te:
                lines.append(te)

        if use_spatial_hint:
            se = self.format_spatial_evidence(
                sample.get("evidence_boxes"), video_hw=video_hw,
            )
            if se:
                lines.append(se)

        return "\n".join(lines)

    @staticmethod
    def build_prompt_temporal_grounding_seconds(question: str) -> str:
        return (
            f"Question: {question}\n"
            "Task: Find one or more of the most important key time ranges "
            "(no more than 20 segments) in the video, "
            "that provide sufficient evidence to answer the question.\n"
            "Output format: (Example)\n"
            "From <start_timestamp_1 seconds> to <end_timestamp_1 seconds>. "
            "From <start_timestamp_2 seconds> to <end_timestamp_2 seconds>.\n"
            "Rules:\n"
            "- Output ONLY the time ranges in the specified sentence format. "
            "No explanation, no extra words. "
            "Do not answer the original question.\n"
            "- Each segment must follow exactly: "
            "'From <X seconds> to <Y seconds>.'\n"
            "- Use absolute time in seconds (NOT MM:SS format).\n"
            "- Use decimal numbers if necessary (e.g., 12.35).\n"
            "- Separate segments by a single space.\n"
            "- Ensure each start_timestamp < end_timestamp.\n"
        )

    def build_prompt_spatial_grounding(
        self,
        question: str,
        key_times: List[float],
        video_hw: Any = None,
    ) -> str:
        bt = self.box_type or BOX_FMT_REL999_XYXY
        times_str = ", ".join([f"<{t:.2f} seconds>" for t in key_times])

        header = (
            f"Question: {question}\n"
            f"Given key time points (absolute seconds): {times_str}\n"
        )

        if bt == BOX_FMT_ABSOLUTE and video_hw:
            H, W = int(video_hw[0]), int(video_hw[1])
            header += f"Frame Size: width={W}, height={H}.\n"

        if bt == BOX_FMT_REL999_YXYX:
            coord_desc = (
                "normalized coordinates in [0, 999]: "
                "[y_min, x_min, y_max, x_max]"
            )
        elif bt == BOX_FMT_ABSOLUTE:
            coord_desc = (
                "absolute pixel coordinates: "
                "[x_min, y_min, x_max, y_max]"
            )
        else:
            coord_desc = (
                "normalized coordinates in [0, 999]: "
                "[x_min, y_min, x_max, y_max]"
            )

        return header + (
            "Task: For each provided time point, output 1 or more "
            "2D bounding boxes that are relevant evidence for "
            "answering the question.\n"
            "Output format: a JSON array of objects.\n"
            '[{"time": ..., "bbox_2d":[[...],[...],...]}, '
            '{"time": ..., "bbox_2d":[[...],...]}, ...]\n'
            "Rules:\n"
            "- Output ONLY valid JSON. No markdown fences, "
            "no explanation text. "
            "Do not need to answer the original question.\n"
            "- The length of the json data should be consistent "
            "with the number of key time points provided.\n"
            "- Each object's 'time' MUST be one of the provided "
            "time points (in seconds).\n"
            "- 'bbox_2d' MUST be a list of one or more boxes.\n"
            f"- Each box is {coord_desc}.\n"
        )

    def _resolve_video_path(self, sample: Dict[str, Any]) -> str:
        video_path = sample.get("video")
        abs_video = os.path.join(self.video_root, video_path)
        if not os.path.exists(abs_video):
            raise FileNotFoundError(f"video not found: {abs_video}")
        return abs_video

    # ------------------------------------------------------------------
    # Build standard message for any level
    # ------------------------------------------------------------------

    def _build_level_message(
        self,
        sample: Dict[str, Any],
        level: str,
        video_llm: bool = True,
        video_hw: Optional[Tuple[int, int]] = None,
        sampling_header: str = "",
        frame_timestamps: Optional[List[float]] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Build a standard VLMEvalKit message list for the given *level*.

        When *video_llm* is ``True`` the video is passed as a single
        ``type="video"`` entry; when ``False`` it is decoded into *nframe*
        images via :meth:`save_video_frames`, with per-frame timestamps
        interleaved before each frame.

        *sampling_header* (video duration / resolution) is placed **before**
        all video frames.  *frame_timestamps* provides per-frame second
        values for the interleaved layout.

        Returns ``None`` when the level should be skipped (e.g. missing
        evidence annotations).
        """
        if level not in LEVELS:
            raise ValueError(f"Unknown level: {level}")

        question = str(sample.get("question", "")).strip()
        language = sample.get("language", "")
        video = sample.get("video", "")
        abs_video = self._resolve_video_path(sample)
        ts = frame_timestamps or []

        if level == "level-1":
            user_prompt = self.build_user_prompt_qa(
                question, sample, True, True, video_hw=video_hw,
            )
        elif level == "level-2":
            user_prompt = self.build_user_prompt_qa(
                question, sample, True, False,
            )
        elif level == "level-3":
            user_prompt = self.build_user_prompt_qa(
                question, sample, False, False,
            )
        elif level == "level-4":
            if not self.has_temporal_windows(sample):
                return None
            user_prompt = self.build_prompt_temporal_grounding_seconds(
                question,
            )
        elif level == "level-5":
            if not self.has_spatial_boxes(sample):
                return None
            key_times = self.get_unique_key_times_from_evidence_boxes(sample)
            if not key_times:
                return None
            user_prompt = self.build_prompt_spatial_grounding(
                question, key_times, video_hw=video_hw,
            )
        else:
            raise ValueError(f"Unknown level: {level}")

        is_qa = level in ("level-1", "level-2", "level-3")
        if is_qa:
            if self.use_think:
                user_prompt += (
                    THINKING_PROMPT_CN if language == "cn"
                    else THINKING_PROMPT_EN
                )
            else:
                if language == "cn":
                    user_prompt += "\n请直接输出问题的最终答案。"
                else:
                    user_prompt += "\nPlease directly output the final answer."

        # -- assemble message list --
        message: List[Dict[str, Any]] = [dict(type="text", value=SYS_QA)]

        if sampling_header:
            message.append(dict(type="text", value=sampling_header))

        if video_llm:
            if ts:
                message.append(dict(
                    type="text",
                    value="Frame timestamps (seconds): " + str(ts),
                ))
            message.append(dict(type="video", value=abs_video))
        else:
            frame_paths = self.save_video_frames(video)
            for i, fp in enumerate(frame_paths):
                if i < len(ts):
                    message.append(dict(
                        type="text",
                        value=f"Timestamp: {ts[i]}s",
                    ))
                message.append(dict(type="image", value=fp))

        message.append(dict(type="text", value=user_prompt))
        return message

    # ------------------------------------------------------------------
    # 5-level inference (works with any model.generate)
    # ------------------------------------------------------------------

    def inference(self, model: Any, sample: Dict[str, Any]) -> str:
        """Run all 5 levels of evaluation on a single sample.

        Compatible with any model that implements
        ``model.generate(message=...)``, including API models
        (GPT, Gemini, Seed/Doubao) and local models.
        """
        self.box_type = self._detect_box_format(model)
        video_llm = getattr(model, "VIDEO_LLM", False)

        abs_video = self._resolve_video_path(sample)
        header, frame_ts, video_hw = self._build_sampling_info(abs_video)

        predictions: Dict[str, Any] = {}

        for lv in LEVELS:
            task = (
                "temporal_grounding" if lv == "level-4"
                else ("spatial_grounding" if lv == "level-5" else "qa")
            )

            msg = self._build_level_message(
                sample, lv,
                video_llm=video_llm,
                video_hw=video_hw,
                sampling_header=header,
                frame_timestamps=frame_ts,
            )
            # print(f'Level {lv}, message built: {msg}. ')

            if msg is None:
                predictions[lv] = {
                    "task": task,
                    "model_answer": None,
                    "error": "skipped (missing evidence annotations)",
                }
                continue

            try:
                response = model.generate(message=msg)
            except Exception as e:
                response = f"ERROR: {e}"
            # print(f'Level {lv}, response got: {response}. ')

            predictions[lv] = {
                "task": task,
                "model_answer": response,
                "error": None,
                "box_type": self.box_type,
                "video_hw": list(video_hw),
            }

        return json.dumps(predictions, ensure_ascii=False)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate_single(self, data) -> dict:
        """Evaluate standard single-prediction (level-3 QA) results."""
        N = len(data)
        correct = 0
        for i in range(N):
            row = data.iloc[i]
            if is_correct(row.get("answer"), row.get("prediction")):
                correct += 1

        accuracy = correct / N * 100
        return {"Total": int(N), "Accuracy": round(accuracy, 2)}

    def _evaluate_multi_level(self, data) -> dict:
        """Evaluate 5-level predictions produced by ``inference``."""
        N = len(data)
        lines = [data.iloc[i].to_dict() for i in range(N)]
        s1 = s2 = s3 = s4 = s5 = 0.0
        sum_tiou = sum_viou = 0.0
        temporal_valid = spatial_valid = 0
        results = []

        for sample_eval in lines:
            gt_ans = sample_eval.get("answer")
            pred_val = sample_eval.get("prediction")
            if isinstance(pred_val, str):
                pred_val = pred_val.strip()
                try:
                    preds = json.loads(pred_val) if pred_val else {}
                except Exception:
                    preds = {}
            else:
                preds = pred_val or {}

            l1_pred = preds.get("level-1", {})
            l2_pred = preds.get("level-2", {})
            l3_pred = preds.get("level-3", {})
            l4_pred = preds.get("level-4", {})
            l5_pred = preds.get("level-5", {})

            acc1 = 1.0 if is_correct(
                gt_ans, l1_pred.get("model_answer"),
            ) else 0.0
            acc2 = 1.0 if is_correct(
                gt_ans, l2_pred.get("model_answer"),
            ) else 0.0
            acc3 = 1.0 if is_correct(
                gt_ans, l3_pred.get("model_answer"),
            ) else 0.0

            s1 += acc1
            s2 += acc2
            s3 += acc3

            tiou = 0.0
            gt_ws = extract_gt_windows(sample_eval)
            if gt_ws:
                pr_ws = parse_pred_windows(l4_pred.get("model_answer"))
                if pr_ws is not None:
                    tiou = tiou_multi(gt_ws, pr_ws)
                temporal_valid += 1
                sum_tiou += tiou

            if acc3 > 0 and tiou > 0.3:
                s4 += 1.0

            viou = 0.0
            gt_box_map = extract_gt_boxes_by_time(sample_eval, time_round=2)
            if gt_box_map:
                l5_ans = l5_pred.get("model_answer")
                if l5_ans is not None:
                    bt = l5_pred.get(
                        "box_type",
                        self.box_type or BOX_FMT_REL999_XYXY,
                    )
                    pred_map = parse_pred_spatial_json(
                        l5_ans,
                        mode=bt,
                        frame_size=l5_pred.get("video_hw"),
                    )
                    if pred_map is not None:
                        viou = viou_avg(sample_eval, pred_map)
                spatial_valid += 1
                sum_viou += viou

            if acc3 > 0 and tiou > 0.3 and viou > 0.3:
                s5 += 1.0

            sample_eval["eval_results"] = {
                "acc1": acc1, "acc2": acc2, "acc3": acc3,
                "tiou": tiou, "viou": viou,
            }
            results.append(sample_eval)

        denom = float(N)
        metrics = {
            "Total_questions": int(denom),
            "Level-1_acc": s1 / denom * 100,
            "Level-2_acc": s2 / denom * 100,
            "Level-3_acc": s3 / denom * 100,
            "Level-4_mean_tIoU": (
                (sum_tiou / temporal_valid * 100)
                if temporal_valid > 0 else 0.0
            ),
            "Level-4_score": s4 / denom * 100,
            "Level-5_mean_vIoU": (
                (sum_viou / spatial_valid * 100)
                if spatial_valid > 0 else 0.0
            ),
            "Level-5_score": s5 / denom * 100,
        }

        ext = os.path.splitext(self.data_file)[1]
        out_name = self.data_file.replace(ext, "_scored.json")
        with open(out_name, "w", encoding="utf-8") as f:
            json.dump(
                {"metrics": metrics, "results": results},
                f, ensure_ascii=False, indent=4,
            )

        return metrics

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        N = len(data)
        if N == 0:
            return {}

        first_pred = data.iloc[0].get("prediction", "")
        is_multi_level = False
        if isinstance(first_pred, str):
            first_pred_stripped = first_pred.strip()
            try:
                parsed = (
                    json.loads(first_pred_stripped)
                    if first_pred_stripped else {}
                )
                if isinstance(parsed, dict) and "level-1" in parsed:
                    is_multi_level = True
            except Exception:
                pass

        if is_multi_level:
            return self._evaluate_multi_level(data)
        else:
            return self._evaluate_single(data)
