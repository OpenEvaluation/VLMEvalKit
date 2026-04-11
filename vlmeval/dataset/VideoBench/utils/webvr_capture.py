# Render generated HTML to video with Playwright (aligned with WebVR webvr_eval/capture_video.py).

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace


def extract_web_page_code(raw_content: str) -> str:
    match = re.search(
        r"<web_page_code(?:\s+[^>]*)?>\s*(.*?)\s*</web_page_code>",
        raw_content,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else raw_content.strip()


def add_mouse_indicator(page):
    page.evaluate(
        """
        () => {
            if (document.getElementById('webvr-mouse-indicator')) {
                return;
            }

            const indicator = document.createElement('div');
            indicator.id = 'webvr-mouse-indicator';
            indicator.style.cssText = `
                position: fixed;
                width: 18px;
                height: 18px;
                border: 2px solid #ff3b30;
                border-radius: 999px;
                pointer-events: none;
                z-index: 2147483647;
                transform: translate(-50%, -50%);
                box-shadow: 0 0 0 2px rgba(255, 59, 48, 0.2);
            `;
            document.body.appendChild(indicator);

            document.addEventListener('mousemove', (event) => {
                indicator.style.left = `${event.clientX}px`;
                indicator.style.top = `${event.clientY}px`;
            }, { passive: true });
        }
        """
    )


def auto_hover_elements(
    page,
    hover_pause_ms: int,
    interaction_scroll_step_px: int,
    interaction_scroll_pause_ms: int,
):
    page.evaluate(
        """
        () => {
            let index = 0;
            const selector = 'a, button, [role="button"], .btn, .card, img, summary';
            for (const node of document.querySelectorAll(selector)) {
                const rect = node.getBoundingClientRect();
                const style = window.getComputedStyle(node);
                if (rect.width < 8 || rect.height < 8) continue;
                if (style.display === 'none' || style.visibility === 'hidden') continue;
                if (!node.id) {
                    node.setAttribute('data-webvr-hover-id', `webvr-hover-${index++}`);
                } else {
                    node.setAttribute('data-webvr-hover-id', node.id);
                }
            }
        }
        """
    )

    hover_ids = page.evaluate(
        """
        () => Array.from(document.querySelectorAll('[data-webvr-hover-id]'))
            .map((node) => node.getAttribute('data-webvr-hover-id'))
        """
    )

    for hover_id in hover_ids:
        locator = page.locator(f'[data-webvr-hover-id="{hover_id}"]').first
        if locator.count() == 0:
            continue
        try:
            locator.scroll_into_view_if_needed(timeout=2000)
            box = locator.bounding_box()
            if not box:
                continue

            target_y = max(box["y"] - 120, 0)
            page.evaluate("(y) => window.scrollTo(0, y)", target_y)
            page.wait_for_timeout(interaction_scroll_pause_ms)

            center_x = box["x"] + box["width"] / 2
            center_y = box["y"] + min(box["height"] / 2, 24)
            page.mouse.move(center_x, center_y)
            page.wait_for_timeout(hover_pause_ms)

            if interaction_scroll_step_px > 0:
                page.mouse.wheel(0, interaction_scroll_step_px)
                page.wait_for_timeout(interaction_scroll_pause_ms)
                page.mouse.wheel(0, -interaction_scroll_step_px)
                page.wait_for_timeout(interaction_scroll_pause_ms)
        except Exception:
            continue


def convert_webm_to_mp4(src_path: str, dst_path: str, fps: int, crf: int) -> bool:
    if not shutil.which("ffmpeg"):
        return False

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        src_path,
        "-c:v",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        "slow",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-r",
        str(fps),
        dst_path,
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return False
    return True


def has_video_for_html(html_path: str, video_extensions: tuple[str, ...] = (".webm", ".mp4")) -> bool:
    html_dir = os.path.dirname(html_path)
    html_name = os.path.splitext(os.path.basename(html_path))[0]
    if not os.path.isdir(html_dir):
        return False
    for file_name in os.listdir(html_dir):
        if not file_name.startswith(f"{html_name}_recorded"):
            continue
        if file_name.lower().endswith(video_extensions):
            return True
    return False


def record_html_page(html_path: str, args) -> bool:
    """Record one local HTML file to {stem}_recorded.webm or .mp4 next to the file."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        raise RuntimeError(
            "playwright is required to render HTML for WebVR eval. "
            "Install: pip install playwright && playwright install chromium"
        ) from exc

    html_path_obj = Path(html_path).resolve()
    if not html_path_obj.exists():
        raise FileNotFoundError(f"HTML file does not exist: {html_path_obj}")

    output_dir = html_path_obj.parent
    html_name = html_path_obj.stem

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=not getattr(args, "headed", False),
            args=["--font-render-hinting=none"],
        )
        context = browser.new_context(
            viewport={
                "width": getattr(args, "viewport_width", 1280),
                "height": getattr(args, "viewport_height", 720),
            },
            device_scale_factor=getattr(args, "device_scale_factor", 2.0),
            record_video_dir=str(output_dir),
            record_video_size={
                "width": getattr(args, "viewport_width", 1280),
                "height": getattr(args, "viewport_height", 720),
            },
        )
        context.set_default_timeout(90000)
        context.set_default_navigation_timeout(90000)

        page = context.new_page()
        page.on("dialog", lambda dialog: dialog.dismiss())

        page_loaded = False
        for wait_until, timeout in (
            ("networkidle", 60000),
            ("domcontentloaded", 30000),
            ("commit", 30000),
        ):
            try:
                page.goto(html_path_obj.as_uri(), wait_until=wait_until, timeout=timeout)
                page_loaded = True
                break
            except Exception:
                continue

        if not page_loaded:
            page.close()
            context.close()
            browser.close()
            return False

        page.wait_for_timeout(getattr(args, "start_wait_ms", 3000))
        page.wait_for_timeout(1000)

        if getattr(args, "show_mouse", False):
            add_mouse_indicator(page)

        max_scroll = page.evaluate(
            "() => Math.max(document.documentElement.scrollHeight - window.innerHeight, 0)"
        )
        scroll_steps = getattr(args, "scroll_steps", 200)
        scroll_pause_ms = getattr(args, "scroll_pause_ms", 100)
        if max_scroll > 0:
            for step in range(scroll_steps + 1):
                scroll_position = int(max_scroll * step / scroll_steps)
                page.evaluate("(y) => window.scrollTo(0, y)", scroll_position)
                page.wait_for_timeout(scroll_pause_ms)
            page.evaluate("() => window.scrollTo(0, 0)")
            page.wait_for_timeout(400)

        if getattr(args, "test_hover", False):
            auto_hover_elements(
                page,
                hover_pause_ms=getattr(args, "hover_pause_ms", 800),
                interaction_scroll_step_px=getattr(args, "interaction_scroll_step_px", 120),
                interaction_scroll_pause_ms=getattr(args, "interaction_scroll_pause_ms", 30),
            )

        video_storage = page.video.path() if page.video else None
        page.close()
        context.close()
        browser.close()

    if not video_storage:
        return False

    record_format = getattr(args, "record_format", "mp4")
    if record_format == "mp4":
        final_video = output_dir / f"{html_name}_recorded.mp4"
        converted = convert_webm_to_mp4(
            video_storage,
            str(final_video),
            fps=getattr(args, "record_fps", 30),
            crf=getattr(args, "video_crf", 18),
        )
        if not converted:
            return False
        os.remove(video_storage)
        return True

    final_video = output_dir / f"{html_name}_recorded.webm"
    shutil.move(video_storage, final_video)
    return True


def default_record_args(**overrides) -> SimpleNamespace:
    """Defaults aligned with WebVR scripts/capture_video.sh (--test_hover). Unknown keys are ignored."""
    allowed = {
        "test_hover": True,
        "show_mouse": True,
        "record_format": "mp4",
        "record_fps": 30,
        "video_crf": 18,
        "viewport_width": 1280,
        "viewport_height": 720,
        "device_scale_factor": 2.0,
        "scroll_steps": 200,
        "scroll_pause_ms": 100,
        "start_wait_ms": 3000,
        "hover_pause_ms": 800,
        "interaction_scroll_step_px": 120,
        "interaction_scroll_pause_ms": 30,
        "headed": False,
    }
    allowed.update({k: v for k, v in overrides.items() if k in allowed})
    if allowed.get("test_hover"):
        allowed["show_mouse"] = True
    return SimpleNamespace(**allowed)


def record_task(args_tuple: tuple[str, dict]) -> tuple[bool, str, str]:
    """Picklable worker for multiprocessing: (html_path, vars(namespace))."""
    html_path, d = args_tuple
    try:
        args = SimpleNamespace(**d)
        ok = record_html_page(html_path, args)
        return ok, html_path, ""
    except Exception as e:
        return False, html_path, str(e)
