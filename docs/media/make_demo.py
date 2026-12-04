from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEDIA_DIR = PROJECT_ROOT / "docs" / "media"
INPUT_IMAGE = PROJECT_ROOT / "datasets" / "images" / "crowd.jpg"
CSRNET_CHECKPOINT = PROJECT_ROOT / "models" / "csrnet" / "PartAmodel_best.pth.tar"

VIEWPORT = {"width": 1280, "height": 720}
GIF_WIDTH = 900
FRAME_DURATION_MS = 2000
MAX_GIF_BYTES = 5 * 1024 * 1024


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(url: str, timeout_seconds: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.5)
    raise TimeoutError(f"Streamlit server did not become ready at {url} within {timeout_seconds}s")


def _wait_for_streamlit_idle(page: Page, timeout_ms: int = 30000) -> None:
    page.wait_for_function(
        """() => {
            const running = document.querySelector('[data-testid="stStatusWidget"]');
            const spinners = document.querySelectorAll('[data-testid="stSpinner"]');
            return (!running || running.innerText.trim() === '') && spinners.length === 0;
        }""",
        timeout=timeout_ms,
    )
    page.wait_for_timeout(400)


def _assert_no_errors(page: Page, context_label: str) -> None:
    exceptions = page.locator('[data-testid="stException"]')
    if exceptions.count() > 0:
        raise RuntimeError(f"Streamlit exception on {context_label}: {exceptions.first.inner_text()}")
    errors = page.locator('[data-testid="stAlert"]').filter(has_text="Không xử lý được")
    if errors.count() > 0:
        raise RuntimeError(f"Streamlit error alert on {context_label}: {errors.first.inner_text()}")


def _select_sidebar_page(page: Page, page_name: str) -> None:
    sidebar = page.locator('[data-testid="stSidebar"]')
    sidebar.get_by_role("combobox").first.click()
    option = page.get_by_role("option", name=page_name, exact=True).first
    option.wait_for(state="visible", timeout=10000)
    option.click()
    _wait_for_streamlit_idle(page)


def _scroll_main_to_top(page: Page) -> None:
    page.evaluate(
        """() => {
            const main = document.querySelector('[data-testid="stMain"]') || document.querySelector('section.main');
            if (main) main.scrollTop = 0;
            window.scrollTo(0, 0);
        }"""
    )
    page.wait_for_timeout(200)


def _build_gif(frame_paths: list[Path], output_gif: Path) -> None:
    resized: list[Image.Image] = []
    for path in frame_paths:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            target_height = round(rgb.height * GIF_WIDTH / rgb.width)
            frame = rgb.resize((GIF_WIDTH, target_height), Image.Resampling.LANCZOS)
            resized.append(frame.quantize(colors=256, method=Image.Quantize.MEDIANCUT))

    output_gif.parent.mkdir(parents=True, exist_ok=True)
    resized[0].save(
        output_gif,
        save_all=True,
        append_images=resized[1:],
        duration=FRAME_DURATION_MS,
        loop=0,
        optimize=True,
    )
    size_bytes = output_gif.stat().st_size
    if size_bytes > MAX_GIF_BYTES:
        raise RuntimeError(f"Generated GIF exceeds 5 MB limit ({size_bytes} bytes)")


def main() -> None:
    if not INPUT_IMAGE.is_file():
        raise FileNotFoundError(
            f"Missing input image: {INPUT_IMAGE}. Place crowd.jpg at datasets/images/crowd.jpg before running."
        )

    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--server.address",
            "127.0.0.1",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        _wait_for_server(url, timeout_seconds=45.0)

        with tempfile.TemporaryDirectory(prefix="crowdvision_demo_") as temp_dir_str:
            temp_dir = Path(temp_dir_str)
            captured_frames: list[Path] = []

            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True)
                context = browser.new_context(viewport=VIEWPORT, device_scale_factor=1)
                page = context.new_page()

                # 1. Dashboard
                page.goto(url, wait_until="domcontentloaded", timeout=30000)
                page.locator('[data-testid="stMetric"]').first.wait_for(state="visible", timeout=25000)
                _wait_for_streamlit_idle(page)
                _assert_no_errors(page, "Dashboard")
                _scroll_main_to_top(page)
                dashboard_png = temp_dir / "01_dashboard.png"
                page.screenshot(path=str(dashboard_png))
                captured_frames.append(dashboard_png)

                # 2. Phân tích ảnh (YOLO + CSRNet if checkpoint exists)
                _select_sidebar_page(page, "Phân tích ảnh")
                page.locator('h1:has-text("Phân tích ảnh")').wait_for(state="visible", timeout=15000)
                page.locator('[data-testid="stFileUploader"] input[type="file"]').set_input_files(str(INPUT_IMAGE))
                if CSRNET_CHECKPOINT.is_file():
                    csr_label = page.locator("label").filter(has_text="CSRNet (mật độ)").first
                    csr_label.wait_for(state="visible", timeout=10000)
                    csr_label.click()
                    _wait_for_streamlit_idle(page)
                analyze_btn = page.locator("button").filter(has_text="Phân tích ảnh").first
                analyze_btn.wait_for(state="visible", timeout=20000)
                analyze_btn.click()

                if CSRNET_CHECKPOINT.is_file():
                    metric_locator = page.locator('[data-testid="stMetric"]').filter(has_text="YOLO (số người)").first
                else:
                    metric_locator = page.locator('[data-testid="stMetric"]').filter(has_text="Số người dự đoán").first
                metric_locator.wait_for(state="visible", timeout=120000)
                page.locator('[data-testid="stImage"]').nth(1).wait_for(state="visible", timeout=30000)
                _wait_for_streamlit_idle(page, timeout_ms=120000)
                _assert_no_errors(page, "Phân tích ảnh")
                metric_locator.evaluate("el => el.scrollIntoView({block: 'start'})")
                page.wait_for_timeout(400)
                yolo_png = temp_dir / "02_image_analysis.png"
                page.screenshot(path=str(yolo_png))
                captured_frames.append(yolo_png)

                # 3. Giám sát video
                _select_sidebar_page(page, "Giám sát video")
                page.locator('h1:has-text("Giám sát video")').wait_for(state="visible", timeout=15000)
                _wait_for_streamlit_idle(page)
                _assert_no_errors(page, "Giám sát video")
                _scroll_main_to_top(page)
                video_png = temp_dir / "03_video_monitoring.png"
                page.screenshot(path=str(video_png))
                captured_frames.append(video_png)

                # 4. Báo cáo & đánh giá
                _select_sidebar_page(page, "Báo cáo & đánh giá")
                page.locator('h1:has-text("Báo cáo phiên phân tích")').wait_for(state="visible", timeout=15000)
                page.locator('[data-testid="stDataFrame"]').first.wait_for(state="visible", timeout=15000)
                _wait_for_streamlit_idle(page)
                _assert_no_errors(page, "Báo cáo & đánh giá")
                _scroll_main_to_top(page)
                reports_png = temp_dir / "04_evaluation_reports.png"
                page.screenshot(path=str(reports_png))
                captured_frames.append(reports_png)

                browser.close()

            MEDIA_DIR.mkdir(parents=True, exist_ok=True)
            demo_gif = MEDIA_DIR / "demo.gif"
            _build_gif(captured_frames, demo_gif)

            # Save 3 static screenshots matching README.md.
            (MEDIA_DIR / "screenshot-dashboard.png").write_bytes(dashboard_png.read_bytes())
            (MEDIA_DIR / "screenshot-yolo-detection.png").write_bytes(yolo_png.read_bytes())
            (MEDIA_DIR / "screenshot-evaluation-reports.png").write_bytes(reports_png.read_bytes())

            print(
                f"Captured {len(captured_frames)} frames -> {demo_gif} ({demo_gif.stat().st_size} bytes)"
            )
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=5)


if __name__ == "__main__":
    main()

