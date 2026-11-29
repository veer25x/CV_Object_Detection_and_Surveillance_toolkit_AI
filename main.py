"""
Surveillance & Computer Vision Toolkit
--------------------------------------
Modules:
  1. Image laboratory (processing, segmentation, descriptors, faces)
  2. YOLO object detection
  3. Video motion / optical flow / tracking
  4. OCR (image or video)
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
import matplotlib

# Use non-interactive backend if no display is available (headless servers)
if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import hog, local_binary_pattern

# Heavy deps imported lazily inside their functions
# from ultralytics import YOLO
# import pytesseract

LOG = logging.getLogger("cvtool")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    root: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    out: Path = field(init=False)
    inputs: Path = field(init=False)

    # Model / processing knobs
    yolo_model: str = "yolo11n.pt"
    tracker_cfg: str = "bytetrack.yaml"
    face_cascade: str = "haarcascade_frontalface_default.xml"

    # Frame sizing
    process_size: tuple[int, int] = (640, 480)   # (w, h) per panel
    dashboard_size: tuple[int, int] = (960, 720)  # display size

    # Motion / flow
    motion_min_area: int = 500
    mog_history: int = 500
    mog_var_threshold: float = 16.0

    # OCR
    ocr_every_n_frames: int = 30
    ocr_psm: int = 11

    def __post_init__(self) -> None:
        self.out = self.root / "outputs"
        self.inputs = self.root / "inputs"
        self.out.mkdir(exist_ok=True, parents=True)
        self.inputs.mkdir(exist_ok=True, parents=True)


CFG = Config()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_image(path: Path | str, size: Optional[tuple[int, int]] = None) -> np.ndarray:
    """Read an image from disk, optionally resizing. Raises if unreadable."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if size:
        img = cv2.resize(img, size)
    return img


def to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


@contextmanager
def video_capture(source: int | str):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video source: {source}")
    try:
        yield cap
    finally:
        cap.release()


# --------------------------------------------------------------------------- #
# 1-4: Image laboratory
# --------------------------------------------------------------------------- #
def _detect_faces(image: np.ndarray, gray: np.ndarray) -> np.ndarray:
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + CFG.face_cascade
    )
    out = image.copy()
    for x, y, w, h in cascade.detectMultiScale(gray, 1.1, 5):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return out


def image_lab(path: Path | str) -> None:
    """Run the full image-processing pipeline and save a dashboard."""
    image = load_image(path, CFG.process_size)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.equalizeHist(gray)
    edges = cv2.Canny(enhanced, 70, 150)

    # Otsu threshold; ensure foreground is white (255)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(binary) > 127:  # foreground is likely the minority — invert
        binary = 255 - binary

    # Connected components -> pseudo-colored segments
    _, labels = cv2.connectedComponents(binary)
    segmented = ((labels * 47) % 255).astype(np.uint8)

    # Descriptors
    features, hog_view = hog(
        gray, pixels_per_cell=(16, 16), cells_per_block=(2, 2), visualize=True
    )
    lbp = local_binary_pattern(gray, 8, 1, method="uniform")
    lbp_hist = np.bincount(lbp.astype(int).ravel(), minlength=10)

    LOG.info("HOG feature count: %d", len(features))
    LOG.info("LBP histogram: %s", lbp_hist.tolist())

    faces = _detect_faces(image, gray)

    panels = {
        "Resized": image,
        "Grayscale": gray,
        "Enhanced": enhanced,
        "Edges": edges,
        "Threshold": binary,
        "Segments": segmented,
        "HOG": hog_view,
        "LBP": lbp,
        "Faces": faces,
    }

    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for ax, (name, img) in zip(axes.flat, panels.items()):
        ax.imshow(to_rgb(img), cmap="gray")
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    out_path = CFG.out / "image_dashboard.png"
    fig.savefig(out_path, dpi=150)
    LOG.info("Saved %s", out_path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 5: YOLO detection
# --------------------------------------------------------------------------- #
def _load_yolo():
    from ultralytics import YOLO  # lazy import
    return YOLO(CFG.yolo_model)


def detect(path: Path | str) -> None:
    """Run YOLO on a single image and save the annotated result."""
    model = _load_yolo()
    result = model(str(path), verbose=False)[0]

    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        LOG.info("%s %.2f", label, box.conf.item())

    annotated = result.plot()
    out_path = CFG.out / "objects.jpg"
    cv2.imwrite(str(out_path), annotated)
    LOG.info("Saved %s", out_path)

    cv2.imshow("YOLO detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --------------------------------------------------------------------------- #
# 8: OCR
# --------------------------------------------------------------------------- #
_tesseract_ready = False


def _ensure_tesseract() -> None:
    global _tesseract_ready
    if _tesseract_ready:
        return
    import pytesseract  # lazy import

    exe = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if not exe:
        candidates = [
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
            Path("/usr/local/bin/tesseract"),
            Path("/opt/homebrew/bin/tesseract"),
        ]
        for c in candidates:
            if c.exists():
                exe = str(c)
                break
    if not exe:
        raise RuntimeError(
            "Tesseract OCR not found. Install it or set TESSERACT_CMD."
        )
    pytesseract.pytesseract.tesseract_cmd = exe
    _tesseract_ready = True


def ocr(frame: np.ndarray) -> str:
    """Extract text from a BGR frame using Tesseract."""
    import pytesseract

    _ensure_tesseract()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    config = f"--psm {CFG.ocr_psm}"
    return pytesseract.image_to_string(binary, config=config).strip()


# --------------------------------------------------------------------------- #
# 6-7, 9: Motion, optical flow, tracking, live dashboard
# --------------------------------------------------------------------------- #
def _build_dashboard(panels: list[np.ndarray]) -> np.ndarray:
    """Stack 4 BGR panels into a 2×2 dashboard, fixing any size mismatch."""
    h, w = CFG.process_size[1], CFG.process_size[0]
    fixed = [
        cv2.resize(p, (w, h)) if p.shape[:2] != (h, w) else p for p in panels
    ]
    top = np.hstack(fixed[:2])
    bottom = np.hstack(fixed[2:])
    return np.vstack([top, bottom])


def _annotate(panel: np.ndarray, title: str) -> None:
    cv2.putText(
        panel, title, (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA,
    )


def video(
    source: int | str,
    tracking: bool = False,
    text: bool = False,
    *,
    interactive: bool = True,
) -> None:
    """Process a video: motion detection, optical flow, optional tracking/OCR."""
    model = _load_yolo() if tracking else None
    bg = cv2.createBackgroundSubtractorMOG2(
        history=CFG.mog_history,
        varThreshold=CFG.mog_var_threshold,
        detectShadows=False,  # avoids shadow "ghost" contours
    )
    out_path = CFG.out / "processed_video.mp4"
    ocr_log: list[str] = []

    with video_capture(source) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = CFG.process_size
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w * 2, h * 2),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter for {out_path}")

        prev, count = None, 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame, (w, h))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # --- Motion ---
                mask = bg.apply(frame)
                motion = frame.copy()
                contours, _ = cv2.findContours(
                    mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for c in contours:
                    if cv2.contourArea(c) > CFG.motion_min_area:
                        x, y, cw, ch = cv2.boundingRect(c)
                        cv2.rectangle(motion, (x, y), (x + cw, y + ch),
                                      (0, 255, 255), 2)

                # --- Optical flow ---
                flow_view = np.zeros_like(frame)
                if prev is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev, gray, None,
                        0.5, 3, 15, 3, 5, 1.2, 0,
                    )
                    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                    hsv = np.zeros_like(frame)
                    # hue in OpenCV is 0-179, not 0-90 deg
                    hsv[..., 0] = (ang * 180 / (np.pi * 2)).astype(np.uint8)
                    hsv[..., 1] = 255
                    hsv[..., 2] = cv2.normalize(
                        mag, None, 0, 255, cv2.NORM_MINMAX
                    ).astype(np.uint8)
                    flow_view = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
                prev = gray

                # --- Tracking ---
                if model is not None:
                    tracked = model.track(
                        frame, persist=True,
                        tracker=CFG.tracker_cfg, verbose=False,
                    )[0].plot()
                else:
                    tracked = frame.copy()

                # --- OCR ---
                if text and count % CFG.ocr_every_n_frames == 0:
                    try:
                        txt = ocr(frame)
                        if txt:
                            ocr_log.append(f"Frame {count}: {txt}")
                    except Exception as exc:  # don't kill the video on OCR
                        LOG.warning("OCR frame %d failed: %s", count, exc)

                # --- Dashboard ---
                panels = [
                    tracked,
                    motion,
                    cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
                    flow_view,
                ]
                titles = [
                    "YOLO tracking" if tracking else "Original",
                    "Motion", "Foreground", "Optical flow",
                ]
                for panel, title in zip(panels, titles):
                    _annotate(panel, title)

                dashboard = _build_dashboard(panels)
                writer.write(dashboard)

                if interactive:
                    cv2.imshow(
                        "Surveillance dashboard - Q to exit",
                        cv2.resize(dashboard, CFG.dashboard_size),
                    )
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                count += 1
        finally:
            writer.release()
            cv2.destroyAllWindows()

    if text and ocr_log:
        log_path = CFG.out / "video_ocr.txt"
        log_path.write_text("\n".join(ocr_log), encoding="utf-8")
        LOG.info("Saved OCR log -> %s", log_path)

    LOG.info("Processed frames: %d", count)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _prompt(prompt: str, default: str) -> str:
    val = input(f"{prompt} [{default}]: ").strip()
    return val or default


def interactive_menu() -> None:
    while True:
        print("\n=== CV Toolkit ===")
        print("1. Image laboratory")
        print("2. YOLO detection")
        print("3. Video motion/tracking")
        print("4. OCR on image")
        print("0. Exit")
        choice = input("Select module: ").strip()
        try:
            if choice == "1":
                image_lab(_prompt("Image path", str(CFG.inputs / "astronaut.jpg")))
            elif choice == "2":
                detect(_prompt("Image path", str(CFG.inputs / "cat.jpg")))
            elif choice == "3":
                src = _prompt("Video path (0 = webcam)", str(CFG.inputs / "motion_demo.mp4"))
                src_arg: int | str = 0 if src == "0" else src
                tracking = _prompt("Enable YOLO tracking? (y/n)", "n").lower() == "y"
                text = _prompt("Enable video OCR? (y/n)", "n").lower() == "y"
                video(src_arg, tracking, text)
            elif choice == "4":
                img = load_image(_prompt("Image path", str(CFG.inputs / "ocr_sign.png")))
                result = ocr(img)
                print(result)
                (CFG.out / "ocr.txt").write_text(result, encoding="utf-8")
            elif choice == "0":
                break
            else:
                print("Unknown option.")
        except Exception as exc:
            LOG.exception("Command failed: %s", exc)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Surveillance & CV Toolkit")
    sub = p.add_subparsers(dest="cmd")

    s1 = sub.add_parser("image", help="Image laboratory")
    s1.add_argument("path", type=Path)

    s2 = sub.add_parser("detect", help="YOLO detection on an image")
    s2.add_argument("path", type=Path)

    s3 = sub.add_parser("video", help="Video motion/tracking")
    s3.add_argument("source", help="Video path or '0' for webcam")
    s3.add_argument("--tracking", action="store_true")
    s3.add_argument("--ocr", action="store_true")
    s3.add_argument("--headless", action="store_true")

    s4 = sub.add_parser("ocr", help="OCR on an image")
    s4.add_argument("path", type=Path)

    return p


def main(argv: Optional[Iterable[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args(argv)

    if args.cmd is None:
        interactive_menu()
    elif args.cmd == "image":
        image_lab(args.path)
    elif args.cmd == "detect":
        detect(args.path)
    elif args.cmd == "video":
        video(
            int(args.source) if args.source == "0" else args.source,
            tracking=args.tracking,
            text=args.ocr,
            interactive=not args.headless,
        )
    elif args.cmd == "ocr":
        result = ocr(load_image(args.path))
        print(result)
        (CFG.out / "ocr.txt").write_text(result, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
