"""
Play a recorded video at half speed and save frames with SPACE.

Useful when you want to pick only the good ball frames by hand.

SPACE = save current frame (ball) → dataset/football/raw/
N     = save negative (no ball) → dataset/football/negatives/
      + yolo/train/images/ + empty yolo/train/labels/*.txt
A     = jump back 1 seconds
D     = jump forward 1 seconds
P     = pause / resume
Q     = quit

Example:
  python tools/review_video.py dataset/football/videos/football_000003.mp4
  python tools/review_video.py dataset/football/videos/football_000003.mp4 --speed 0.25
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import sys
from pathlib import Path

import cv2


# --- settings ---
CLASS_NAME = "football"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "dataset" / CLASS_NAME / "raw"
NEGATIVE_DIR = PROJECT_ROOT / "dataset" / CLASS_NAME / "negatives"
YOLO_TRAIN_IMAGES = PROJECT_ROOT / "dataset" / CLASS_NAME / "yolo" / "train" / "images"
YOLO_TRAIN_LABELS = PROJECT_ROOT / "dataset" / CLASS_NAME / "yolo" / "train" / "labels"
NEGATIVE_PREFIX = "negative"
DEFAULT_SPEED = 0.5
SEEK_SECONDS = 1.0
JPEG_QUALITY = 95
WINDOW_NAME = "Scorejury Review — SPACE ball | N negative | A/D seek | Q quit"


def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def next_image_index(output_dir: Path, prefix: str) -> int:
    existing = list(output_dir.glob(f"{prefix}_*.jpg"))
    if not existing:
        return 1

    indices = []
    for file_path in existing:
        parts = file_path.stem.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            indices.append(int(parts[1]))

    return (max(indices) + 1) if indices else 1


def resolve_video_path(raw: Path) -> Path:
    path = raw if raw.is_absolute() else (Path.cwd() / raw).resolve()
    if not path.exists():
        alt = PROJECT_ROOT / raw
        if alt.exists():
            return alt.resolve()
        raise FileNotFoundError(f"Video not found: {raw}")
    return path


def draw_overlay(
    frame,
    frame_index: int,
    total_frames: int,
    saved_count: int,
    negative_count: int,
    paused: bool,
    speed: float,
):
    display = frame.copy()
    status = "PAUSED" if paused else f"PLAY {speed:.2f}x"
    colour = (0, 255, 255) if paused else (0, 255, 0)

    lines = [
        f"{status}  frame {frame_index}/{total_frames}",
        f"Ball frames saved: {saved_count}",
        f"Negatives saved: {negative_count}",
        "SPACE = ball | N = negative | A/D = +/-1s | P = pause | Q = quit",
    ]

    y = 30
    for line in lines:
        cv2.putText(
            display,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            colour,
            2,
            cv2.LINE_AA,
        )
        y += 28

    return display


def next_negative_index(*dirs: Path) -> int:
    """Next index across negatives archive and YOLO train folders."""
    indices: list[int] = []
    for output_dir in dirs:
        for file_path in output_dir.glob(f"{NEGATIVE_PREFIX}_*.jpg"):
            parts = file_path.stem.rsplit("_", 1)
            if len(parts) == 2 and parts[1].isdigit():
                indices.append(int(parts[1]))
    return (max(indices) + 1) if indices else 1


def save_negative_frame(
    frame,
    index: int,
    negative_dir: Path,
    yolo_images_dir: Path,
    yolo_labels_dir: Path,
) -> Path | None:
    """
    Save a training negative: image + empty YOLO label file.

    Also keeps a copy in dataset/football/negatives/ for reference.
    """
    filename = f"{NEGATIVE_PREFIX}_{index:06d}.jpg"
    label_name = f"{NEGATIVE_PREFIX}_{index:06d}.txt"

    archive_path = negative_dir / filename
    yolo_image_path = yolo_images_dir / filename
    yolo_label_path = yolo_labels_dir / label_name

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    if not cv2.imwrite(str(archive_path), frame, encode_params):
        print(f"Failed to save {archive_path}", file=sys.stderr)
        return None
    if not cv2.imwrite(str(yolo_image_path), frame, encode_params):
        print(f"Failed to save {yolo_image_path}", file=sys.stderr)
        archive_path.unlink(missing_ok=True)
        return None

    yolo_label_path.write_text("")
    return archive_path


def save_frame(frame, output_dir: Path, prefix: str, index: int) -> Path | None:
    output_path = output_dir / f"{prefix}_{index:06d}.jpg"
    ok = cv2.imwrite(
        str(output_path),
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
    )
    if not ok:
        print(f"Failed to save {output_path}", file=sys.stderr)
        return None
    return output_path


def review_video(
    video_path: Path,
    output_dir: Path,
    negative_dir: Path,
    class_name: str,
    speed: float,
) -> tuple[int, int]:
    ensure_output_dir(output_dir)
    ensure_output_dir(negative_dir)
    ensure_output_dir(YOLO_TRAIN_IMAGES)
    ensure_output_dir(YOLO_TRAIN_LABELS)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Couldn't open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1:
        fps = 30.0

    delay_ms = max(1, int(1000.0 / (fps * speed)))
    seek_frames = max(1, int(round(fps * SEEK_SECONDS)))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    next_index = next_image_index(output_dir, class_name)
    next_neg_idx = next_negative_index(negative_dir, YOLO_TRAIN_IMAGES)
    saved_count = 0
    negative_count = 0
    paused = False
    frame_index = 0
    frame = None

    print(f"Video: {video_path}")
    print(f"Source FPS: {fps:.1f} | playback: {speed}x | frame delay: {delay_ms} ms")
    print(f"Arrow seek: {SEEK_SECONDS:.0f}s ({seek_frames} frames)")
    print(f"Ball frames -> {output_dir}")
    print(f"Negatives   -> {negative_dir}")
    print(f"YOLO train  -> {YOLO_TRAIN_IMAGES} (+ empty labels)")
    print(f"Starting at: {class_name}_{next_index:06d}.jpg / negative_{next_neg_idx:06d}.jpg")
    print("SPACE = ball | N = negative | A/D = +/-1s | P = pause | Q = quit")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    def seek(delta_frames: int) -> None:
        nonlocal frame, frame_index

        # frame_index is 1-based for the currently displayed frame.
        current_zero_based = max(frame_index - 1, 0)
        target = current_zero_based + delta_frames
        target = max(0, target)
        if total_frames > 0:
            target = min(target, total_frames - 1)

        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, next_frame = cap.read()
        if not ok or next_frame is None:
            print(f"Couldn't seek to frame {target + 1}", file=sys.stderr)
            return

        frame = next_frame
        frame_index = target + 1
        direction = "forward" if delta_frames > 0 else "back"
        print(f"Jumped {direction} to frame {frame_index}/{total_frames}")

    while True:
        if not paused or frame is None:
            ok, next_frame = cap.read()
            if not ok or next_frame is None:
                print("End of video.")
                break
            frame = next_frame
            frame_index += 1

        display = draw_overlay(
            frame,
            frame_index,
            total_frames,
            saved_count,
            negative_count,
            paused,
            speed,
        )
        cv2.imshow(WINDOW_NAME, display)

        key = cv2.waitKey(delay_ms if not paused else 50) & 0xFF

        if key in (ord("a"), ord("A")):
            seek(-seek_frames)
        elif key in (ord("d"), ord("D")):
            seek(seek_frames)
        elif key == ord(" "):
            path = save_frame(frame, output_dir, class_name, next_index)
            if path is not None:
                print(f"Saved ball frame {path.name} (video frame {frame_index})")
                next_index += 1
                saved_count += 1
        elif key in (ord("n"), ord("N")):
            path = save_negative_frame(
                frame,
                next_neg_idx,
                negative_dir,
                YOLO_TRAIN_IMAGES,
                YOLO_TRAIN_LABELS,
            )
            if path is not None:
                label_path = YOLO_TRAIN_LABELS / f"{NEGATIVE_PREFIX}_{next_neg_idx:06d}.txt"
                print(
                    f"Saved negative {path.name} + YOLO label {label_path.name} "
                    f"(video frame {frame_index})"
                )
                next_neg_idx += 1
                negative_count += 1
        elif key in (ord("p"), ord("P")):
            paused = not paused
            print("Paused." if paused else "Playing.")
        elif key in (ord("q"), ord("Q")):
            break

    cap.release()
    cv2.destroyAllWindows()
    return saved_count, negative_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play a video slowly and save frames with SPACE."
    )
    parser.add_argument(
        "video",
        type=Path,
        help="Path to the .mp4 to review",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=DEFAULT_SPEED,
        help=f"Playback speed (default: {DEFAULT_SPEED})",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.speed <= 0:
        print("--speed must be > 0", file=sys.stderr)
        return 1

    try:
        video_path = resolve_video_path(args.video)
        saved, negatives = review_video(
            video_path, OUTPUT_DIR, NEGATIVE_DIR, CLASS_NAME, args.speed
        )
        print(f"Done. Saved {saved} ball frame(s) and {negatives} negative(s).")
        return 0
    except (FileNotFoundError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
