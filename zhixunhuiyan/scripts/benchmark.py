from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.pipeline import MultiModalPipeline

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="图片推理速度测试")
    parser.add_argument("--source_dir", required=True, help="待测试图片目录")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "app_config.yaml"), help="配置文件路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = Path(args.source_dir).expanduser().resolve()
    image_paths = [p for p in source_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if not image_paths:
        raise SystemExit("目录中没有可测试图片。")

    pipeline = MultiModalPipeline(args.config)
    timings = []
    for image_path in image_paths:
        frame = cv2.imread(str(image_path))
        start = time.perf_counter()
        pipeline.infer_frame(frame)
        timings.append((time.perf_counter() - start) * 1000.0)
        print(f"{image_path.name}: {timings[-1]:.2f} ms")

    print("-" * 50)
    print(f"测试图片数: {len(timings)}")
    print(f"平均耗时: {statistics.mean(timings):.2f} ms")
    print(f"中位耗时: {statistics.median(timings):.2f} ms")
    print(f"最快耗时: {min(timings):.2f} ms")
    print(f"最慢耗时: {max(timings):.2f} ms")


if __name__ == "__main__":
    main()
