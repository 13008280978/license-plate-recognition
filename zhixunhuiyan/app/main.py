from __future__ import annotations

import socket
from pathlib import Path
from shutil import copy2

from app.core.pipeline import MultiModalPipeline
from app.ui.gradio_app import build_app

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".mpeg", ".mpg"}


def _is_port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def _pick_server_port(host: str, preferred_port: int, max_port_checks: int = 20) -> int:
    for port in range(preferred_port, preferred_port + max_port_checks):
        if _is_port_available(host, port):
            if port != preferred_port:
                print(f"[WARN] ?? {preferred_port} ?????????????? {port}?")
            return port
    raise OSError(
        f"??????? {preferred_port}-{preferred_port + max_port_checks - 1} ??????????? --port ???????"
    )


def launch_app(config_path: str, host: str = "127.0.0.1", port: int = 7860, share: bool = False) -> None:
    app = build_app(config_path)
    server_port = _pick_server_port(host, port)
    app.launch(server_name=host, server_port=server_port, share=share, inbrowser=True)


def cli_process(source: str, output: str | None = None, config_path: str | None = None) -> dict:
    pipeline = MultiModalPipeline(config_path)
    source_path = Path(source).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"????????{source_path}")

    suffix = source_path.suffix.lower()
    if suffix in IMAGE_EXTS:
        return pipeline.process_image_path(str(source_path), output_path=output)

    if suffix in VIDEO_EXTS:
        result = pipeline.process_video(str(source_path))
        if output:
            output_path = Path(output).expanduser().resolve()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            copy2(result["video_path"], output_path)
            result["video_path"] = str(output_path)
        return result

    raise ValueError("???????????? CLI ???")


def camera_process(camera_index: int = 0, config_path: str | None = None, enable_plate: bool | None = None) -> dict:
    pipeline = MultiModalPipeline(config_path)
    return pipeline.process_camera(camera_index=camera_index, enable_plate=enable_plate)
