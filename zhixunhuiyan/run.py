from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path

REQUIRED_MODULES = {
    "yaml": "pyyaml",
    "cv2": "opencv-python",
    "gradio": "gradio",
    "ultralytics": "ultralytics",
    "easyocr": "easyocr",
    "PIL": "pillow",
    "pandas": "pandas",
    "huggingface_hub": "huggingface-hub",
}

def find_missing_packages() -> list[str]:
    missing: list[str] = []
    for module_name, package_name in REQUIRED_MODULES.items():
        try:
            importlib.import_module(module_name)
        except Exception:
            missing.append(package_name)
    return sorted(set(missing))


def install_requirements(requirements_path: Path) -> None:
    print("[INFO] 正在自动安装依赖，请稍候...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", str(requirements_path)])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="智巡慧眼项目启动器")
    parser.add_argument("--mode", choices=["web", "cli", "camera"], default="web", help="运行模式：web、cli 或 camera")
    parser.add_argument("--source", type=str, default="", help="CLI 模式下的图片或视频路径")
    parser.add_argument("--output", type=str, default="", help="CLI 模式下输出路径（可选）")
    parser.add_argument("--config", type=str, default="configs/app_config.yaml", help="配置文件路径")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web UI 监听地址")
    parser.add_argument("--port", type=int, default=7860, help="Web UI 端口")
    parser.add_argument("--share", action="store_true", help="是否生成外网分享链接")
    parser.add_argument("--camera-index", type=int, default=0, help="本地摄像头编号，默认 0")
    parser.add_argument("--disable-plate", action="store_true", help="在实时摄像头模式下关闭车牌识别")
    parser.add_argument("--skip-install", action="store_true", help="跳过自动安装依赖")
    return parser.parse_args()


def main() -> None:
    project_root = Path(__file__).resolve().parent
    requirements_path = project_root / "requirements.txt"
    args = parse_args()

    missing = find_missing_packages()
    if missing and not args.skip_install:
        try:
            install_requirements(requirements_path)
        except subprocess.CalledProcessError as exc:
            print("[ERROR] 依赖自动安装失败。")
            print("[ERROR] 请手动执行：python -m pip install -r requirements.txt")
            raise SystemExit(exc.returncode) from exc

    from app.main import camera_process, cli_process, launch_app

    config_path = str((project_root / args.config).resolve()) if not Path(args.config).is_absolute() else args.config

    if args.mode == "web":
        launch_app(config_path=config_path, host=args.host, port=args.port, share=args.share)
        return

    if args.mode == "camera":
        result = camera_process(
            camera_index=args.camera_index,
            config_path=config_path,
            enable_plate=not args.disable_plate,
        )
        print("[DONE] 实时摄像头检测已结束。")
        for key, value in result.items():
            print(f"- {key}: {value}")
        return

    if not args.source:
        raise SystemExit("CLI 模式必须传入 --source 路径，例如：python run.py --mode cli --source demo.mp4")

    source_path = str((project_root / args.source).resolve()) if not Path(args.source).is_absolute() else args.source
    output_path = ""
    if args.output:
        output_path = str((project_root / args.output).resolve()) if not Path(args.output).is_absolute() else args.output

    result = cli_process(source=source_path, output=output_path or None, config_path=config_path)
    print("[DONE] 处理完成。输出如下：")
    for key, value in result.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    main()
