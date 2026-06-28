from __future__ import annotations

from pathlib import Path
from shutil import copy2

from huggingface_hub import hf_hub_download, list_repo_files


def choose_model_file(files: list[str], preferred_files: list[str] | None = None) -> str:
    preferred_files = preferred_files or []
    for filename in preferred_files:
        if filename in files:
            return filename
    pt_files = sorted([f for f in files if f.endswith(".pt")], key=lambda x: (x.count("/"), len(x), x))
    if pt_files:
        return pt_files[0]
    onnx_files = sorted([f for f in files if f.endswith(".onnx")], key=lambda x: (x.count("/"), len(x), x))
    if onnx_files:
        return onnx_files[0]
    raise FileNotFoundError("未在 Hugging Face 仓库中找到可用的模型文件（.pt 或 .onnx）。")


def download_hf_model(repo_id: str, local_path: str | Path, preferred_files: list[str] | None = None) -> Path:
    destination = Path(local_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    repo_files = list_repo_files(repo_id)
    filename = choose_model_file(repo_files, preferred_files)
    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(destination.parent),
        )
    )
    if downloaded.resolve() != destination.resolve():
        copy2(downloaded, destination)
        return destination
    return downloaded
