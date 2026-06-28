from __future__ import annotations

from app.config import resolve_project_path
from app.utils.download_utils import download_hf_model


class ModelManager:
    def __init__(self, config: dict):
        self.config = config
        self.device = self._resolve_device()
        self._general_model = None
        self._plate_model = None
        self.plate_model_error = ""

    def _resolve_device(self):
        requested = self.config.get("general_model", {}).get("device", "auto")
        if requested != "auto":
            return requested
        try:
            import torch

            return 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @property
    def general_model(self):
        if self._general_model is None:
            from ultralytics import YOLO

            weights = self.config.get("general_model", {}).get("weights", "yolo11n.pt")
            self._general_model = YOLO(weights)
        return self._general_model

    @property
    def plate_model(self):
        if self._plate_model is None:
            self._plate_model = self._load_plate_model()
        return self._plate_model

    def _load_plate_model(self):
        plate_cfg = self.config.get("plate_model", {})
        if not plate_cfg.get("enabled", True):
            return None

        local_path = resolve_project_path(self.config, plate_cfg.get("local_path", "data/weights/license_plate.pt"))
        local_path.parent.mkdir(parents=True, exist_ok=True)

        if not local_path.exists():
            try:
                download_hf_model(
                    repo_id=plate_cfg.get("hf_repo", "morsetechlab/yolov11-license-plate-detection"),
                    local_path=local_path,
                    preferred_files=plate_cfg.get("preferred_files", []),
                )
            except Exception as exc:
                self.plate_model_error = f"车牌模型下载失败：{exc}"
                return None

        try:
            from ultralytics import YOLO

            return YOLO(str(local_path))
        except Exception as exc:
            self.plate_model_error = f"车牌模型加载失败：{exc}"
            return None

    def predict_general(self, frame):
        cfg = self.config.get("general_model", {})
        return self.general_model.predict(
            source=frame,
            conf=float(cfg.get("conf", 0.35)),
            iou=float(cfg.get("iou", 0.45)),
            imgsz=int(cfg.get("imgsz", 640)),
            device=self.device,
            verbose=False,
        )[0]

    def predict_plate(self, frame):
        if self.plate_model is None:
            return None
        cfg = self.config.get("plate_model", {})
        return self.plate_model.predict(
            source=frame,
            conf=float(cfg.get("conf", 0.30)),
            iou=float(cfg.get("iou", 0.45)),
            device=self.device,
            verbose=False,
        )[0]
