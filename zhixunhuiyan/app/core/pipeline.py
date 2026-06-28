from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import pandas as pd

from app.config import load_config
from app.constants import get_super_category
from app.core.model_manager import ModelManager
from app.core.ocr_engine import PlateOCREngine
from app.core.rule_engine import RuleEngine
from app.core.visualizer import Visualizer
from app.utils.geometry import expand_box
from app.utils.io_utils import ensure_project_dir, now_str, save_json
from app.utils.text_utils import build_scene_report, summarize_classes


class MultiModalPipeline:
    def __init__(self, config_path: str | None = None):
        self.config = load_config(config_path)
        self.model_manager = ModelManager(self.config)
        self.ocr_engine = PlateOCREngine(self.config)
        self.rule_engine = RuleEngine(self.config)
        self.visualizer = Visualizer(self.config)

    @staticmethod
    def _lookup_name(names, idx: int) -> str:
        if isinstance(names, dict):
            return str(names.get(idx, idx))
        if isinstance(names, (list, tuple)) and 0 <= idx < len(names):
            return str(names[idx])
        return str(idx)

    def _parse_general_detections(self, results) -> list[dict]:
        detections: list[dict] = []
        if results is None or getattr(results, "boxes", None) is None:
            return detections
        for box in results.boxes:
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            score = float(box.conf[0]) if box.conf is not None else 0.0
            cls_idx = int(box.cls[0]) if box.cls is not None else -1
            class_name = self._lookup_name(results.names, cls_idx)
            category = get_super_category(class_name)
            detections.append(
                {
                    "bbox": xyxy,
                    "score": score,
                    "class_name": class_name,
                    "category": category,
                    "category_label": self.config.get("labels", {}).get("chinese_names", {}).get(category, category),
                }
            )
        return detections

    def _parse_plate_detections(self, results, frame, ocr_mode: str = "fast") -> list[dict]:
        plate_records: list[dict] = []
        if results is None or getattr(results, "boxes", None) is None:
            return plate_records
        pad_ratio = float(self.config.get("plate_model", {}).get("crop_padding_ratio", 0.08))
        for box in results.boxes:
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            score = float(box.conf[0]) if box.conf is not None else 0.0
            crop_x1, crop_y1, crop_x2, crop_y2 = expand_box(xyxy, frame.shape, pad_ratio=pad_ratio)
            crop = frame[crop_y1:crop_y2, crop_x1:crop_x2].copy()
            ocr_result = self.ocr_engine.recognize(crop, mode=ocr_mode)
            plate_records.append(
                {
                    "bbox": [crop_x1, crop_y1, crop_x2, crop_y2],
                    "score": score,
                    "text": ocr_result.get("text", ""),
                    "ocr_confidence": float(ocr_result.get("confidence", 0.0)),
                    "ocr_candidates": ocr_result.get("candidates", []),
                }
            )
        return plate_records

    def _build_stats(self, detections: list[dict], plates: list[dict], latency_ms: float) -> dict:
        person_count = sum(1 for item in detections if item.get("category") == "person")
        animal_count = sum(1 for item in detections if item.get("category") == "animal")
        object_count = sum(1 for item in detections if item.get("category") == "object")
        class_summary = summarize_classes(item.get("class_name", "") for item in detections)
        return {
            "person_count": int(person_count),
            "animal_count": int(animal_count),
            "object_count": int(object_count),
            "plate_count": int(len(plates)),
            "latency_ms": float(round(latency_ms, 2)),
            "class_summary": class_summary,
            "device": str(self.model_manager.device),
            "plate_model_ready": bool(self.model_manager.plate_model is not None),
            "plate_model_error": self.model_manager.plate_model_error,
            "ocr_ready": bool(self.ocr_engine.enabled),
            "ocr_error": self.ocr_engine.error_message,
        }

    def infer_frame(self, frame_bgr, enable_plate: bool | None = None, ocr_mode: str = "fast") -> dict:
        if frame_bgr is None:
            raise ValueError("输入画面为空。")

        use_plate = bool(self.config.get("plate_model", {}).get("enabled", True)) if enable_plate is None else bool(enable_plate)
        start_time = time.perf_counter()
        general_results = self.model_manager.predict_general(frame_bgr)
        plate_results = self.model_manager.predict_plate(frame_bgr) if use_plate else None
        detections = self._parse_general_detections(general_results)
        plates = self._parse_plate_detections(plate_results, frame_bgr, ocr_mode=ocr_mode) if use_plate else []
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        stats = self._build_stats(detections, plates, latency_ms)
        alerts = self.rule_engine.evaluate(detections, plates, image_shape=frame_bgr.shape)
        report = build_scene_report(stats, alerts, plates)
        annotated = self.visualizer.draw(frame_bgr, detections, plates, stats, alerts)
        return {
            "annotated_frame": annotated,
            "detections": detections,
            "plates": plates,
            "alerts": alerts,
            "stats": stats,
            "report": report,
        }

    def process_image_path(self, image_path: str, output_path: str | None = None) -> dict:
        source = Path(image_path)
        frame = cv2.imread(str(source))
        if frame is None:
            raise ValueError(f"无法读取图片：{source}")
        result = self.infer_frame(frame, ocr_mode="accurate")
        outputs_dir = ensure_project_dir(self.config, self.config.get("outputs", {}).get("root_dir", "data/outputs"))
        suffix = source.suffix if source.suffix else ".jpg"
        target = Path(output_path) if output_path else outputs_dir / f"{source.stem}_annotated_{now_str()}{suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), result["annotated_frame"])
        payload = {key: value for key, value in result.items() if key != "annotated_frame"}
        result_json = save_json(payload, target.with_suffix(".json"))
        return {
            "image_path": str(target.resolve()),
            "result_json": str(result_json.resolve()),
            "report": result["report"],
        }

    def _build_video_summary_text(self, summary: dict) -> str:
        plates = summary.get("unique_plates", [])
        return (
            f"视频共处理 {summary.get('processed_frames', 0)} 帧，最高人数 {summary.get('max_person_count', 0)}，"
            f"动物峰值 {summary.get('max_animal_count', 0)}，累计告警 {summary.get('total_alerts', 0)} 次。"
            + (f"识别到车牌：{'、'.join(plates[:8])}。" if plates else "未识别到稳定车牌文本。")
        )

    def process_video(self, video_path: str, progress_callback=None) -> dict:
        source = Path(video_path)
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise ValueError(f"无法读取视频：{source}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        stride = max(1, int(self.config.get("video", {}).get("process_every_n_frame", 1)))
        codec = self.config.get("video", {}).get("codec", "mp4v")

        outputs_dir = ensure_project_dir(self.config, self.config.get("outputs", {}).get("root_dir", "data/outputs"))
        logs_dir = ensure_project_dir(self.config, self.config.get("outputs", {}).get("logs_dir", "data/logs"))
        stamp = now_str()
        video_output = outputs_dir / f"{source.stem}_annotated_{stamp}.mp4"
        detection_csv = logs_dir / f"{source.stem}_detections_{stamp}.csv"
        alert_csv = logs_dir / f"{source.stem}_alerts_{stamp}.csv"
        summary_json = logs_dir / f"{source.stem}_summary_{stamp}.json"

        writer = cv2.VideoWriter(str(video_output), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        detection_rows: list[dict] = []
        alert_rows: list[dict] = []
        unique_plates: set[str] = set()
        processed_frames = 0
        max_person_count = 0
        max_animal_count = 0

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % stride == 0:
                frame_result = self.infer_frame(frame)
                annotated = frame_result["annotated_frame"]
                processed_frames += 1
                max_person_count = max(max_person_count, frame_result["stats"].get("person_count", 0))
                max_animal_count = max(max_animal_count, frame_result["stats"].get("animal_count", 0))

                for det in frame_result["detections"]:
                    detection_rows.append(
                        {
                            "frame_idx": frame_idx,
                            "kind": "general",
                            "category": det.get("category", ""),
                            "class_name": det.get("class_name", ""),
                            "score": round(float(det.get("score", 0.0)), 4),
                            "bbox": json.dumps([round(float(v), 2) for v in det.get("bbox", [])], ensure_ascii=False),
                        }
                    )

                for plate in frame_result["plates"]:
                    if plate.get("text"):
                        unique_plates.add(plate["text"])
                    detection_rows.append(
                        {
                            "frame_idx": frame_idx,
                            "kind": "plate",
                            "category": "plate",
                            "class_name": plate.get("text", ""),
                            "score": round(float(plate.get("score", 0.0)), 4),
                            "bbox": json.dumps([round(float(v), 2) for v in plate.get("bbox", [])], ensure_ascii=False),
                            "ocr_confidence": round(float(plate.get("ocr_confidence", 0.0)), 4),
                        }
                    )

                for alert in frame_result["alerts"]:
                    alert_rows.append(
                        {
                            "frame_idx": frame_idx,
                            "type": alert.get("type", ""),
                            "level": alert.get("level", ""),
                            "message": alert.get("message", ""),
                        }
                    )
            else:
                annotated = frame

            writer.write(annotated)
            if progress_callback and total_frames > 0:
                progress_callback(min((frame_idx + 1) / total_frames, 1.0), desc=f"视频处理中：{frame_idx + 1}/{total_frames}")
            frame_idx += 1

        cap.release()
        writer.release()

        pd.DataFrame(detection_rows).to_csv(detection_csv, index=False, encoding="utf-8-sig")
        pd.DataFrame(alert_rows).to_csv(alert_csv, index=False, encoding="utf-8-sig")
        summary = {
            "source_video": str(source.resolve()),
            "output_video": str(video_output.resolve()),
            "total_frames": frame_idx,
            "processed_frames": processed_frames,
            "fps": fps,
            "max_person_count": max_person_count,
            "max_animal_count": max_animal_count,
            "total_alerts": len(alert_rows),
            "unique_plates": sorted(unique_plates),
            "device": str(self.model_manager.device),
            "plate_model_error": self.model_manager.plate_model_error,
            "ocr_error": self.ocr_engine.error_message,
        }
        save_json(summary, summary_json)
        summary_text = self._build_video_summary_text(summary)
        if progress_callback:
            progress_callback(1.0, desc="处理完成")
        return {
            "video_path": str(video_output.resolve()),
            "detection_csv": str(detection_csv.resolve()),
            "alert_csv": str(alert_csv.resolve()),
            "summary_json": str(summary_json.resolve()),
            "summary_text": summary_text,
        }

    def _build_camera_summary_text(self, summary: dict) -> str:
        parts = [
            f"实时检测共处理 {summary.get('total_frames', 0)} 帧",
            f"平均延迟 {summary.get('avg_latency_ms', 0.0):.1f} ms",
            f"累计告警 {summary.get('total_alerts', 0)} 次",
        ]
        if summary.get("unique_plates"):
            parts.append("识别到车牌：" + "、".join(summary["unique_plates"][:8]))
        return "，".join(parts) + "。"

    def process_camera(self, camera_index: int = 0, enable_plate: bool | None = None) -> dict:
        camera_cfg = self.config.get("camera", {})
        use_plate = camera_cfg.get("enable_plate_in_realtime", True) if enable_plate is None else bool(enable_plate)
        window_name = str(camera_cfg.get("window_name", "智巡慧眼实时检测"))
        save_snapshots = bool(camera_cfg.get("save_snapshots", True))
        save_summary = bool(camera_cfg.get("save_summary", True))
        save_video = bool(camera_cfg.get("save_video", False))
        video_codec = str(camera_cfg.get("video_codec", "mp4v"))

        cap = cv2.VideoCapture(int(camera_index))
        if not cap.isOpened():
            raise ValueError(f"无法打开摄像头：{camera_index}")

        outputs_dir = ensure_project_dir(self.config, self.config.get("outputs", {}).get("root_dir", "data/outputs"))
        logs_dir = ensure_project_dir(self.config, self.config.get("outputs", {}).get("logs_dir", "data/logs"))
        stamp = now_str()
        summary_json = logs_dir / f"camera_summary_{stamp}.json"
        video_output = outputs_dir / f"camera_record_{stamp}.mp4"

        snapshot_files: list[str] = []
        unique_plates: set[str] = set()
        latency_values: list[float] = []
        total_alerts = 0
        total_frames = 0
        last_report = ""
        writer = None

        print("[INFO] 本地实时摄像头模式已启动。按 q 或 Esc 退出，按 s 保存当前画面。")

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                if save_video and writer is None:
                    height, width = frame.shape[:2]
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
                    writer = cv2.VideoWriter(str(video_output), cv2.VideoWriter_fourcc(*video_codec), fps, (width, height))

                frame_result = self.infer_frame(frame, enable_plate=use_plate)
                annotated = frame_result["annotated_frame"]
                stats = frame_result["stats"]
                alerts = frame_result["alerts"]
                plates = frame_result["plates"]

                total_frames += 1
                latency_values.append(float(stats.get("latency_ms", 0.0)))
                total_alerts += len(alerts)
                last_report = frame_result["report"]

                for plate in plates:
                    text = plate.get("text", "")
                    if text:
                        unique_plates.add(text)

                if writer is not None:
                    writer.write(annotated)

                cv2.imshow(window_name, annotated)
                key = cv2.waitKey(1) & 0xFF

                if key in (27, ord("q")):
                    break

                if key == ord("s") and save_snapshots:
                    shot_stamp = now_str()
                    image_path = outputs_dir / f"camera_snapshot_{shot_stamp}.jpg"
                    cv2.imwrite(str(image_path), annotated)
                    payload = {key: value for key, value in frame_result.items() if key != "annotated_frame"}
                    save_json(payload, image_path.with_suffix(".json"))
                    snapshot_files.append(str(image_path.resolve()))
                    print(f"[INFO] 已保存截图：{image_path}")
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                cv2.destroyAllWindows()

        avg_latency_ms = sum(latency_values) / len(latency_values) if latency_values else 0.0
        summary = {
            "camera_index": int(camera_index),
            "total_frames": int(total_frames),
            "avg_latency_ms": round(float(avg_latency_ms), 2),
            "total_alerts": int(total_alerts),
            "unique_plates": sorted(unique_plates),
            "saved_snapshots": snapshot_files,
            "saved_video": str(video_output.resolve()) if save_video and writer is not None else "",
            "last_report": last_report,
            "plate_enabled": bool(use_plate),
            "device": str(self.model_manager.device),
            "plate_model_error": self.model_manager.plate_model_error,
            "ocr_error": self.ocr_engine.error_message,
        }
        if save_summary:
            save_json(summary, summary_json)

        return {
            "summary_json": str(summary_json.resolve()) if save_summary else "",
            "summary_text": self._build_camera_summary_text(summary),
            "snapshots": snapshot_files,
            "video_path": summary.get("saved_video", ""),
        }
