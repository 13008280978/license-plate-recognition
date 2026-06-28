from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import pandas as pd

from app.config import load_config
from app.core.pipeline import MultiModalPipeline

CSS = """
#title-block h1 {font-size: 30px; margin-bottom: 6px;}
#title-block p {font-size: 16px; margin-bottom: 0;}
.gradio-container {max-width: 1400px !important;}
"""


@lru_cache(maxsize=4)
def get_pipeline(config_path: str) -> MultiModalPipeline:
    return MultiModalPipeline(config_path)


def _format_plate_df(plates: list[dict]) -> pd.DataFrame:
    rows = []
    for item in plates:
        rows.append(
            {
                "车牌文本": item.get("text", ""),
                "OCR置信度": round(float(item.get("ocr_confidence", 0.0)), 4),
                "检测置信度": round(float(item.get("score", 0.0)), 4),
                "位置": [int(v) for v in item.get("bbox", [])],
            }
        )
    if not rows:
        rows = [{"车牌文本": "", "OCR置信度": 0.0, "检测置信度": 0.0, "位置": []}]
    return pd.DataFrame(rows)


def _format_alert_df(alerts: list[dict]) -> pd.DataFrame:
    rows = []
    for item in alerts:
        rows.append(
            {
                "告警类型": item.get("type", ""),
                "等级": item.get("level", ""),
                "内容": item.get("message", ""),
            }
        )
    if not rows:
        rows = [{"告警类型": "", "等级": "", "内容": "当前无告警"}]
    return pd.DataFrame(rows)


def _normalize_image_array(image):
    if image is None:
        return None
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return image


def _format_live_status(stats: dict) -> str:
    return (
        f"人 {stats.get('person_count', 0)} | 动物 {stats.get('animal_count', 0)} | "
        f"物体 {stats.get('object_count', 0)} | 车牌 {stats.get('plate_count', 0)} | "
        f"延迟 {stats.get('latency_ms', 0.0):.1f} ms"
    )


def _format_live_plate_text(plates: list[dict]) -> str:
    plate_texts = [item.get("text", "") for item in plates if item.get("text")]
    if not plate_texts:
        return "当前未识别到稳定车牌文本"
    return "当前车牌：" + "、".join(plate_texts[:5])


def _format_live_alert_text(alerts: list[dict]) -> str:
    messages = [item.get("message", "") for item in alerts if item.get("message")]
    if not messages:
        return "当前无告警"
    return "当前告警：" + "；".join(messages[:3])


def run_image(image, config_path: str):
    if image is None:
        raise gr.Error("请先上传图片。")
    pipeline = get_pipeline(config_path)
    image = _normalize_image_array(image)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result = pipeline.infer_frame(bgr, ocr_mode="accurate")
    output_rgb = cv2.cvtColor(result["annotated_frame"], cv2.COLOR_BGR2RGB)
    return output_rgb, result["stats"], result["report"], _format_plate_df(result["plates"]), _format_alert_df(result["alerts"])


def run_video(video_value, config_path: str, progress=gr.Progress()):
    if isinstance(video_value, str):
        video_path = video_value
    elif isinstance(video_value, dict):
        video_path = video_value.get("path", "")
    else:
        video_path = ""
    if not video_path:
        raise gr.Error("请先上传视频。")

    pipeline = get_pipeline(config_path)
    result = pipeline.process_video(
        video_path,
        progress_callback=lambda fraction, desc="处理中": progress(fraction, desc=desc),
    )
    return result["video_path"], result["detection_csv"], result["alert_csv"], result["summary_json"], result["summary_text"]


def run_live_frame(image, config_path: str, enable_plate: bool):
    if image is None:
        return None, "等待摄像头画面...", "当前未识别到稳定车牌文本", "当前无告警"
    pipeline = get_pipeline(config_path)
    image = _normalize_image_array(image)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result = pipeline.infer_frame(bgr, enable_plate=enable_plate)
    output_rgb = cv2.cvtColor(result["annotated_frame"], cv2.COLOR_BGR2RGB)
    return (
        output_rgb,
        _format_live_status(result["stats"]),
        _format_live_plate_text(result["plates"]),
        _format_live_alert_text(result["alerts"]),
    )


def build_app(config_path: str):
    resolved_config_path = str(Path(config_path).resolve())
    cfg = load_config(resolved_config_path)
    camera_cfg = cfg.get("camera", {})
    stream_every = float(camera_cfg.get("stream_every", 0.35))
    stream_time_limit = int(camera_cfg.get("stream_time_limit", 120))
    enable_plate_default = bool(camera_cfg.get("enable_plate_in_realtime", True))

    with gr.Blocks(title=cfg.get("project", {}).get("name", "智巡慧眼")) as demo:
        gr.HTML(f"<style>{CSS}</style>")
        gr.Markdown(
            f"""
            <div id='title-block'>
            <h1>{cfg.get('project', {}).get('title', '智巡慧眼多模态识别系统')}</h1>
            <p>基于轻量化 YOLO 与 OCR 的目标检测、车牌识别和规则预警系统。</p>
            </div>
            """
        )
        config_holder = gr.Textbox(value=resolved_config_path, visible=False)

        with gr.Tabs():
            with gr.TabItem("图片检测"):
                with gr.Row():
                    image_input = gr.Image(type="numpy", label="输入图片")
                    image_output = gr.Image(type="numpy", label="识别结果")
                detect_image_btn = gr.Button("开始图片识别", variant="primary")
                stats_json = gr.JSON(label="统计信息")
                scene_report = gr.Textbox(label="场景报告", lines=5)
                with gr.Row():
                    plate_df = gr.Dataframe(label="车牌识别结果", interactive=False)
                    alert_df = gr.Dataframe(label="告警日志", interactive=False)
                detect_image_btn.click(
                    run_image,
                    inputs=[image_input, config_holder],
                    outputs=[image_output, stats_json, scene_report, plate_df, alert_df],
                )

            with gr.TabItem("视频检测"):
                video_input = gr.Video(label="输入视频")
                detect_video_btn = gr.Button("开始视频处理", variant="primary")
                video_output = gr.Video(label="处理后视频")
                with gr.Row():
                    detection_csv = gr.File(label="检测日志 CSV")
                    alert_csv = gr.File(label="告警日志 CSV")
                    summary_json = gr.File(label="摘要 JSON")
                video_summary = gr.Textbox(label="视频摘要", lines=5)
                detect_video_btn.click(
                    run_video,
                    inputs=[video_input, config_holder],
                    outputs=[video_output, detection_csv, alert_csv, summary_json, video_summary],
                )

            with gr.TabItem("实时摄像头"):
                gr.Markdown("点击摄像头组件开始实时检测。若希望更高速度，可取消车牌识别。")
                with gr.Row():
                    live_input = gr.Image(type="numpy", sources="webcam", streaming=True, label="实时摄像头")
                    live_output = gr.Image(type="numpy", label="实时识别结果")
                live_plate_toggle = gr.Checkbox(value=enable_plate_default, label="启用车牌识别")
                live_status = gr.Textbox(label="实时统计", lines=2)
                live_plate_text = gr.Textbox(label="实时车牌", lines=2)
                live_alert_text = gr.Textbox(label="实时告警", lines=3)
                live_input.stream(
                    run_live_frame,
                    inputs=[live_input, config_holder, live_plate_toggle],
                    outputs=[live_output, live_status, live_plate_text, live_alert_text],
                    time_limit=stream_time_limit,
                    stream_every=stream_every,
                    concurrency_limit=1,
                )

            with gr.TabItem("摄像头快照"):
                with gr.Row():
                    webcam_input = gr.Image(type="numpy", sources=["webcam"], label="摄像头拍照")
                    webcam_output = gr.Image(type="numpy", label="识别结果")
                detect_webcam_btn = gr.Button("识别当前快照", variant="primary")
                webcam_stats = gr.JSON(label="统计信息")
                webcam_report = gr.Textbox(label="场景报告", lines=5)
                with gr.Row():
                    webcam_plate_df = gr.Dataframe(label="车牌识别结果", interactive=False)
                    webcam_alert_df = gr.Dataframe(label="告警日志", interactive=False)
                detect_webcam_btn.click(
                    run_image,
                    inputs=[webcam_input, config_holder],
                    outputs=[webcam_output, webcam_stats, webcam_report, webcam_plate_df, webcam_alert_df],
                )

    return demo
