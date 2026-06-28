# 智巡慧眼多模态识别系统

## 1. 项目简介

本项目基于 Python 实现多模态视觉识别，支持以下功能：

- 人、动物、物体三类目标检测
- 使用不同颜色框进行区分，并在框边显示中文标签
- 车牌检测与 OCR 识别，在框旁显示识别到的车牌号
- 图片检测、视频检测、实时摄像头检测、摄像头快照检测
- 规则预警：动物入侵、人员聚集、限制区域闯入、车牌黑白名单
- 导出检测结果图、视频、CSV 日志和 JSON 摘要

项目主入口为 `run.py`，同时提供 `run`、`run.sh`、`run.bat` 作为一键启动脚本。

## 2. 运行环境

建议环境：

- Python 3.10 及以上
- Windows 10/11、Ubuntu 20.04+、macOS 12+
- 有摄像头时可使用实时检测功能
- 首次运行建议联网，用于自动安装依赖和下载模型权重

## 3. 安装依赖

### 自动安装

直接运行：

```bash
python run.py
```

程序会自动检查缺失依赖，必要时执行：

```bash
python -m pip install -r requirements.txt
```

### 手动安装

```bash
python -m pip install -r requirements.txt
```

## 4. 启动方式

### 4.1 Web 界面

```bash
python run.py
```

启动后默认打开浏览器，可使用以下页面：

- 图片检测
- 视频检测
- 实时摄像头
- 摄像头快照

### 4.2 命令行处理图片或视频

```bash
python run.py --mode cli --source data/samples/test_image.jpg
python run.py --mode cli --source data/samples/test_video.mp4
```

可选输出路径：

```bash
python run.py --mode cli --source data/samples/test_video.mp4 --output data/outputs/result.mp4
```

### 4.3 本地实时摄像头窗口

```bash
python run.py --mode camera
```

可指定摄像头编号：

```bash
python run.py --mode camera --camera-index 0
```

本地摄像头模式按键说明：

- `q` 或 `Esc`：退出实时检测
- `s`：保存当前画面和对应 JSON 结果

若希望实时模式下关闭车牌识别以提升速度，可使用：

```bash
python run.py --mode camera --disable-plate
```

## 5. 目录结构

```text
zhixunhuiyan/
├─ run.py
├─ run
├─ run.sh
├─ run.bat
├─ requirements.txt
├─ README.md
├─ app/
│  ├─ main.py
│  ├─ config.py
│  ├─ constants.py
│  ├─ core/
│  │  ├─ model_manager.py
│  │  ├─ ocr_engine.py
│  │  ├─ pipeline.py
│  │  ├─ rule_engine.py
│  │  └─ visualizer.py
│  ├─ ui/
│  │  └─ gradio_app.py
│  └─ utils/
│     ├─ download_utils.py
│     ├─ geometry.py
│     ├─ io_utils.py
│     └─ text_utils.py
├─ configs/
│  ├─ app_config.yaml
│  ├─ plate_blacklist_example.txt
│  ├─ plate_whitelist_example.txt
│  └─ roi_example.json
├─ data/
│  ├─ logs/
│  ├─ outputs/
│  ├─ samples/
│  └─ weights/
└─ scripts/
   ├─ benchmark.py
   └─ train_yolo.py
```

## 6. 配置说明

主配置文件：

```text
configs/app_config.yaml
```

常用配置项：

- `general_model.weights`：通用检测模型权重，例如 `yolo11n.pt`
- `general_model.conf`：通用检测阈值
- `plate_model.enabled`：是否启用车牌检测
- `ocr.min_confidence`：OCR 最小置信度
- `rules.crowding.person_threshold`：人员聚集阈值
- `rules.restricted_zone.enabled`：是否启用限制区域
- `camera.enable_plate_in_realtime`：实时模式是否默认启用车牌识别
- `camera.stream_every`：Web 实时摄像头采样间隔

## 7. 输出结果

程序运行后会在以下目录生成结果：

- `data/outputs/`：标注后的图片、视频、摄像头截图
- `data/logs/`：检测日志 CSV、告警日志 CSV、摘要 JSON

## 8. 说明

1. 第一次运行如果本地没有模型权重，会自动下载通用检测模型、车牌检测模型和 OCR 所需模型。
2. 若本机没有可用中文字体，画面中的中文显示可能退化为系统默认字体，但结构化结果不受影响。
3. 本地实时摄像头窗口模式依赖桌面环境；服务器无图形界面时建议使用 Web 实时摄像头功能。
