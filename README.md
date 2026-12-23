# LiDAR Fusion — iPhone 激光雷达高精度建模

iPhone（LiDAR 机型）经数据线连接电脑，用自带激光雷达扫描建模的一套工具：

- **iOS 采集 App（Swift + ARKit）**：采集 LiDAR 深度/置信度、12MP 高分辨率照片、逐帧相机位姿与内参，保存到 App 的 Documents/Scans/<id>/，可通过数据线（AFC）或“文件”App 导出。
- **Windows 端 USB 工具 `lifusion`**：经数据线发现 iPhone、拉取扫描数据、校验完整性。
- **Windows 端重建管线**：LiDAR 多帧 TSDF 融合 + COLMAP 摄影测量细节 + 标定板尺度约束，输出 OBJ/PLY/STL 与精度报告。

## 为什么这么设计

iPhone 的 LiDAR 只能被 iOS 原生 App 通过 ARKit 读取，电脑端程序无法直接访问。iPhone LiDAR 单独使用精度约 1 cm，想更准需要：激光雷达提供米制尺度与稠密几何 + 高分辨率照片提供细节，两者在电脑端离线融合，并用已知长度的标定板精确标定尺度。

## 目录

```
ios/                     iOS 采集 App（XcodeGen 生成工程，GitHub Actions macOS 构建）
tools/lifusion/          Windows 端 Python 工具（USB 拉取、重建、标定）
.github/workflows/       iOS 构建（产出未签名 IPA）
```

## 数据格式（Scans/<id>/）

- `manifest.json`：设备、时间、帧数、状态等元数据
- `frames.jsonl`：每行一个深度帧记录（`depth/*.f32` Float32 米，`confidence/*.u8`，`intrinsics=[fx,fy,cx,cy]`，`transform` 列主序 4x4 camera-to-world，ARKit/OpenGL 相机系）
- `photos.jsonl`：每行一张 12MP 高清照片记录（`photos/*.jpg`）
- `images/`：与深度帧同帧的普通分辨率 JPEG（用于着色）

## 构建与安装（iOS）

1. 推送/触发 GitHub Actions，下载 `LiDARFusion-unsigned-ipa`。
2. 用 Sideloadly（Windows）使用自己的 Apple ID 签名并安装到 iPhone（免费 Apple ID 有效期 7 天，需在 iPhone 上开启“开发者模式”）；或使用付费开发者证书。

## Windows 端

```powershell
# 将 tools/lifusion 加入 PYTHONPATH 或 pip install -e tools
python -m lifusion devices
python -m lifusion pull
python -m lifusion reconstruct <scan-dir> --out outputs/<name>
```
