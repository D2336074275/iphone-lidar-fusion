# LiDAR Fusion — iPhone 激光雷达高精度建模

把 iPhone（LiDAR 机型）用**数据线连到 Windows 电脑**，用自研 iOS App 采集激光雷达深度、12MP 照片和相机位姿，再在电脑上融合成高精度三维模型的整套工具。

- **iOS 采集 App**（Swift + ARKit，iOS 17+）：LiDAR 深度 + 置信度 + 逐帧相机内参/位姿 + 约每 1.25 秒一张 12MP 高清照片；**扫描时实时显示已扫位置的点云预览和覆盖面积，扫完自动弹出可旋转/缩放的 3D 点云查看器**；记录列表支持**多选删除 / 全选删除**；数据存在 App 的 `Documents/Scans/<id>/`，可从“记录”列表、文件App 或数据线导出。
- **电脑端 `lifusion`**（Windows / Python）：USB 拉取扫描 → 完整性校验 → ArUco 标定板求尺度修正 → Open3D TSDF 多帧融合 → **真彩色投影（全分辨率 1920×1440 帧按最近可见视角给每个顶点上色）** → pycolmap 高清照片摄影测量并与 ARKit 对齐 → 导出带顶点色的 OBJ / PLY / GLB / STL + 精度报告。
- 精度优先的设计：LiDAR 提供稠密几何与米制框架，高清照片做 SfM 精化/细节，打印标定板消除 ARKit 的尺度漂移。

> **当前状态（2026-12-24）**
> - 电脑端管线、单元测试、合成端到端自测：**已通过**（数据见下）。
> - iOS 源码已完成；**未签名 IPA 已构建并校验通过**：`dist/LiDARFusion-unsigned.ipa`（v2，794,038 字节，sha256 `c117a100…`，arm64，最低 iOS 17.0，bundle `com.dafeiyu.lidarfusion` 1.0.0，未签名）。实际构建走 **CircleCI** 免费 macOS 额度（`m4pro.medium` + Xcode 27.1.0，job 3 `BUILD SUCCEEDED`）；GitHub Actions 托管 macOS runner 当时容量紧张（排队 15 分钟后被取消，已实测，配置保留）。从 CircleCI 下载 artifact 要带 `Circle-Token` 请求头，不带会返回 404。
> - **已用 Sideloadly + 用户自己的免费 Apple ID 签名安装到 iPhone 13 Pro Max**（2026-12-24 17:55 首次安装，18:13 覆盖升级到 v2；手机显示名 `LiDAR Fusion`，设备上的 bundle id 为 `com.dafeiyu.lidarfusion.4LJK5438DP`，Team ID `4LJK5438DP`，免费签名 7 天有效）。
> - **v1.3 更新（2026-12-24 晚）**：① App 记录列表新增多选删除：右上角「选择」→ 单选/「全选」→ 底部「删除已选（N）」→ 确认；手机里的旧 3 条记录已按用户要求删除（App 显示「记录 0」）。② 电脑端改用 1920×1440 全分辨率帧给网格顶点投影上色（`tsdf.colorize_mesh_from_frames`），替换 Open3D 低分辨率且偏暗的色层：重跑第 ① 段扫描 `real_out\scan1_color\` → 1,724,918/1,824,340 顶点着色、GLB 带顶点色（平均 RGB 91,74,59）、彩色预览 `colorpreview_a/b/c.png`。
> - **v1.4 已安装（2026-12-24 18:30）**：CircleCI pipeline #4 / job 4 构建成功（IPA 816,983 字节，sha256 见 `dist/`，Sideloadly 显示 hash `f4075b8d50a30afd4c4fd49116133845`），覆盖安装后启动显示「记录 0」。记录列表在多选模式下：右上角「选择」→ 勾选或「全选」→ 底部「删除已选（N）」→ 确认。
> - **v1.5（距离引导 + 抗噪融合）**：扫描时实时给出距离提示——有效深度中位数 **< 30 cm → 红色「太近了！把手机退到 30–80 cm 再扫」**；> 1.2 m → 橙色提示靠近；没有有效深度 → 提示对准物体。电脑端 `reconstruct` 新增 `--smooth N`（Taubin 平滑）与 `--min-cluster-tris N`（按连通分量丢弃小碎片），配合 `--min-conf 2` 只用高置信深度做抗噪重建。
> - **v1.6（改走 ARKit 原生融合网格，已安装 18:59）**：App 在停止扫描时把 `sceneReconstruction` 的 `ARMeshAnchor` 快照导出到 `mesh.jsonl` + `mesh/<uuid>.v.f32 / .i.u32`；电脑端 `reconstruct` 默认 `--source auto`：扫描里有网格快照就用 ARKit 自己融合好的世界坐标网格，只用帧位姿/12MP 图做全分辨率顶点上色，不再用逐帧深度自己积分；没有快照的旧扫描自动回退 TSDF（`--source tsdf` / `--source mesh` 可强制）。原因：真机对照发现 ARKit 每帧 `sceneDepth` 与 `ARCamera` 位姿不自洽（第 0 帧位姿跳 2–3 m、去掉第 0 帧后 6 秒连续帧仍碎、桌面平面每帧漂移数毫米到厘米），逐帧 TSDF 因此重影碎片化；ARKit 内部网格是在同一 SLAM 会话里连续融合的结果，是成熟 App 同款路线。CircleCI pipeline #7 / job 7 构建成功，IPA 830,630 字节（sha256 `0946e388…`），Sideloadly 覆盖安装到 18:59（免费签名 7 天）。
> - **v1.7（微距提示放宽到 15 cm，已安装 19:10）**：用户要求“距离近就像微距相机一样”。`ScanController.swift` 的“太近”阈值从 0.30 m 降到 **0.15 m**（15 cm 以内才红字提示），>1.2 m 提示靠近，无有效深度提示 15–80 cm；`ContentView.swift` 底部提示改为「可像微距一样靠近到 ~15 cm 扫细节」。物理限制：LiDAR 约 10–15 cm 起才比较可靠，越近噪声越大；表面纹理细节仍靠 12MP 照片。CircleCI pipeline #8 / job 8 构建成功，IPA 830,699 字节，Sideloadly hash `97506737…`。
> - **v1.7 真机验证**（`pulled\20261224-191612-901`，171 帧 / 13 张照片，约 19 秒原地转扫书桌）：`reconstruct --source auto` → `lidar.source=arkit_mesh`，5 个 anchor、3454 顶点 / 5090 三角 / 1.63 m²（`real_out\scan7\`，预览 `preview_c.png`），但 mesh 为 82 个连通碎片，只覆盖桌面局部；照片摄影测量 **13/13 张全部注册**、6461 个 3D 点、重投影 1.20 px、与 ARKit 对齐 RMS 2.8 mm（本机 pycolmap 无 CUDA，无法跑稠密立体匹配）。另试 `real_out\scan7_poisson\`（全局深度点云 + Poisson 平滑，172k 顶点）仍被位姿漂移/边缘噪声拉花，不成形。结论：v1.6 导出与 `--source mesh` 路径真机跑通，但 19 秒原地快扫的 ARKit 网格粒度不足，需要更慢、更长（60 秒以上）的扫描才有机会成形。
> - **深度边缘滤波 + CAD 对齐工具（2026-12-24 19:45）**：`reconstruct` 新增 `--edge-filter-mm N`（丢弃 3×3 邻域深度差 ≥ N mm 的边缘/飞点像素）。对 scan7 用 `--source tsdf --voxel-size 0.01 --min-conf 1 --max-depth 1.5 --edge-filter-mm 25 --no-photogrammetry` → `real_out\scan7_ef25`（32,060 顶点 / 53,372 三角 / 1.88 m²）：丝状鬼影基本消失，木桌面、纸巾盒、彩色物体三块较连续、**顶点色**正确（输出为逐顶点颜色网格，无照片贴图）。新增 `cadfit` 子命令（`tools/lifusion/cadfit.py`）：扫描网格 + CAD STL/OBJ/PLY → FPFH+RANSAC 粗配准 → 多阶段 ICP（可估统一缩放）→ `cadfit.json`（4×4 变换、scale、CAD→扫描 / 扫描→CAD 偏差百分位、内点 RMS）+ `cad_to_scan_frame.ply` + `scan_deviation.ply` + 预览 PNG。合成测试 `tests/test_cadfit.py` 通过（真实缩放 1.03 → 估计 1.035，内点 RMS 0.65 mm）。
> - **真机扫描已跑通**（2026-12-24，共 3 段）：
>   - ①「测试」125 帧 / 9 张 12MP / 14 秒 → 5 mm 体素、`--min-conf 1` 的 TSDF 融合：**125/125 帧，1,824,340 顶点 / 3,255,498 三角 / 26.01 m²，16.3 秒**（`real_out\scan_test\`，预览 `preview_a.png`）。
>   - ② 111 帧 / 8 张 / 12 秒（`pulled\Scans\20261224-180322-590`，未重建）。
>   - ③ 324 帧 / 24 张 12MP / 40 秒 → **233,160 顶点 / 410,498 三角 / 3.40 m² / 8.8 秒**（`real_out\scan3\`，预览 `preview_a.png`）。这段是对着桌上彩色方块随手扫的，只重建出零散表面，不够成形。
>   - ④ 18:34 玩具「扫描 12-24 18:34」510 帧 / 57 张 12MP / 52 秒（`pulled\20261224-183422-335`）→ 5 mm 只出 35,956 顶点 / 0.58 m² 的碎片。统计 30 帧发现**有效深度中位距离只有 18.5 cm（17.5–20 cm）**，有效像素里只有约一半是高置信度：手机离玩具太近，低于激光雷达可靠下限（约 30 cm），不是算法问题。**iPhone LiDAR 测距请保持 30–80 cm**；扫小物体时把它放在桌面上、连同周围一块区域一起扫。
>   - v2 界面真机验证：扫描中显示「实时点云预览」小窗、点数和「已覆盖 ≈ x.xx m²」；停止后自动进入全屏 3D 查看器；「记录」列表可进入静态查看器（「测试」显示 8.4 万点、覆盖约 7.96 m²，截图 `.tools/iphone_viewer_v2.png`）。
>   - ⑤ v1.4 扫描 18:34（510 帧 / 57 张 / 52 秒，`pulled\20261224-183422-335`，近拍桌上陀螺玩具）：中位深度 18.5 cm，5 mm TSDF 仅 35,956 顶点 / 0.58 m² 的碎片。
>   - ⑥ v1.5 扫描 18:40（537 帧 / 40 张，`pulled\20261224-184049-524`）与 18:47（452 帧 / 34 张，`pulled\20261224-184701-331`，中位距离 39 cm）：排除首帧位姿异常后 TSDF 仍碎片化（`real_out\scan5*`、`real_out\scan6`），证明逐帧深度+位姿的 TSDF 路线本身不成立 → 改走 v1.6。同期的对照组：用户用 3D Scanner App™（Laan Labs，付费墙 HK$38/周、HK$588/年、7 天试用）在手机上随手扫出 108k 顶点的完整网格——印证 ARKit 原生网格路线才是可行方向。
>   - **摄影测量真机实测**：对第 ③ 段 24 张 12MP 照片跑 COLMAP（默认 SIFT 阈值），只注册 2/24 张（146 对匹配，每张仅 785–7744 个特征）→ 不足 3 张、无法与 ARKit 对齐，自动降级为纯 LiDAR 并给出警告。随后把 SIFT 的 `peak_threshold` 从 0.0067 降到 0.002、`max_num_features` 提到 16384 再试（输出 `real_out\scan3_photo2\`）：注册 3/24 张、126 个 3D 点、重投影误差 1.05 px、与 ARKit 对齐 RMS 12.8 mm —— 刚好达到对齐门槛（3 张）并通过，但点云很稀疏、参考价值有限。原因：被扫物是光滑纯色方块、纹理弱，且拍摄时走动快；换有纹理、重叠多的场景效果会好得多。
>   - **尚未做尺度标定**：没放打印的标定板，ARKit 尺度未校正；合成数据的 1.2 mm 不代表真机精度，精确误差要等带标定板的正式扫描。

## 合成自测结果（可复现）

`python tools/lifusion_cli.py -v demo --out demo_out --photogrammetry`（18 帧 256×192 深度、1.5 mm 噪声、模拟 ARKit 尺度漂移 0.965、6 张标定板照片 + 12 张纹理场景照片）：

| 项目 | 结果 |
|---|---|
| 尺度标定（ArUco 三角化，6 张照片） | 估计 **0.964960**（真值 0.965），重投影 RMS 0.342 px |
| LiDAR TSDF（5 mm 体素） | 95312 顶点 / 187479 三角面 / 1.5136 m² |
| 网格顶点误差（对真值物体表面） | **mean 1.23 mm，RMS 1.47 mm，P95 2.49 mm** |
| 摄影测量（pycolmap CPU） | **12/12** 张注册，6352 个 3D 点，平均重投影 0.618 px |
| COLMAP → ARKit 对齐 | 12 对全部内点，RMS **0.81 mm** |

**这是合成数据的管线自测**，模拟不了真实 ARKit 的位姿漂移、运动模糊和反光材质；它的意义是证明文件格式、相机约定、标定、融合、SfM 全链路正确。

## 原理

1. **采集**：ARKit `sceneDepth`（Float32，米）256×192 深度 + `confidenceMap`，每帧保存 4×4 camera-to-world 位姿（列主序，ARKit/OpenGL 相机系：+X 右、+Y 上、朝 −Z）和对应图像内参 `[fx, fy, cx, cy]`；同时抓 `captureHighResolutionFrame` 的 12MP JPEG（≥1.25 秒一张，含当帧位姿和内参）。
2. **尺度标定**：iPhone LiDAR/ARKit 的绝对尺度会漂（典型 1–3%）。打印 A4 标定板（两个 ArUco 码，默认码边 45 mm、中心距 144 mm），扫描时放物体旁，从不同角度拍到完整两个码；电脑端检测角点 → 多视图三角化 → 比较 ARKit 单位下的中心距与真实毫米数 → `真实米 = 系数 × ARKit 单位`。可传打印后实测值 `--board-center-mm` / `--board-marker-mm`。
3. **几何重建**：首选 **ARKit 原生网格**——`sceneReconstruction = .mesh` 产出的 `ARMeshAnchor` 快照（`mesh.jsonl` + 二进制顶点/索引）拼成一个网格，去重/去退化后做全分辨率帧上色与尺度缩放；没有网格快照时回退 **LiDAR TSDF 融合**（Open3D `ScalableTSDFVolume`，默认 5 mm 体素、20 mm 截断）。两条路都输出 PLY/OBJ/GLB/STL。
4. **摄影测量**：从高清照片中挑与 12MP 对齐的视图，pycolmap 做 SIFT 特征 → 匹配 → 增量 SfM（CPU）；用 Umeyama 把 COLMAP 坐标系对齐到 ARKit 世界系。输出对齐后的稀疏点云 `photo_sparse.ply` 和各照片位姿 `photogrammetry.json`。
   - 目前**主模型仍是 LiDAR TSDF 网格**；摄影测量分支输出的是对齐后的稀疏点云/位姿，尚未做稠密 MVS 或照片纹理贴图。

## iOS 构建与安装

**方式 A：已产出未签名 IPA → Windows 上用 Sideloadly 自签安装（推荐，无需 Mac）**

1. 未签名包已经构建好：`dist/LiDARFusion-unsigned.ipa`（`.circleci/config.yml` 在 `m4pro.medium` + Xcode 27.1.0 上做无签名 Release 构建并打包；产物同时保存为 CircleCI 任务的 Artifacts）。需要重新构建时：用 GitHub 登录 <https://app.circleci.com/login> 并启用本仓库（Projects → Set up a project → 选 `iphone-lidar-fusion` → Use existing `.circleci/config.yml` → Set Up Project），然后推送或在 CircleCI 点 Re-run；也可调 `POST https://circleci.com/api/v2/project/gh/D2336074275/iphone-lidar-fusion/pipeline`（需个人 API 令牌）。
2. 在电脑上校验包：

   ```powershell
   python tools/lifusion_cli.py verify-ipa dist/LiDARFusion-unsigned.ipa
   ```

   会检查是否真的是 arm64 可执行文件、bundle id 是否 `com.dafeiyu.lidarfusion`、最低 iOS 版本以及是否未签名。当前包校验结果为 OK。
3. Windows 上运行 [Sideloadly](https://sideloadly.io/)（本机绿色版在 `D:\Sideloadly\sideloadly.exe`）；iPhone 用数据线连电脑、解锁并点「信任此电脑」。
4. iPhone 打开 **设置 → 隐私与安全性 → 开发者模式**（iOS 16+，需重启确认）。
5. Sideloadly 拖入 IPA，填自己的 Apple ID（免费账号即可），开始安装。
6. 首次运行若提示「不受信任的开发者」，在 iPhone **设置 → 通用 → VPN 与设备管理** 里信任自己的 Apple ID 描述文件。
7. 免费 Apple ID 签名 **7 天过期**，过期后重签即可（重签覆盖 App，但 App 内 Documents 的扫描数据保留；保险起见先导出）。

**方式 B：自己用 Mac/Xcode 构建**：`cd ios && xcodegen generate`，用 Xcode 打开 `LiDARFusion.xcodeproj`，在 Signing 里选自己的 Team，连真机运行（免费账号同样 7 天）。

- 要求：iOS 17+，带 LiDAR 的机型（iPhone 12 Pro 及之后的 Pro/Pro Max，或相应 iPad Pro）；你的 iPhone 13 Pro Max（iOS 18.5）符合。
- Bundle ID：源码/未签名包里是 `com.dafeiyu.lidarfusion`；用免费 Apple ID 经 Sideloadly 签名后，设备上的实际 id 会带上 Team ID，例如本机实测为 `com.dafeiyu.lidarfusion.4LJK5438DP`。用 `pull` 时加上 `--bundle-id com.dafeiyu.lidarfusion.4LJK5438DP`（Team ID 变了就用 `devices` 或 `apps list` 查实际 id）。
- 已开启 `UIFileSharingEnabled`：也可以直接在 iPhone「文件」App → 我的 iPhone → LiDAR Fusion 里看到 `Scans/` 并隔空投送/拷贝。

## 使用流程

**① 打印标定板**

`sample_board/calibration_board_A4.pdf` 已生成（A4、300 dpi）。打印时务必选「**实际大小 / 100%**」，不要选「适应页面」。打印后用尺子量两码中心距与码边长；不是标称值就以实测为准。需要重新生成：`python tools/lifusion_cli.py board --out calibration_board_A4`。

**② iPhone 扫描（实时看到扫了哪里）**

1. 把物体和标定板放在同一平面/区域，光线均匀、画面有纹理（纯白/纯黑/镜面/透明物体效果差，可垫有纹理的桌布）。
2. 打开 App → 开始扫描：围绕主体 **慢速** 环绕一圈以上，距离 30–80 cm，保持主体和标定板一直在画面里；每 1.25 秒自动拍一张 12MP 照片（也可手动拍）。至少从 3 个不同角度（侧/俯/仰）把整张标定板拍清楚（两个码都要完整入画）。
   - 扫描期间顶部会出现**「实时点云预览」**小窗：已扫到的表面按高度上色（蓝=低、绿=中、黄/红=高），自动缓慢旋转；旁边实时显示**点数**和**已覆盖面积 ≈ x.xx m²**。模型转不到、暗着/有缺口的方向就是还没扫到的地方，转过去多补几秒即可。
   - 点「停止并保存」后自动弹出**静态 3D 查看器**：单指拖动旋转、双指捏合缩放、双指拖动平移，底部显示点数与覆盖面积。
3. 之后随时点右上角「记录 N」→ 点任意一条扫描，也可以再次进入这个 3D 查看器；左滑仍可删除。

**查看模型（手机 / 电脑）**

- **手机上**：如上一节，实时预览在扫描中显示；静态查看器在扫描结束后自动打开，也可从「记录」列表进入。手机端显示的是 LiDAR 深度点云（2 cm 体素降采样、最多约 16 万点，按高度上色），用于确认覆盖范围和大致形状；**带纹理的高精度网格由电脑端生成**。
- **电脑上（最方便）**：重建完成后直接运行（目录里会自动找 `lidar_mesh.ply`；也可传给 `.ply/.obj/.stl` 文件）：

  ```powershell
  python tools/lifusion_cli.py view real_out\scan_test
  ```

  会弹出 Open3D 交互窗口，鼠标拖动旋转、滚轮缩放。也可用 Blender / MeshLab / CloudCompare 打开 `real_out\scan_test\lidar_mesh.glb`（或 `.obj` / `.ply`）。`preview_a.png` 这类预览图是给没装 3D 软件时快速看的。

**③ 数据线导出（Windows）**

```powershell
pip install -e ".[usb]"           # 安装 USB 依赖 pymobiledevice3（只需一次）
python tools/lifusion_cli.py devices
python tools/lifusion_cli.py pull --dest pulled --bundle-id com.dafeiyu.lidarfusion.4LJK5438DP
# 全部扫描落在 pulled\Scans\<scanId>\，命令会打印每个扫描的路径并自动校验
```

拉取期间解锁手机；若未检测到设备，检查数据线、点「信任此电脑」、确认已装 Apple Mobile Device Service（iTunes / Apple Devices 附带）。

**④ 重建**

```powershell
python tools/lifusion_cli.py -v reconstruct pulled\Scans\<scanId> --out outputs\<name> `
  --calibrate --board-center-mm 144 --board-marker-mm 45
```

- 默认做 pycolmap 摄影测量（CPU，几分钟到十几分钟，视照片数量）；只要 LiDAR 网格加 `--no-photogrammetry`。
- `--voxel-size 0.003` 可更细（5 mm → 3 mm，内存/时间显著增加）；`--min-conf 1` 只融合中/高置信度，`--min-conf 2` 只用高置信度（抗噪最稳）。
- 抗噪档示例：`--min-conf 2 --smooth 10 --min-cluster-tris 200`（只融合高置信深度 → 丢弃三角面数 < 200 的孤立碎片 → Taubin 平滑 10 次）。对旧「测试」扫描该组合把 17,478 个碎块收敛成 381 个连通面（1,127,669 顶点 / 15.55 m²）；对 18:34 的过近扫描数据则无法挽回（见上文原因）。
- 近距/手扫推荐档：`--source tsdf --voxel-size 0.01 --min-conf 1 --max-depth 1.5 --edge-filter-mm 25 --no-photogrammetry`（边缘滤波去飞点；scan7 实测最干净）。
- 标定板实测值不是 144/45 mm 就改成实测数字；确定 ARKit 尺度没问题时可用 `--scale-override 1.0`，否则不要用。
- 输出目录：`lidar_fused.ply`（点云）、`lidar_mesh.ply / .obj / .glb / .stl`、`photo_sparse.ply`（对齐后的照片稀疏点云）、`photogrammetry.json`、`report.json`（标定系数、耗时、计数、警告）。
- 直接打开查看：Windows「3D 查看器」/ Blender / MeshLab / CloudCompare 可打开 GLB/OBJ/PLY/STL。

**⑤ 与 CAD 模型做尺寸校准（Inventor → STL）**

```powershell
python tools/lifusion_cli.py cadfit --scan real_out\scan_ef25\lidar_mesh.ply --cad part.stl --out cadfit_out
```

- `--cad` 支持 STL / OBJ / PLY（Inventor：文件 → 导出 → CAD 格式 → STL；单位不限，工具会求「扫描单位 / 1 CAD 单位」的尺度系数）。
- `--scale-mode uniform`（默认）在 ICP 里估一个统一缩放；`rigid` 不估缩放、只用包围盒对角线比例。
- 报告 `metrics.cad_to_scan` 衡量 CAD 表面对扫描的贴合度（中位数 / P90 / P95、≤ `--inlier-mm` 的内点比例与 RMS）；`metrics.scan_to_cad` 是扫描表面到 CAD 的距离（衡量扫得全不全、哪里缺）。
- 输出：`cadfit.json`（含 4×4 变换矩阵）、`cad_in_scan_frame.ply`（对齐后的 CAD）、`scan_deviation.ply`（按到 CAD 的距离上色的扫描）、`cadfit_overlay.png`（蓝=扫描、橙=CAD）、`cadfit_deviation.png`（偏差热图）。
- 说明：扫描来自 ARKit，单位≈米；若 CAD 按毫米导出，尺度的理想值是 0.001，`scale` 相对理想值的偏离即扫描相对 CAD 的尺寸误差（前提：两者形状一致）。`--edge-filter-mm` 等参数不参与 cadfit，先重建好扫描网格再对齐。

**快速量外形尺寸（不需要 CAD 对齐，适合方盒子类设备对照官方规格）**

```powershell
python tools/lifusion_cli.py measure --scan real_out\scan_me\lidar_mesh.ply --expect 99,99,98.3
```

- 计算扫描网格凸包的最小体积外接盒三边（默认按扫描单位=米换成毫米），与 `--expect`（毫米，逗号分隔）逐边比较偏差和比例。`--crop minx,miny,minz,maxx,maxy,maxz` 可裁掉背景，`--unit-mm` 可改单位换算（CAD 直接量时用 1）。
- 例：对 `ME_mini\envelope\ME_mini_envelope_99x99x98.3.stl --unit-mm 1` 输出 99.00×99.00×98.30 mm。局限：孤立飞点或缺失面会让包络偏大/偏小，先用预览确认扫描干净。

## Windows 端安装

- Python 3.10–3.12（已在 3.12.9 上验证）。本机当前已装好依赖，可直接用 `D:\Python312\python.exe`。
- 依赖：`pip install -e .`（numpy、pillow、opencv-python、**open3d==0.19.0**、pycolmap）；USB 额外 `pip install -e ".[usb]"`。国内可用 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
- **Open3D 必须 0.19.0**：0.20.0 的 `ScalableTSDFVolume` 会把已是米的 float 深度再除 1000 导致空网格（[isl-org/Open3D#7592](https://github.com/isl-org/Open3D/issues/7592)）。`pyproject.toml` 已锁版本。
- pycolmap 用 CPU，不需要单独装 COLMAP 或 CUDA。
- 测试：`python -m unittest discover -s tests -v`（7 个测试，约 1.2 秒）；`python tools/lifusion_cli.py demo --out demo_out --photogrammetry`（约 60 秒）。

## 目录

```
ios/                       iOS 采集 App（XcodeGen project.yml + Swift 源码）
tools/lifusion/            Windows 端 Python 包
  usb.py                   USB 设备发现 / App 检查 / AFC 拉取
  scan.py                  扫描数据加载、校验、位姿/投影工具
  calibration.py           ArUco 标定板生成、检测、三角化、尺度估计
  tsdf.py                  Open3D TSDF 融合与网格导出
  photogrammetry.py        pycolmap SIFT/匹配/增量映射 + 对齐
  reconstruct.py           完整重建管线与 report.json
  demo.py                  合成场景生成、标定板/纹理照片渲染、精度评估
  cli.py                   命令行入口
tools/lifusion_cli.py      脚本入口（无需安装即可运行）
tests/                     unittest（几何、标定、合成端到端）
sample_board/              可直接打印的 A4 标定板 PDF/PNG
.github/workflows/ios.yml  GitHub Actions macOS 构建（保留；runner 有容量时也会产出同名 IPA）
.circleci/config.yml       CircleCI macOS 构建（实际产出未签名 IPA 的通道）
dist/                      已构建的未签名 IPA 与构建日志（本地产物，不入库）
```

## 数据格式（Scans/<id>/）

- `manifest.json`：设备、系统、时间、帧数/照片数、深度与图像尺寸、`recordState` 等。
- `frames.jsonl`：每行一个深度帧：`depth`（`depth/*.f32`，Float32 米，小端，行主序）、`confidence`（`confidence/*.u8`，0/1/2）、`image`（`images/*.jpg`，与深度对齐的 RGB 图像）、`depthWidth/Height`、`imageWidth/Height`、`intrinsics=[fx,fy,cx,cy]`（对应保存的图像像素）、`transform`（列主序 camera-to-world，ARKit/OpenGL 相机系）、`trackingState`、时间戳。
- `photos.jsonl`：每行一张 12MP 照片：`image`（`photos/*.jpg`）、`intrinsics`、`transform`（同 ARKit 相机系）、`imageWidth/Height`、`kind`、`trackingState`。
- `sensors.json`（如存在）：相机内参等附加信息。

## 已知限制与下一步

- **真机采集/融合已跑通，但还没做精度评估**：缺带标定板的正式扫描；首轮重点看标定系数是否稳定（重复扫描一致性）、TSDF 网格噪声/完整度、照片 SfM 注册率、真实物体尺寸误差。
- 实拍照片若主体是纯色/光滑表面（如彩色橡皮方块），SIFT 特征太少，COLMAP 会注册失败；请在有纹理、多角度重叠的场景使用摄影测量（或用打印的标定板/贴纸制造纹理）。
- ARKit 位姿漂移与深度噪声是精度上限；慢速环绕、每区域多角度覆盖、避免运动模糊能明显改善。
- **别靠太近**：iPhone LiDAR 约 0.3–5 m 可靠，实测 17–20 cm 时深度置信度掉到约一半，重建结果必然是碎片；App 的实时距离提示会在中位距离 < 30 cm 时变红警告。
- 反光、透明、纯黑、无纹理表面 LiDAR 深度不可靠，需辅助纹理或喷涂显像剂。
- 照片摄影测量目前只输出稀疏点云+位姿，未做稠密化/纹理映射；后续可加 MVS 稠密、网格贴图、照片点云与 TSDF 网格的 ICP 精配准。
- 免费 Apple ID 签名 7 天过期是 Apple 限制；长期用请用付费开发者账号（1 年）或每 7 天重签。
