import SwiftUI
import Foundation

struct ContentView: View {
    @StateObject private var controller = ScanController()
    @State private var showScans = false
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        ZStack {
            ARPreviewView(session: controller.session)
                .ignoresSafeArea()

            VStack(spacing: 0) {
                topBar
                if let warning = controller.warningText {
                    warningBanner(warning)
                        .padding(.top, 8)
                }
                if controller.isScanning {
                    livePreviewCard
                        .padding(.top, 8)
                }
                Spacer(minLength: 0)
                VStack(spacing: 10) {
                    trackingPill
                    statsBar
                    controlPanel
                }
            }
            .padding(.horizontal, 14)
            .padding(.top, 8)
            .padding(.bottom, 10)
        }
        .preferredColorScheme(.dark)
        .sheet(isPresented: $showScans) {
            ScanListView(controller: controller)
        }
        .fullScreenCover(item: $controller.presentedScan) { scan in
            ScanModelView(scan: scan)
        }
        .alert(
            "提示",
            isPresented: Binding(
                get: { controller.errorMessage != nil },
                set: { if !$0 { controller.errorMessage = nil } }
            )
        ) {
            Button("好", role: .cancel) { controller.errorMessage = nil }
        } message: {
            Text(controller.errorMessage ?? "")
        }
        .onChange(of: scenePhase) { _, newPhase in
            if newPhase == .background { controller.stopScanIfNeeded() }
        }
    }

    // MARK: - Top bar

    private var topBar: some View {
        HStack(alignment: .center) {
            VStack(alignment: .leading, spacing: 2) {
                Text("LiDAR Fusion")
                    .font(.title3.weight(.bold))
                    .foregroundStyle(.white)
                Text(controller.isScanning
                     ? "采集中：LiDAR 深度 + 12MP 照片 + 相机位姿"
                     : "iPhone 激光雷达高精度建模采集器")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.75))
            }
            Spacer()
            Button {
                showScans = true
            } label: {
                Label("记录 \(controller.scans.count)", systemImage: "folder")
                    .font(.subheadline.weight(.medium))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(.ultraThinMaterial, in: Capsule())
            }
            .foregroundStyle(.white)
            .disabled(controller.isScanning)
            .opacity(controller.isScanning ? 0.4 : 1.0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private func warningBanner(_ text: String) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
            Text(text)
                .font(.footnote.weight(.medium))
                .foregroundStyle(.white)
                .multilineTextAlignment(.leading)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(.orange.opacity(0.5), lineWidth: 1)
        )
    }

    // MARK: - Live point cloud preview (during scanning)

    private var livePreviewCard: some View {
        HStack(spacing: 12) {
            PointCloudView(vertices: controller.liveVertices, pointSize: 2.2, interactive: false, autoRotate: true, refit: true)
                .frame(width: 122, height: 122)
                .background(Color.black.opacity(0.35))
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .strokeBorder(.white.opacity(0.15), lineWidth: 1)
                )
            VStack(alignment: .leading, spacing: 4) {
                Text("实时点云预览")
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(.white)
                if let hint = controller.distanceHint {
                    Text(hint)
                        .font(.caption.weight(.bold))
                        .foregroundStyle(controller.isTooClose ? Color.red : Color.orange)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background((controller.isTooClose ? Color.red : Color.orange).opacity(0.2), in: Capsule())
                        .fixedSize(horizontal: false, vertical: true)
                }
                Text(String(format: "%.2f 万点", Double(controller.livePointCount) / 10000.0))
                    .font(.system(.title3, design: .rounded).weight(.bold))
                    .monospacedDigit()
                    .foregroundStyle(.cyan)
                Text(String(format: "已覆盖 ≈ %.2f m²", controller.liveCoveredArea))
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.white.opacity(0.88))
                Text("转动手机从不同角度补全；\n画面中暗的空缺 = 还没扫到的地方。")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.62))
                    .multilineTextAlignment(.leading)
            }
            Spacer(minLength: 0)
        }
        .padding(10)
        .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(.white.opacity(0.12), lineWidth: 1)
        )
    }

    // MARK: - HUD

    private var trackingPill: some View {
        HStack(spacing: 6) {
            Circle()
                .fill(controller.warningText == nil ? Color.green : Color.orange)
                .frame(width: 8, height: 8)
            Text(controller.trackingText)
                .font(.caption.weight(.semibold))
                .foregroundStyle(.white)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(.black.opacity(0.5), in: Capsule())
    }

    private var statsBar: some View {
        HStack(spacing: 0) {
            statCell(value: "\(controller.frameCount)", label: "深度帧")
            divider
            statCell(value: "\(controller.photoCount)", label: "12MP 照片")
            divider
            statCell(value: controller.elapsedText, label: "时长")
        }
        .padding(.vertical, 10)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private var divider: some View {
        Rectangle()
            .fill(.white.opacity(0.15))
            .frame(width: 1, height: 28)
    }

    private func statCell(value: String, label: String) -> some View {
        VStack(spacing: 2) {
            Text(value)
                .font(.system(.headline, design: .rounded).weight(.bold))
                .monospacedDigit()
                .foregroundStyle(.white)
            Text(label)
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.65))
        }
        .frame(maxWidth: .infinity)
    }

    // MARK: - Controls

    private var controlPanel: some View {
        VStack(spacing: 12) {
            if controller.isScanning {
                HStack(spacing: 10) {
                    Button {
                        controller.captureManualPhoto()
                    } label: {
                        Label("补拍高清", systemImage: "camera.aperture")
                            .font(.subheadline.weight(.semibold))
                    }
                    .buttonStyle(.bordered)
                    .tint(.cyan)

                    Button(role: .destructive) {
                        controller.stopScan()
                    } label: {
                        Label("停止并保存", systemImage: "stop.fill")
                            .font(.subheadline.weight(.bold))
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(.red)
                }
                Text("慢速环绕主体一周以上，距离 15–80 cm（可以像微距一样靠近到 15 cm 左右扫细节）；保持画面有纹理、光线充足。扫完点「停止并保存」会自动进入 3D 点云查看；导出到电脑用 lifusion pull。")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.7))
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                TextField("扫描名称（可选）", text: $controller.scanName)
                    .textFieldStyle(.roundedBorder)
                    .textInputAutocapitalization(.never)
                    .disableAutocorrection(true)

                Toggle(isOn: $controller.capturePhotos) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("高清照片融合（精度优先）")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.white)
                        Text("自动拍摄 12MP 照片，用于 LiDAR + 摄影测量融合重建")
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.65))
                            .multilineTextAlignment(.leading)
                    }
                }
                .tint(.cyan)

                Button {
                    controller.startScan()
                } label: {
                    Label("开始扫描", systemImage: "cube.transparent")
                        .font(.headline.weight(.bold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 6)
                }
                .buttonStyle(.borderedProminent)
                .tint(.cyan.opacity(0.85))
                .foregroundStyle(.black)
                .disabled(!controller.isSupported)

                Text("提示：重建在电脑端完成。精确尺寸需要放置一个已知长度的标定物（电脑端提供生成打印的标定板）。")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.65))
                    .multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(14)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .strokeBorder(.white.opacity(0.12), lineWidth: 1)
        )
    }
}

// MARK: - Saved scans list

struct ScanListView: View {
    @ObservedObject var controller: ScanController
    @Environment(\.dismiss) private var dismiss
    @State private var pendingDelete: ScanSummary?
    @State private var selecting = false
    @State private var selectedIDs: Set<String> = []
    @State private var confirmBatchDelete = false

    private var selectedScans: [ScanSummary] {
        controller.scans.filter { selectedIDs.contains($0.id) }
    }

    private var allSelected: Bool {
        !controller.scans.isEmpty && selectedScans.count == controller.scans.count
    }

    var body: some View {
        NavigationStack {
            List {
                if controller.scans.isEmpty {
                    ContentUnavailableView(
                        "还没有扫描记录",
                        systemImage: "cube",
                        description: Text("回到扫描页完成一次扫描后，记录会显示在这里。")
                    )
                } else {
                    ForEach(controller.scans) { scan in
                        if selecting {
                            Button {
                                toggle(scan)
                            } label: {
                                HStack(spacing: 12) {
                                    Image(systemName: selectedIDs.contains(scan.id) ? "checkmark.circle.fill" : "circle")
                                        .font(.title3)
                                        .foregroundStyle(selectedIDs.contains(scan.id) ? Color.accentColor : Color.secondary)
                                    scanRow(scan)
                                    Spacer(minLength: 0)
                                }
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        } else {
                            NavigationLink(value: scan) {
                                scanRow(scan)
                            }
                            .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                                Button(role: .destructive) {
                                    pendingDelete = scan
                                } label: {
                                    Label("删除", systemImage: "trash")
                                }
                            }
                        }
                    }
                }
            }
            .navigationTitle(selecting ? "选择要删除的记录" : "扫描记录")
            .navigationDestination(for: ScanSummary.self) { scan in
                ScanModelView(scan: scan)
            }
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("完成") { dismiss() }
                }
                ToolbarItemGroup(placement: .primaryAction) {
                    if !controller.scans.isEmpty {
                        if selecting {
                            Button(allSelected ? "取消全选" : "全选") {
                                toggleAll()
                            }
                            Button("取消") {
                                withAnimation {
                                    selecting = false
                                    selectedIDs.removeAll()
                                }
                            }
                        } else {
                            Button("选择") {
                                withAnimation {
                                    selecting = true
                                    selectedIDs.removeAll()
                                }
                            }
                        }
                    }
                }
                if selecting {
                    ToolbarItem(placement: .bottomBar) {
                        Button(role: .destructive) {
                            confirmBatchDelete = true
                        } label: {
                            Label(selectedIDs.isEmpty ? "删除已选" : "删除已选（\(selectedIDs.count)）", systemImage: "trash")
                                .font(.headline)
                        }
                        .disabled(selectedIDs.isEmpty)
                    }
                }
            }
            .onAppear { controller.reloadScans() }
            .onChange(of: controller.scans) { _, scans in
                let valid = Set(scans.map { $0.id })
                selectedIDs.formIntersection(valid)
                if scans.isEmpty {
                    selecting = false
                }
            }
            .confirmationDialog(
                "删除这个扫描？",
                isPresented: Binding(
                    get: { pendingDelete != nil },
                    set: { if !$0 { pendingDelete = nil } }
                ),
                titleVisibility: .visible
            ) {
                Button("删除", role: .destructive) {
                    if let s = pendingDelete {
                        controller.deleteScan(s)
                    }
                    pendingDelete = nil
                }
                Button("取消", role: .cancel) { pendingDelete = nil }
            } message: {
                Text("手机里的这份扫描数据会被删除，电脑上已导出的不受影响。")
            }
            .confirmationDialog(
                "删除选中的 \(selectedIDs.count) 条扫描？",
                isPresented: $confirmBatchDelete,
                titleVisibility: .visible
            ) {
                Button("删除 \(selectedIDs.count) 条", role: .destructive) {
                    controller.deleteScans(selectedScans)
                    selectedIDs.removeAll()
                    selecting = false
                }
                Button("取消", role: .cancel) { }
            } message: {
                Text("手机里的这些扫描数据会被删除，电脑上已导出的不受影响。")
            }
        }
    }

    private func scanRow(_ scan: ScanSummary) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(scan.name)
                .font(.headline)
            Text("\(scan.frameCount) 帧深度 · \(scan.photoCount) 张高清 · \(String(format: "%.1f", scan.sizeMB)) MB")
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(scan.createdAt)
                .font(.caption2)
                .foregroundStyle(.tertiary)
        }
        .padding(.vertical, 2)
    }

    private func toggle(_ scan: ScanSummary) {
        if selectedIDs.contains(scan.id) {
            selectedIDs.remove(scan.id)
        } else {
            selectedIDs.insert(scan.id)
        }
    }

    private func toggleAll() {
        if allSelected {
            selectedIDs.removeAll()
        } else {
            selectedIDs = Set(controller.scans.map { $0.id })
        }
    }
}
