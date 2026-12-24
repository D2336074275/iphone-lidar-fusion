import SwiftUI

/// Point cloud built on the phone from the saved depth frames (no photos, no
/// TSDF): a quick, honest preview of what has been captured, not the final model.
struct ScanCloud {
    var vertices: [CloudVertex] = []
    var coveredArea: Double = 0
}

enum ScanCloudLoader {
    static let voxelSize: Float = 0.02
    static let columnSize: Float = 0.02
    static let maxPoints = 160_000
    static let maxRange: Float = 4.0

    /// Reads frames.jsonl + depth/*.f32 (+ confidence/*.u8 when present) and
    /// unprojects the medium/high-confidence pixels into ARKit world space,
    /// de-duplicated on a 2 cm voxel grid.
    static func load(url: URL) -> ScanCloud {
        var cloud = ScanCloud()
        guard let text = try? String(contentsOf: url.appendingPathComponent("frames.jsonl"), encoding: .utf8) else {
            return cloud
        }
        let decoder = JSONDecoder()
        var voxels = [Int64: SIMD3<Float>]()
        var columns = Set<Int64>()
        var full = false
        let voxel = voxelSize
        let column = columnSize

        for line in text.split(whereSeparator: { $0 == "\n" || $0 == "\r" }) {
            if full { break }
            guard let rec = try? decoder.decode(FrameRecord.self, from: Data(line.utf8)) else { continue }
            guard rec.trackingState == "normal" else { continue }
            let w = rec.depthWidth
            let h = rec.depthHeight
            guard w > 0, h > 0, rec.intrinsics.count >= 4, rec.transform.count >= 16 else { continue }
            guard let dData = try? Data(contentsOf: url.appendingPathComponent(rec.depth)),
                  dData.count >= w * h * 4 else { continue }

            var floats = [Float](repeating: 0, count: w * h)
            floats.withUnsafeMutableBytes { dst in
                dData.withUnsafeBytes { src in
                    if let d = dst.baseAddress, let s = src.baseAddress {
                        memcpy(d, s, w * h * 4)
                    }
                }
            }
            var conf: [UInt8]? = nil
            if !rec.confidence.isEmpty,
               let cData = try? Data(contentsOf: url.appendingPathComponent(rec.confidence)),
               cData.count >= w * h {
                conf = [UInt8](cData.prefix(w * h))
            }

            let intr = rec.intrinsics
            let fx = Float(intr[0])
            let fy = Float(intr[1])
            let cx = Float(intr[2])
            let cy = Float(intr[3])
            let tf = rec.transform
            let c0 = SIMD3<Float>(Float(tf[0]), Float(tf[1]), Float(tf[2]))
            let c1 = SIMD3<Float>(Float(tf[4]), Float(tf[5]), Float(tf[6]))
            let c2 = SIMD3<Float>(Float(tf[8]), Float(tf[9]), Float(tf[10]))
            let origin = SIMD3<Float>(Float(tf[12]), Float(tf[13]), Float(tf[14]))

            func project(_ u: Int, _ v: Int, _ depth: Float) {
                let x = (Float(u) + 0.5 - cx) / fx * depth
                let y = (Float(v) + 0.5 - cy) / fy * depth
                let z = -depth
                let p = origin + c0 * x + c1 * y + c2 * z
                if voxels.count < maxPoints {
                    let k = CloudVoxel.key(p.x, p.y, p.z, size: voxel)
                    if voxels[k] == nil { voxels[k] = p }
                } else {
                    full = true
                }
                columns.insert(CloudVoxel.columnKey(p.x, p.z, size: column))
            }

            let step = 2
            var v = 0
            while v < h {
                let rowBase = v * w
                var u = 0
                while u < w {
                    let depth = floats[rowBase + u]
                    if depth >= 0.1 && depth <= maxRange {
                        if let conf {
                            if conf[rowBase + u] >= 1 { project(u, v, depth) }
                        } else {
                            project(u, v, depth)
                        }
                    }
                    u += step
                }
                v += step
            }
        }

        let points = Array(voxels.values)
        guard !points.isEmpty else { return cloud }
        var minY = Float.greatestFiniteMagnitude
        var maxY = -Float.greatestFiniteMagnitude
        for p in points {
            minY = min(minY, p.y)
            maxY = max(maxY, p.y)
        }
        let span = max(0.05, maxY - minY)
        cloud.vertices = points.map { p in
            CloudVertex(position: p, color: CloudColor.gradient((p.y - minY) / span))
        }
        cloud.coveredArea = Double(columns.count) * Double(column) * Double(column)
        return cloud
    }
}

/// Full-screen static viewer for a saved scan's point cloud.
/// Used both as a fullScreenCover (right after stopping a scan) and as a
/// pushed destination from the scan list.
struct ScanModelView: View {
    let scan: ScanSummary
    @Environment(\.dismiss) private var dismiss
    @State private var cloud = ScanCloud()
    @State private var loading = true

    var body: some View {
        ZStack {
            Color(red: 0.04, green: 0.05, blue: 0.09).ignoresSafeArea()
            if loading {
                VStack(spacing: 10) {
                    ProgressView().tint(.cyan)
                    Text("正在根据深度帧生成点云…")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.8))
                }
            } else if cloud.vertices.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 44))
                        .foregroundStyle(.white.opacity(0.7))
                    Text("没有可显示的深度帧")
                        .font(.headline)
                        .foregroundStyle(.white)
                    Text("这次扫描可能没有保存有效的深度数据。")
                        .font(.footnote)
                        .foregroundStyle(.white.opacity(0.65))
                }
            } else {
                PointCloudView(vertices: cloud.vertices, pointSize: 2.2, interactive: true, autoRotate: false, refit: false)
                    .ignoresSafeArea()
            }
            VStack(spacing: 0) {
                header
                Spacer(minLength: 0)
                if !loading && !cloud.vertices.isEmpty { footer }
            }
        }
        .onAppear(perform: loadCloud)
    }

    private var header: some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(scan.name)
                    .font(.headline)
                    .foregroundStyle(.white)
                    .lineLimit(1)
                Text("\(scan.frameCount) 帧深度 · \(scan.photoCount) 张 12MP · \(String(format: "%.1f", scan.sizeMB)) MB")
                    .font(.caption2)
                    .foregroundStyle(.white.opacity(0.65))
            }
            Spacer(minLength: 0)
            Button("完成") { dismiss() }
                .buttonStyle(.borderedProminent)
                .tint(.cyan)
                .foregroundStyle(.black)
        }
        .padding(12)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .padding(.horizontal, 12)
        .padding(.top, 6)
    }

    private var footer: some View {
        VStack(spacing: 4) {
            Text("点云 \(countText(cloud.vertices.count)) 点 · 覆盖范围约 \(String(format: "%.2f", cloud.coveredArea)) m²")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.white)
            Text("单指拖动旋转 · 双指捏合缩放 · 双指拖动平移")
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.65))
            Text("这是手机端的快速点云预览。带纹理的高精度网格由电脑端融合重建生成（lidar_mesh.glb / lidar_mesh.ply）。")
                .font(.caption2)
                .foregroundStyle(.white.opacity(0.5))
                .multilineTextAlignment(.center)
        }
        .padding(10)
        .background(.black.opacity(0.5), in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .padding(.horizontal, 12)
        .padding(.bottom, 10)
    }

    private func countText(_ n: Int) -> String {
        if n >= 10000 { return String(format: "%.1f 万", Double(n) / 10000.0) }
        return "\(n)"
    }

    private func loadCloud() {
        let url = scan.url
        loading = true
        DispatchQueue.global(qos: .userInitiated).async {
            let result = ScanCloudLoader.load(url: url)
            DispatchQueue.main.async {
                cloud = result
                loading = false
            }
        }
    }
}
