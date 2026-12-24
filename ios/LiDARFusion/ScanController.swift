import Foundation
import ARKit
import SwiftUI
import UIKit
import CoreImage
import Metal
import QuartzCore
import CoreVideo
import CoreMedia
import simd

struct ScanSummary: Identifiable, Hashable {
    let id: String
    let name: String
    let createdAt: String
    let createdDate: Date?
    let frameCount: Int
    let photoCount: Int
    let sizeMB: Double
    let url: URL
}

/// Owns the ARSession and writes the raw capture dataset into the app's Documents/Scans/<id>/ folder.
final class ScanController: NSObject, ObservableObject, ARSessionDelegate {

    let session = ARSession()

    @Published var isScanning = false
    @Published var trackingText = "准备就绪"
    @Published var warningText: String? = nil
    @Published var errorMessage: String? = nil
    @Published var frameCount = 0
    @Published var photoCount = 0
    @Published var elapsedText = "00:00"
    @Published var capturePhotos = true
    @Published var scanName = ""
    @Published var scans: [ScanSummary] = []
    @Published var isSupported = true
    /// Live (real-time) voxel cloud accumulated while scanning; shown in the mini preview.
    @Published private(set) var liveVertices: [CloudVertex] = []
    @Published private(set) var livePointCount = 0
    @Published private(set) var liveCoveredArea = 0.0
    /// Real-time distance guidance: non-nil when the phone is too close / too far for reliable LiDAR.
    @Published private(set) var distanceHint: String? = nil
    @Published private(set) var isTooClose = false
    /// Set when a scan finishes (or a row is tapped) to present the static 3D viewer.
    @Published var presentedScan: ScanSummary? = nil

    private let writeQueue = DispatchQueue(label: "com.dafeiyu.lidarfusion.write", qos: .userInitiated)
    private let liveQueue = DispatchQueue(label: "com.dafeiyu.lidarfusion.live", qos: .utility)
    private var liveVoxels: [Int64: CloudVertex] = [:]
    private var liveColumns: Set<Int64> = []
    private var lastLivePublish: TimeInterval = 0
    private let liveVoxelSize: Float = 0.02
    private let liveColumnSize: Float = 0.02
    private let liveMaxPoints = 140_000
    private let ciContext: CIContext = {
        if let device = MTLCreateSystemDefaultDevice() {
            return CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
        }
        return CIContext()
    }()

    private var currentDir: URL?
    private var manifest: ScanManifest?
    private var frameIndex = 0
    private var photoIndex = 0
    private var frameImageIndex = 0
    private var scanStart: Date?
    private var timer: Timer?
    private var lastDepthTimestamp: TimeInterval = 0
    private var lastFrameImageTimestamp: TimeInterval = 0
    private var lastHighResTimestamp: TimeInterval = 0
    private var isCapturingHighRes = false
    private var generation = 0
    private var latestMeshAnchors: [ARMeshAnchor] = []

    private let isoFormatter: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f
    }()
    private static let idFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss-SSS"
        return f
    }()
    private static let displayFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "zh_CN")
        f.dateFormat = "MM-dd HH:mm"
        return f
    }()

    override init() {
        super.init()
        session.delegate = self
        isSupported = ARWorldTrackingConfiguration.isSupported
            && ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
        if !isSupported {
            errorMessage = "此设备不支持 ARKit 场景深度。需要带激光雷达的 iPhone Pro 或 iPad Pro（iOS 17+）。"
        } else {
            session.run(makeConfiguration(), options: [.resetTracking, .removeExistingAnchors])
        }
        reloadScans()
    }

    // MARK: - Configuration

    private func makeConfiguration() -> ARWorldTrackingConfiguration {
        let config = ARWorldTrackingConfiguration()
        config.frameSemantics = [.sceneDepth]
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            config.sceneReconstruction = .mesh
        }
        // Without a format that supports high-resolution frame capturing, captureHighResolutionFrame
        // may silently return a low-resolution still instead of the full 12MP photo.
        if let highResFormat = ARWorldTrackingConfiguration.recommendedVideoFormatForHighResolutionFrameCapturing {
            config.videoFormat = highResFormat
        }
        config.isAutoFocusEnabled = true
        config.environmentTexturing = .none
        config.planeDetection = []
        config.videoHDRAllowed = false
        return config
    }

    // MARK: - Public controls

    func startScan() {
        guard isSupported, !isScanning else { return }
        let fm = FileManager.default
        let root = scansRoot()
        let now = Date()
        let id = Self.idFormatter.string(from: now)
        let dir = root.appendingPathComponent(id, isDirectory: true)
        do {
            for sub in ["depth", "confidence", "images", "photos", "mesh"] {
                try fm.createDirectory(
                    at: dir.appendingPathComponent(sub, isDirectory: true),
                    withIntermediateDirectories: true
                )
            }
            try Data().write(to: dir.appendingPathComponent("frames.jsonl"))
            try Data().write(to: dir.appendingPathComponent("photos.jsonl"))
        } catch {
            errorMessage = "创建扫描目录失败：\(error.localizedDescription)"
            return
        }

        let trimmed = scanName.trimmingCharacters(in: .whitespacesAndNewlines)
        let displayName = trimmed.isEmpty ? "扫描 \(Self.displayFormatter.string(from: now))" : trimmed
        var m = ScanManifest(
            schemaVersion: 1,
            scanId: id,
            name: displayName,
            deviceModel: deviceIdentifier(),
            systemVersion: UIDevice.current.systemVersion,
            appVersion: appVersionString(),
            createdAt: isoFormatter.string(from: now),
            endedAt: nil,
            frameCount: 0,
            photoCount: 0,
            depthWidth: 0,
            depthHeight: 0,
            imageWidth: 0,
            imageHeight: 0,
            recordState: "recording",
            capturePhotos: capturePhotos,
            notes: "ARKit sceneDepth Float32 metres; transform column-major camera-to-world (ARKit/OpenGL camera: +X right, +Y up, looks down -Z); intrinsics fx,fy,cx,cy for the saved image pixels."
        )
        manifest = m
        currentDir = dir
        frameIndex = 0
        photoIndex = 0
        frameImageIndex = 0
        scanStart = now
        lastDepthTimestamp = 0
        lastFrameImageTimestamp = 0
        lastHighResTimestamp = 0
        isCapturingHighRes = false
        latestMeshAnchors = []
        generation += 1
        frameCount = 0
        photoCount = 0
        elapsedText = "00:00"
        liveVertices = []
        livePointCount = 0
        liveCoveredArea = 0
        distanceHint = nil
        isTooClose = false
        liveQueue.async { [weak self] in
            guard let self else { return }
            self.liveVoxels.removeAll()
            self.liveColumns.removeAll()
            self.lastLivePublish = 0
        }
        writeManifest(m, to: dir)

        isScanning = true
        UIApplication.shared.isIdleTimerDisabled = true
        warningText = nil
        trackingText = "正在初始化…"
        session.run(makeConfiguration(), options: [.resetTracking, .removeExistingAnchors])

        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
            self?.tick()
        }
    }

    func stopScan() {
        guard isScanning else { return }
        isScanning = false
        generation += 1
        timer?.invalidate()
        timer = nil
        UIApplication.shared.isIdleTimerDisabled = false
        isCapturingHighRes = false

        // Snapshot ARKit's own fused scene-reconstruction mesh (if any) before the session moves on.
        let (meshRecords, meshBlobs) = snapshotMeshAnchors()

        guard var m = manifest, let dir = currentDir else { return }
        m.endedAt = isoFormatter.string(from: Date())
        m.frameCount = frameIndex
        m.photoCount = photoIndex
        m.recordState = "complete"
        manifest = m
        writeManifest(m, to: dir)

        let finalFrameCount = frameIndex
        let finalPhotoCount = photoIndex
        let savedId = m.scanId
        writeQueue.async { [weak self] in
            DispatchQueue.main.async {
                guard let self else { return }
                self.trackingText = "扫描已保存：\(finalFrameCount) 帧深度 / \(finalPhotoCount) 张高清照片"
                self.elapsedText = "已保存"
                self.reloadScans()
                if let saved = self.scans.first(where: { $0.id == savedId }) {
                    self.presentedScan = saved
                }
            }
        }
        if !meshRecords.isEmpty {
            writeQueue.async {
                let fm = FileManager.default
                let meshDir = dir.appendingPathComponent("mesh", isDirectory: true)
                try? fm.createDirectory(at: meshDir, withIntermediateDirectories: true)
                for (rel, blob) in meshBlobs {
                    try? blob.write(to: dir.appendingPathComponent(rel))
                }
                let meshURL = dir.appendingPathComponent("mesh.jsonl")
                try? Data().write(to: meshURL)
                for rec in meshRecords {
                    Self.appendJSONLine(rec, to: meshURL)
                }
            }
        }
    }

    func stopScanIfNeeded() {
        if isScanning { stopScan() }
    }

    func captureManualPhoto() {
        guard isScanning, !isCapturingHighRes else { return }
        captureHighResPhoto()
    }

    // MARK: - ARSessionDelegate

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let tracking = frame.camera.trackingState
        updateTracking(tracking)
        latestMeshAnchors = frame.anchors.compactMap { $0 as? ARMeshAnchor }
        guard isScanning else { return }
        if case .normal = tracking {} else { return }

        let now = frame.timestamp
        if lastDepthTimestamp == 0 || now - lastDepthTimestamp >= 0.099 {
            lastDepthTimestamp = now
            let takeImage = lastFrameImageTimestamp == 0 || now - lastFrameImageTimestamp >= 0.49
            if takeImage { lastFrameImageTimestamp = now }
            if let sceneDepth = frame.sceneDepth {
                recordDepth(frame: frame, sceneDepth: sceneDepth, takeImage: takeImage)
            }
        }
        if capturePhotos, !isCapturingHighRes,
           lastHighResTimestamp == 0 || now - lastHighResTimestamp >= 1.25 {
            captureHighResPhoto()
        }
    }

    func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        updateTracking(camera.trackingState)
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        if isScanning { stopScan() }
        errorMessage = "AR 会话出错：\(error.localizedDescription)"
    }

    func sessionWasInterrupted(_ session: ARSession) {
        if isScanning {
            stopScan()
            warningText = "扫描被系统中断，已自动保存。"
        }
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        warningText = nil
    }

    // MARK: - Tracking state

    private func updateTracking(_ state: ARCamera.TrackingState) {
        var text: String
        var warning: String? = nil
        switch state {
        case .normal:
            text = isScanning ? "跟踪正常" : "就绪 · 点击开始扫描"
        case .notAvailable:
            text = "定位不可用"
            warning = "ARKit 定位不可用，请保持手机稳定并重新开始扫描"
        case .limited(let reason):
            text = "跟踪受限"
            switch reason {
            case .initializing:
                warning = "正在初始化，请缓慢移动手机"
            case .excessiveMotion:
                warning = "移动太快，请放慢速度"
            case .insufficientFeatures:
                warning = "表面纹理不足，请对准细节更丰富的表面"
            case .relocalizing:
                warning = "正在重新定位，请回到刚才的位置"
            @unknown default:
                warning = "AR 跟踪受限"
            }
        }
        if trackingText != text { trackingText = text }
        if warningText != warning { warningText = warning }
    }

    private func tick() {
        guard isScanning, let start = scanStart else { return }
        let seconds = Int(Date().timeIntervalSince(start))
        let text = String(format: "%02d:%02d", seconds / 60, seconds % 60)
        if elapsedText != text { elapsedText = text }
    }

    // MARK: - Depth frame recording

    private func recordDepth(frame: ARFrame, sceneDepth: ARDepthData, takeImage: Bool) {
        guard let dir = currentDir else { return }
        guard let depth = copyFloatBuffer(sceneDepth.depthMap) else { return }
        let conf: (data: Data, w: Int, h: Int)? = sceneDepth.confidenceMap.flatMap { copyByteBuffer($0) }

        let cam = frame.camera
        let buffer = frame.capturedImage
        let bufW = CVPixelBufferGetWidth(buffer)
        let bufH = CVPixelBufferGetHeight(buffer)
        let idx = frameIndex
        let arRes = cam.imageResolution

        var imagePath: String? = nil
        var ciImage: CIImage? = nil
        if takeImage {
            let imgIdx = frameImageIndex
            frameImageIndex += 1
            imagePath = String(format: "images/%06d.jpg", imgIdx)
            ciImage = CIImage(cvPixelBuffer: buffer)
        }

        let rec = FrameRecord(
            index: idx,
            timestamp: frame.timestamp,
            image: imagePath,
            depth: String(format: "depth/%06d.f32", idx),
            confidence: conf != nil ? String(format: "confidence/%06d.u8", idx) : "",
            depthWidth: depth.w,
            depthHeight: depth.h,
            imageWidth: bufW,
            imageHeight: bufH,
            intrinsics: scaledIntrinsics(cam, targetW: bufW, targetH: bufH),
            transform: transformArray(cam.transform),
            exposureDuration: Double(cam.exposureDuration),
            iso: 0,
            trackingState: trackingString(cam.trackingState),
            cameraImageWidth: Int(arRes.width),
            cameraImageHeight: Int(arRes.height)
        )

        frameIndex += 1
        if frameCount != frameIndex { frameCount = frameIndex }
        manifest?.depthWidth = depth.w
        manifest?.depthHeight = depth.h
        manifest?.imageWidth = bufW
        manifest?.imageHeight = bufH
        if frameIndex % 30 == 0, let m = manifest {
            writeManifest(m, to: dir)
        }

        let depthData = depth.data
        let confData = conf?.data
        if isScanning {
            liveQueue.async { [weak self] in
                self?.accumulateLive(
                    depthData: depthData, confData: confData,
                    w: depth.w, h: depth.h,
                    intrinsics: rec.intrinsics, transform: rec.transform, timestamp: rec.timestamp
                )
            }
        }
        let ctx = ciContext
        let quality = 0.92
        writeQueue.async {
            let fm = FileManager.default
            try? depthData.write(to: dir.appendingPathComponent(rec.depth))
            if let confData, !rec.confidence.isEmpty {
                try? confData.write(to: dir.appendingPathComponent(rec.confidence))
            }
            if let imgPath = rec.image, let ci = ciImage,
               let jpg = Self.encodeJPEG(ci, context: ctx, quality: quality) {
                try? jpg.write(to: dir.appendingPathComponent(imgPath))
            }
            Self.appendJSONLine(rec, to: dir.appendingPathComponent("frames.jsonl"))
            _ = fm
        }
    }

    // MARK: - High resolution photo capture

    // MARK: - Live point cloud preview (throttled real-time accumulation)

    private func accumulateLive(
        depthData: Data, confData: Data?, w: Int, h: Int,
        intrinsics: [Double], transform: [Double], timestamp: TimeInterval
    ) {
        guard w > 0, h > 0, intrinsics.count >= 4, transform.count >= 16 else { return }
        var floats = [Float](repeating: 0, count: w * h)
        let bytes = w * h * 4
        floats.withUnsafeMutableBytes { dst in
            depthData.withUnsafeBytes { src in
                if let d = dst.baseAddress, let s = src.baseAddress {
                    memcpy(d, s, min(bytes, src.count))
                }
            }
        }
        var conf: [UInt8]? = nil
        if let confData, confData.count >= w * h {
            conf = [UInt8](confData.prefix(w * h))
        }
        let fx = Float(intrinsics[0])
        let fy = Float(intrinsics[1])
        let cx = Float(intrinsics[2])
        let cy = Float(intrinsics[3])
        let c0 = SIMD3<Float>(Float(transform[0]), Float(transform[1]), Float(transform[2]))
        let c1 = SIMD3<Float>(Float(transform[4]), Float(transform[5]), Float(transform[6]))
        let c2 = SIMD3<Float>(Float(transform[8]), Float(transform[9]), Float(transform[10]))
        let origin = SIMD3<Float>(Float(transform[12]), Float(transform[13]), Float(transform[14]))
        let step = 4
        var v = 0
        var depthSamples: [Float] = []
        depthSamples.reserveCapacity(4096)
        while v < h {
            let rowBase = v * w
            var u = 0
            while u < w {
                let i = rowBase + u
                let depth = floats[i]
                if depth >= 0.15 && depth <= 3.0 {
                    var ok = true
                    if let conf { ok = conf[i] >= 1 }
                    if ok && depthSamples.count < 4000 { depthSamples.append(depth) }
                    if ok && liveVoxels.count < liveMaxPoints {
                        let x = (Float(u) + 0.5 - cx) / fx * depth
                        let y = (Float(v) + 0.5 - cy) / fy * depth
                        let p = origin + c0 * x + c1 * y + c2 * (-depth)
                        let key = CloudVoxel.key(p.x, p.y, p.z, size: liveVoxelSize)
                        if liveVoxels[key] == nil {
                            liveVoxels[key] = CloudVertex(position: p, color: CloudColor.liveHeight(p.y))
                        }
                        liveColumns.insert(CloudVoxel.columnKey(p.x, p.z, size: liveColumnSize))
                    }
                }
                u += step
            }
            v += step
        }
        // Distance guidance: close-up (macro-like) scanning is allowed down to ~15 cm;
        // below that the LiDAR depth returns become too unreliable.
        var hint: String? = nil
        var tooClose = false
        if depthSamples.count >= 20 {
            depthSamples.sort()
            let median = depthSamples[depthSamples.count / 2]
            if median < 0.15 {
                hint = "太近了（<15 cm）：退一点再扫，激光雷达 15 cm 起才比较可靠"
                tooClose = true
            } else if median > 1.2 {
                hint = "有点远：靠近到 15–80 cm 细节更清楚"
            }
        } else {
            hint = "没测到有效深度：对准物体，保持 15–80 cm（越近细节越多）"
        }
        if lastLivePublish != 0 && timestamp - lastLivePublish < 0.4 { return }
        lastLivePublish = timestamp
        let snapshot = Array(liveVoxels.values)
        let area = Double(liveColumns.count) * Double(liveColumnSize) * Double(liveColumnSize)
        DispatchQueue.main.async { [weak self] in
            guard let self, self.isScanning else { return }
            self.liveVertices = snapshot
            self.livePointCount = snapshot.count
            self.liveCoveredArea = area
            self.distanceHint = hint
            self.isTooClose = tooClose
        }
    }

    // MARK: - High resolution photo capture

    private func captureHighResPhoto() {
        guard isScanning, !isCapturingHighRes else { return }
        isCapturingHighRes = true
        lastHighResTimestamp = CACurrentMediaTime()
        let gen = generation
        session.captureHighResolutionFrame { [weak self] frame, error in
            DispatchQueue.main.async {
                guard let self else { return }
                self.isCapturingHighRes = false
                guard gen == self.generation, self.isScanning else { return }
                if let error {
                    self.errorMessage = "高清拍照失败：\(error.localizedDescription)"
                    return
                }
                guard let frame else { return }
                self.recordHighRes(frame: frame)
            }
        }
    }

    private func recordHighRes(frame: ARFrame) {
        guard let dir = currentDir else { return }
        let cam = frame.camera
        if case .normal = cam.trackingState {} else { return }
        let buffer = frame.capturedImage
        let w = CVPixelBufferGetWidth(buffer)
        let h = CVPixelBufferGetHeight(buffer)
        let idx = photoIndex
        let arRes = cam.imageResolution
        let rec = PhotoRecord(
            index: idx,
            timestamp: frame.timestamp,
            image: String(format: "photos/%06d.jpg", idx),
            imageWidth: w,
            imageHeight: h,
            intrinsics: scaledIntrinsics(cam, targetW: w, targetH: h),
            transform: transformArray(cam.transform),
            exposureDuration: Double(cam.exposureDuration),
            iso: 0,
            kind: "highres",
            trackingState: trackingString(cam.trackingState),
            cameraImageWidth: Int(arRes.width),
            cameraImageHeight: Int(arRes.height)
        )
        photoIndex += 1
        if photoCount != photoIndex { photoCount = photoIndex }

        let ci = CIImage(cvPixelBuffer: buffer)
        let ctx = ciContext
        let quality = 0.97
        writeQueue.async {
            if let jpg = Self.encodeJPEG(ci, context: ctx, quality: quality) {
                try? jpg.write(to: dir.appendingPathComponent(rec.image))
            }
            Self.appendJSONLine(rec, to: dir.appendingPathComponent("photos.jsonl"))
        }
        UIImpactFeedbackGenerator(style: .light).impactOccurred()
    }

    // MARK: - Pixel buffer helpers

    private func copyFloatBuffer(_ pb: CVPixelBuffer) -> (data: Data, w: Int, h: Int)? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb), w > 0, h > 0 else { return nil }
        var out = [Float](repeating: 0, count: w * h)
        out.withUnsafeMutableBytes { dst in
            guard let d = dst.baseAddress else { return }
            for y in 0..<h {
                memcpy(d.advanced(by: y * w * 4), base.advanced(by: y * rowBytes), w * 4)
            }
        }
        let data = out.withUnsafeBufferPointer { Data(buffer: $0) }
        return (data, w, h)
    }

    private func copyByteBuffer(_ pb: CVPixelBuffer) -> (data: Data, w: Int, h: Int)? {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let rowBytes = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb), w > 0, h > 0 else { return nil }
        var out = [UInt8](repeating: 0, count: w * h)
        out.withUnsafeMutableBytes { dst in
            guard let d = dst.baseAddress else { return }
            for y in 0..<h {
                memcpy(d.advanced(by: y * w), base.advanced(by: y * rowBytes), w)
            }
        }
        return (Data(out), w, h)
    }

    private static func encodeJPEG(_ ci: CIImage, context: CIContext, quality: Double) -> Data? {
        let extent = ci.extent.integral
        guard !extent.isInfinite, extent.width > 0, extent.height > 0 else { return nil }
        guard let cg = context.createCGImage(ci, from: extent) else { return nil }
        return UIImage(cgImage: cg).jpegData(compressionQuality: quality)
    }

    // MARK: - Intrinsics / transform conversion

    private func scaledIntrinsics(_ cam: ARCamera, targetW: Int, targetH: Int) -> [Double] {
        let m = cam.intrinsics
        let fx = Double(m.columns.0.x)
        let fy = Double(m.columns.1.y)
        let cx = Double(m.columns.2.x)
        let cy = Double(m.columns.2.y)
        let rw = Double(cam.imageResolution.width)
        let rh = Double(cam.imageResolution.height)
        let sx = rw > 0 ? Double(targetW) / rw : 1.0
        let sy = rh > 0 ? Double(targetH) / rh : 1.0
        return [fx * sx, fy * sy, cx * sx, cy * sy]
    }

    private func transformArray(_ t: simd_float4x4) -> [Double] {
        var a: [Double] = []
        a.reserveCapacity(16)
        for c in 0..<4 {
            for r in 0..<4 {
                a.append(Double(t[c][r]))
            }
        }
        return a
    }

    // MARK: - ARKit scene-reconstruction mesh export

    /// Copies the current ARMeshAnchor geometry into plain binary blobs:
    ///   mesh/<uuid>.v.f32  little-endian Float32 xyz (anchor-local)
    ///   mesh/<uuid>.i.u32  little-endian UInt32 triangle indices
    private func snapshotMeshAnchors() -> ([MeshRecord], [String: Data]) {
        var records: [MeshRecord] = []
        var blobs: [String: Data] = [:]
        for anchor in latestMeshAnchors {
            let geom = anchor.geometry
            let vcount = geom.vertices.count
            let faces = geom.faces
            let fcount = faces.count
            let per = faces.indexCountPerPrimitive
            let idxCount = fcount * per
            guard vcount > 0, fcount > 0, idxCount > 0, faces.bytesPerIndex == 4, per == 3 else { continue }

            let vbuf = geom.vertices.buffer.contents()
            let voff = geom.vertices.offset
            let vstride = geom.vertices.stride
            var vdata = Data(count: vcount * 12)
            vdata.withUnsafeMutableBytes { dst in
                guard let d = dst.baseAddress else { return }
                for i in 0..<vcount {
                    memcpy(d.advanced(by: i * 12), vbuf.advanced(by: voff + i * vstride), 12)
                }
            }
            let ibuf = faces.buffer.contents()
            var idata = Data(count: idxCount * 4)
            idata.withUnsafeMutableBytes { dst in
                guard let d = dst.baseAddress else { return }
                memcpy(d, ibuf, idxCount * 4)
            }
            let id = anchor.identifier.uuidString
            let vfile = "mesh/\(id).v.f32"
            let ifile = "mesh/\(id).i.u32"
            blobs[vfile] = vdata
            blobs[ifile] = idata
            records.append(MeshRecord(
                id: id,
                transform: transformArray(anchor.transform),
                vertexCount: vcount,
                faceCount: fcount,
                vertexFile: vfile,
                indexFile: ifile
            ))
        }
        return (records, blobs)
    }

    private func trackingString(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal:
            return "normal"
        case .notAvailable:
            return "notAvailable"
        case .limited(let reason):
            switch reason {
            case .initializing: return "limited.initializing"
            case .excessiveMotion: return "limited.excessiveMotion"
            case .insufficientFeatures: return "limited.insufficientFeatures"
            case .relocalizing: return "limited.relocalizing"
            @unknown default: return "limited.unknown"
            }
        }
    }

    // MARK: - Persistence helpers

    private func scansRoot() -> URL {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let root = docs.appendingPathComponent("Scans", isDirectory: true)
        if !fm.fileExists(atPath: root.path) {
            try? fm.createDirectory(at: root, withIntermediateDirectories: true)
        }
        return root
    }

    private func writeManifest(_ m: ScanManifest, to dir: URL) {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        guard let data = try? enc.encode(m) else { return }
        let url = dir.appendingPathComponent("manifest.json")
        writeQueue.async {
            try? data.write(to: url, options: .atomic)
        }
    }

    private static func appendJSONLine<T: Encodable>(_ record: T, to url: URL) {
        let enc = JSONEncoder()
        enc.outputFormatting = [.withoutEscapingSlashes]
        guard var data = try? enc.encode(record) else { return }
        data.append(0x0A)
        let fm = FileManager.default
        if fm.fileExists(atPath: url.path) {
            if let fh = try? FileHandle(forWritingTo: url) {
                defer { try? fh.close() }
                _ = try? fh.seekToEnd()
                try? fh.write(contentsOf: data)
            }
        } else {
            try? data.write(to: url)
        }
    }

    func reloadScans() {
        let fm = FileManager.default
        let root = scansRoot()
        guard let dirs = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else {
            scans = []
            return
        }
        let decoder = JSONDecoder()
        let parser = ISO8601DateFormatter()
        parser.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        var list: [ScanSummary] = []
        for d in dirs {
            let mURL = d.appendingPathComponent("manifest.json")
            guard let data = try? Data(contentsOf: mURL),
                  let m = try? decoder.decode(ScanManifest.self, from: data) else { continue }
            var size: Int64 = 0
            if let en = fm.enumerator(at: d, includingPropertiesForKeys: [.fileSizeKey]) {
                for case let u as URL in en {
                    let v = try? u.resourceValues(forKeys: [.fileSizeKey])
                    size += Int64(v?.fileSize ?? 0)
                }
            }
            list.append(ScanSummary(
                id: m.scanId,
                name: m.name,
                createdAt: m.createdAt,
                createdDate: parser.date(from: m.createdAt),
                frameCount: m.frameCount,
                photoCount: m.photoCount,
                sizeMB: Double(size) / 1024.0 / 1024.0,
                url: d
            ))
        }
        scans = list.sorted { ($0.createdDate ?? .distantPast) > ($1.createdDate ?? .distantPast) }
    }

    func deleteScan(_ scan: ScanSummary) {
        deleteScans([scan])
    }

    /// Deletes several saved scans (used by the list's multi-select mode).
    func deleteScans(_ items: [ScanSummary]) {
        guard !isScanning else { return }
        let fm = FileManager.default
        var failures: [String] = []
        for s in items {
            do {
                try fm.removeItem(at: s.url)
            } catch {
                failures.append("\(s.name)：\(error.localizedDescription)")
            }
        }
        reloadScans()
        if !failures.isEmpty {
            errorMessage = "部分删除失败：\n" + failures.joined(separator: "\n")
        }
    }

    private func deviceIdentifier() -> String {
        var info = utsname()
        uname(&info)
        let id = withUnsafeBytes(of: &info.machine) { raw -> String in
            let bytes = raw.prefix { $0 != 0 }
            return String(decoding: bytes, as: UTF8.self)
        }
        return id.isEmpty ? UIDevice.current.model : id
    }

    private func appVersionString() -> String {
        let info = Bundle.main.infoDictionary
        let short = info?["CFBundleShortVersionString"] as? String ?? "1.0"
        let build = info?["CFBundleVersion"] as? String ?? "1"
        return "\(short) (\(build))"
    }
}
