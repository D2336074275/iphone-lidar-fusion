import Foundation

// MARK: - On-disk schema (shared with the PC pipeline in tools/lifusion/dataset.py)

struct ScanManifest: Codable {
    var schemaVersion: Int
    var scanId: String
    var name: String
    var deviceModel: String
    var systemVersion: String
    var appVersion: String
    var createdAt: String
    var endedAt: String?
    var frameCount: Int
    var photoCount: Int
    var depthWidth: Int
    var depthHeight: Int
    var imageWidth: Int
    var imageHeight: Int
    var recordState: String
    var capturePhotos: Bool
    var notes: String
}

struct FrameRecord: Codable {
    var index: Int
    var timestamp: Double
    /// Optional 1920x1440-ish JPEG from the same ARFrame as the depth map (for colouring).
    var image: String?
    /// Raw little-endian Float32 depth in metres, row-major, `depthWidth x depthHeight`.
    var depth: String
    /// Optional raw UInt8 confidence map (0 low, 1 medium, 2 high).
    var confidence: String
    var depthWidth: Int
    var depthHeight: Int
    var imageWidth: Int
    var imageHeight: Int
    /// [fx, fy, cx, cy] in pixels for the saved image (i.e. `imageWidth x imageHeight`).
    var intrinsics: [Double]
    /// Column-major 4x4 camera-to-world matrix, ARKit (OpenGL) camera convention.
    var transform: [Double]
    var exposureDuration: Double
    var iso: Float
    var trackingState: String
    /// ARKit's `camera.imageResolution` before any scaling (diagnostics only).
    var cameraImageWidth: Int
    var cameraImageHeight: Int
}

struct PhotoRecord: Codable {
    var index: Int
    var timestamp: Double
    var image: String
    var imageWidth: Int
    var imageHeight: Int
    /// [fx, fy, cx, cy] in pixels for the saved image (i.e. `imageWidth x imageHeight`).
    var intrinsics: [Double]
    /// Column-major 4x4 camera-to-world matrix, ARKit (OpenGL) camera convention.
    var transform: [Double]
    var exposureDuration: Double
    var iso: Float
    var kind: String
    var trackingState: String
    var cameraImageWidth: Int
    var cameraImageHeight: Int
}

/// One ARKit scene-reconstruction mesh chunk (ARMeshAnchor) snapshot written when a scan stops.
/// `transform` is column-major anchor-local -> ARKit-world; vertices are anchor-local float32 xyz.
struct MeshRecord: Codable {
    var id: String
    var transform: [Double]
    var vertexCount: Int
    var faceCount: Int
    var vertexFile: String
    var indexFile: String
}
