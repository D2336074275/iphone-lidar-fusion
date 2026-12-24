import SwiftUI
import MetalKit
import UIKit
import QuartzCore
import simd

/// One point in the cloud. 16-byte alignment for both fields -> stride 32 bytes,
/// matching the Metal struct `PCVertex { float3 position; float3 color; }`.
struct CloudVertex {
    var position: SIMD3<Float>
    var color: SIMD3<Float>
}

enum CloudColor {
    private static let stops: [(Float, SIMD3<Float>)] = [
        (0.00, SIMD3<Float>(0.10, 0.25, 0.95)),
        (0.25, SIMD3<Float>(0.00, 0.80, 0.95)),
        (0.50, SIMD3<Float>(0.15, 0.95, 0.45)),
        (0.75, SIMD3<Float>(1.00, 0.85, 0.15)),
        (1.00, SIMD3<Float>(1.00, 0.25, 0.15)),
    ]

    /// Blue -> cyan -> green -> yellow -> red gradient for t in 0...1.
    static func gradient(_ t: Float) -> SIMD3<Float> {
        let x = max(0, min(1, t))
        for i in 0..<(stops.count - 1) {
            let (t0, c0) = stops[i]
            let (t1, c1) = stops[i + 1]
            if x >= t0 && x <= t1 {
                let f = (x - t0) / max(1e-5, t1 - t0)
                return simd_mix(c0, c1, SIMD3<Float>(repeating: f))
            }
        }
        return stops[stops.count - 1].1
    }

    /// Height colour for the live preview. ARKit world Y is roughly metres above the
    /// start position, so floor (about -1.3 m) maps to blue and eye level to red.
    static func liveHeight(_ y: Float) -> SIMD3<Float> {
        gradient((y + 1.3) / 2.3)
    }
}

enum CloudVoxel {
    /// 21 bits per axis (voxel indices up to +/- 1,048,575).
    @inline(__always)
    static func key(_ x: Float, _ y: Float, _ z: Float, size: Float) -> Int64 {
        let gx = Int64(Int((x / size).rounded(.down)) & 0x1F_FFFF)
        let gy = Int64(Int((y / size).rounded(.down)) & 0x1F_FFFF)
        let gz = Int64(Int((z / size).rounded(.down)) & 0x1F_FFFF)
        return (gx << 42) | (gy << 21) | gz
    }

    /// 32 bits per axis, for the top-down coverage grid (X/Z).
    @inline(__always)
    static func columnKey(_ x: Float, _ z: Float, size: Float) -> Int64 {
        let gx = Int64(Int((x / size).rounded(.down)) & 0xFFFF_FFFF)
        let gz = Int64(Int((z / size).rounded(.down)) & 0xFFFF_FFFF)
        return (gx << 32) | gz
    }
}

struct PCUniforms {
    var viewProj: simd_float4x4
    var params: SIMD4<Float>
}

private let pcShaderSource = """
#include <metal_stdlib>
using namespace metal;

struct PCVertex { float3 position; float3 color; };
struct PCUniforms { float4x4 viewProj; float4 params; };
struct PCOut { float4 position [[position]]; float3 color; float size [[point_size]]; };

vertex PCOut pc_vertex(const device PCVertex *verts [[buffer(0)]],
                       constant PCUniforms &u [[buffer(1)]],
                       uint vid [[vertex_id]]) {
    PCOut o;
    o.position = u.viewProj * float4(verts[vid].position, 1.0);
    o.color = verts[vid].color;
    o.size = max(1.0, u.params.x);
    return o;
}

fragment float4 pc_fragment(PCOut in [[stage_in]]) {
    return float4(in.color, 1.0);
}
"""

/// Orbit-camera point-cloud renderer shared by the live mini preview and the
/// full-screen saved-scan viewer. Draws point primitives into a transparent
/// MTKView (so the live preview can sit over the camera feed).
final class PointCloudRenderer: NSObject, MTKViewDelegate {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private var pipeline: MTLRenderPipelineState?
    private var depthState: MTLDepthStencilState?
    private var vertexBuffer: MTLBuffer?
    private var vertexCount = 0

    private var yaw: Float = 0.8
    private var pitch: Float = 0.45
    private var distance: Float = 2.0
    private var target = SIMD3<Float>(repeating: 0)
    private var fitted = false
    private var lastTime = CACurrentMediaTime()

    var autoRotate = false
    var pointSize: Float = 2.2

    override init() {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            fatalError("Metal is not available on this device")
        }
        self.device = dev
        self.queue = q
        super.init()
    }

    func attach(to view: MTKView) {
        view.device = device
        view.colorPixelFormat = .bgra8Unorm
        view.depthStencilPixelFormat = .depth32Float
        view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        view.isOpaque = false
        view.backgroundColor = .clear
        view.layer.isOpaque = false
        view.preferredFramesPerSecond = 30
        view.isPaused = false
        view.enableSetNeedsDisplay = false
        view.delegate = self
        buildPipeline(for: view)
    }

    private func buildPipeline(for view: MTKView) {
        guard let library = try? device.makeLibrary(source: pcShaderSource, options: nil),
              let vfn = library.makeFunction(name: "pc_vertex"),
              let ffn = library.makeFunction(name: "pc_fragment") else { return }
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vfn
        desc.fragmentFunction = ffn
        desc.colorAttachments[0].pixelFormat = view.colorPixelFormat
        desc.depthAttachmentPixelFormat = view.depthStencilPixelFormat
        pipeline = try? device.makeRenderPipelineState(descriptor: desc)
        let dsd = MTLDepthStencilDescriptor()
        dsd.depthCompareFunction = .less
        dsd.isDepthWriteEnabled = true
        depthState = device.makeDepthStencilState(descriptor: dsd)
    }

    /// Upload a new cloud. The camera is fitted on the first upload; with
    /// `refit == true` (live preview) the orbit target/zoom follow the growing cloud.
    func setPoints(_ points: [CloudVertex], refit: Bool) {
        guard !points.isEmpty else { return }
        let length = points.count * MemoryLayout<CloudVertex>.stride
        if vertexBuffer == nil || vertexBuffer!.length < length {
            vertexBuffer = device.makeBuffer(length: length, options: .storageModeShared)
        }
        guard let buf = vertexBuffer else { return }
        points.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(buf.contents(), base, length) }
        }
        vertexCount = points.count

        var mn = points[0].position
        var mx = points[0].position
        for p in points {
            mn = simd_min(mn, p.position)
            mx = simd_max(mx, p.position)
        }
        let center = (mn + mx) * 0.5
        let ext = mx - mn
        let radius = max(0.08, simd_length(ext) * 0.5)
        let fovy: Float = 55.0 * Float.pi / 180.0
        let want = max(0.55, radius / sin(fovy * 0.5) * 1.12)

        if !fitted {
            target = center
            distance = want
            fitted = true
        } else if refit {
            target = simd_mix(target, center, SIMD3<Float>(repeating: 0.25))
            distance += (want - distance) * 0.15
        }
    }

    // MARK: - Interaction

    func orbit(dx: Float, dy: Float) {
        yaw -= dx * 0.01
        pitch = max(-1.45, min(1.45, pitch + dy * 0.01))
    }

    func zoom(scale: Float) {
        distance = max(0.15, min(60, distance / max(scale, 0.01)))
    }

    func pan(dx: Float, dy: Float) {
        let cp = cosf(pitch)
        let eyeDir = SIMD3<Float>(cp * sinf(yaw), sinf(pitch), cp * cosf(yaw))
        let forward = simd_normalize(-eyeDir)
        let right = simd_normalize(simd_cross(forward, SIMD3<Float>(0, 1, 0)))
        let up = simd_cross(right, forward)
        let k = distance * 0.0016
        target -= right * (dx * k)
        target += up * (dy * k)
    }

    // MARK: - MTKViewDelegate

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let pipeline else { return }
        guard let drawable = view.currentDrawable, let rpd = view.currentRenderPassDescriptor else { return }
        guard let cmd = queue.makeCommandBuffer() else { return }

        let now = CACurrentMediaTime()
        let dt = Float(min(0.1, max(0.0, now - lastTime)))
        lastTime = now
        if autoRotate { yaw += dt * 0.6 }

        let size = view.drawableSize
        guard size.width > 1, size.height > 1 else { return }
        let aspect = Float(size.width / size.height)
        let fovy: Float = 55.0 * Float.pi / 180.0
        let nearZ = max(0.02, distance * 0.02)
        let farZ = distance * 6.0 + 30.0
        let cp = cosf(pitch)
        let eye = target + SIMD3<Float>(cp * sinf(yaw), sinf(pitch), cp * cosf(yaw)) * distance
        let viewM = Self.lookAt(eye: eye, target: target, up: SIMD3<Float>(0, 1, 0))
        let projM = Self.perspective(fovy: fovy, aspect: aspect, near: nearZ, far: farZ)
        var uniforms = PCUniforms(
            viewProj: projM * viewM,
            params: SIMD4<Float>(pointSize * Float(view.contentScaleFactor), 0, 0, 0)
        )

        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        if let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) {
            enc.setRenderPipelineState(pipeline)
            if let depthState { enc.setDepthStencilState(depthState) }
            if let vb = vertexBuffer, vertexCount > 0 {
                enc.setVertexBuffer(vb, offset: 0, index: 0)
                enc.setVertexBytes(&uniforms, length: MemoryLayout<PCUniforms>.stride, index: 1)
                enc.drawPrimitives(type: .point, vertexStart: 0, vertexCount: vertexCount)
            }
            enc.endEncoding()
        }
        cmd.present(drawable)
        cmd.commit()
    }

    private static func lookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) -> simd_float4x4 {
        let z = simd_normalize(eye - target)
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)
        return simd_float4x4(columns: (
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        ))
    }

    private static func perspective(fovy: Float, aspect: Float, near: Float, far: Float) -> simd_float4x4 {
        let ys = 1 / tanf(fovy * 0.5)
        let xs = ys / max(0.0001, aspect)
        let zs = far / (near - far)
        return simd_float4x4(columns: (
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, zs * near, 0)
        ))
    }
}

/// SwiftUI wrapper around the Metal point-cloud renderer.
/// - live mini preview: `interactive: false, autoRotate: true, refit: true`
/// - saved scan viewer: `interactive: true, autoRotate: false, refit: false`
struct PointCloudView: UIViewRepresentable {
    var vertices: [CloudVertex]
    var pointSize: Float = 2.2
    var interactive: Bool = false
    var autoRotate: Bool = false
    var refit: Bool = false

    final class Coordinator: NSObject {
        let renderer = PointCloudRenderer()

        @objc func handlePan(_ g: UIPanGestureRecognizer) {
            let t = g.translation(in: g.view)
            g.setTranslation(.zero, in: g.view)
            renderer.orbit(dx: Float(t.x), dy: Float(t.y))
        }

        @objc func handlePinch(_ g: UIPinchGestureRecognizer) {
            renderer.zoom(scale: Float(g.scale))
            g.scale = 1
        }

        @objc func handleTwoFingerPan(_ g: UIPanGestureRecognizer) {
            let t = g.translation(in: g.view)
            g.setTranslation(.zero, in: g.view)
            renderer.pan(dx: Float(t.x), dy: Float(t.y))
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero, device: MTLCreateSystemDefaultDevice())
        let coord = context.coordinator
        coord.renderer.attach(to: view)
        coord.renderer.autoRotate = autoRotate
        coord.renderer.pointSize = pointSize
        view.isUserInteractionEnabled = interactive
        if interactive {
            let onePan = UIPanGestureRecognizer(target: coord, action: #selector(Coordinator.handlePan(_:)))
            onePan.maximumNumberOfTouches = 1
            view.addGestureRecognizer(onePan)
            let twoPan = UIPanGestureRecognizer(target: coord, action: #selector(Coordinator.handleTwoFingerPan(_:)))
            twoPan.minimumNumberOfTouches = 2
            twoPan.maximumNumberOfTouches = 2
            view.addGestureRecognizer(twoPan)
            let pinch = UIPinchGestureRecognizer(target: coord, action: #selector(Coordinator.handlePinch(_:)))
            view.addGestureRecognizer(pinch)
        }
        coord.renderer.setPoints(vertices, refit: refit)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        let renderer = context.coordinator.renderer
        renderer.autoRotate = autoRotate
        renderer.pointSize = pointSize
        renderer.setPoints(vertices, refit: refit)
    }
}
