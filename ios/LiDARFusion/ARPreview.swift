import SwiftUI
import ARKit
import SceneKit

/// Live camera preview driven by the shared ARSession. No mesh overlay is drawn so the raw view stays visible.
struct ARPreviewView: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = true
        view.antialiasingMode = .multisampling4X
        view.contentMode = .scaleAspectFill
        view.isUserInteractionEnabled = false
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}
