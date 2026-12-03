import SwiftUI
import AVFoundation
import UniformTypeIdentifiers

final class PreviewUIView: UIView {
    var onTap: ((CGPoint, CGPoint) -> Void)?

    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }

    override init(frame: CGRect) {
        super.init(frame: frame)
        addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(tapped(_:))))
    }

    required init?(coder: NSCoder) { fatalError() }

    @objc private func tapped(_ g: UITapGestureRecognizer) {
        let lp = g.location(in: self)
        let dp = previewLayer.captureDevicePointConverted(fromLayerPoint: lp)
        onTap?(lp, dp)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        if let c = previewLayer.connection, c.isVideoRotationAngleSupported(0) {
            c.videoRotationAngle = 0
        }
    }
}

struct PreviewView: UIViewRepresentable {
    let session: AVCaptureSession
    let onLayer: (AVCaptureVideoPreviewLayer) -> Void
    let onTap: (CGPoint, CGPoint) -> Void

    func makeUIView(context: Context) -> PreviewUIView {
        let v = PreviewUIView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspect
        v.onTap = onTap
        onLayer(v.previewLayer)
        return v
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {}
}

struct ContentView: View {
    @StateObject private var cam = CameraModel()
    @State private var showLUTPicker = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            PreviewView(session: cam.session, onLayer: { cam.previewLayer = $0 }, onTap: cam.tap)
                .ignoresSafeArea()
            MonitorView(renderer: cam.monitor)
                .ignoresSafeArea()
                .opacity(cam.monitorMode == .off ? 0 : 1)
                .allowsHitTesting(false)
            GeometryReader { _ in
                ForEach(cam.subjects) { s in
                    Rectangle()
                        .stroke(s.id == cam.selectedSubject ? Color.yellow : Color.white.opacity(0.6),
                                lineWidth: s.id == cam.selectedSubject ? 3 : 1.5)
                        .frame(width: s.rect.width, height: s.rect.height)
                        .position(x: s.rect.midX, y: s.rect.midY)
                }
            }
            .ignoresSafeArea()
            .allowsHitTesting(false)
            HStack(alignment: .bottom) {
                controls
                Spacer()
                VStack {
                    Spacer()
                    Button(action: cam.toggleRecord) {
                        ZStack {
                            Circle().stroke(.white, lineWidth: 4).frame(width: 72, height: 72)
                            RoundedRectangle(cornerRadius: cam.isRecording ? 6 : 30)
                                .fill(.red)
                                .frame(width: cam.isRecording ? 30 : 58, height: cam.isRecording ? 30 : 58)
                        }
                    }
                }
            }
            .padding()
            VStack {
                if !cam.status.isEmpty {
                    Text(cam.status)
                        .font(.footnote)
                        .padding(6)
                        .background(.black.opacity(0.6))
                        .cornerRadius(6)
                }
                Spacer()
            }
        }
        .onAppear { cam.start() }
        .fileImporter(isPresented: $showLUTPicker,
                      allowedContentTypes: [UTType(filenameExtension: "cube") ?? .data, .data]) { result in
            if case .success(let url) = result { cam.loadLUT(url) }
        }
    }

    private var controls: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Picker("Profile", selection: $cam.profile) {
                    ForEach(LogProfile.allCases) { Text($0.name).tag($0) }
                }.pickerStyle(.segmented)
                Picker("Res", selection: $cam.width) {
                    Text("4K 16:9").tag(3840)
                    Text("1080p").tag(1920)
                    Text("Open gate 4:3").tag(4032)
                }.pickerStyle(.segmented)
                Picker("FPS", selection: $cam.fps) {
                    Text("24").tag(24)
                    Text("30").tag(30)
                    Text("60").tag(60)
                }.pickerStyle(.segmented)
                Text("Monitor").foregroundColor(.gray)
                Picker("Monitor", selection: $cam.monitorMode) {
                    ForEach(MonitorMode.allCases) { Text($0.name).tag($0) }
                }.pickerStyle(.segmented)
                if cam.monitorMode == .lut {
                    HStack {
                        Button("Load .cube") { showLUTPicker = true }
                        Text(cam.lutName).lineLimit(1)
                    }
                }
                Toggle("Cinematic focus", isOn: $cam.cinematic)
                Toggle("Cinematic blur (LiDAR)", isOn: $cam.cinematicBlur)
                if cam.cinematicBlur {
                    HStack {
                        Text(String(format: "f/%.1f", cam.aperture)).frame(width: 70, alignment: .leading)
                        Slider(value: $cam.aperture, in: 1.4...8, step: 0.1)
                    }
                }
                Toggle("Manual exposure", isOn: $cam.manualExposure)
                if cam.manualExposure {
                    HStack {
                        Text("ISO \(Int(cam.iso))").frame(width: 70, alignment: .leading)
                        Slider(value: $cam.iso, in: 32...1600)
                    }
                    HStack {
                        Text("1/\(Int(cam.shutter))").frame(width: 70, alignment: .leading)
                        Slider(value: $cam.shutter, in: 24...2000)
                    }
                }
                HStack {
                    Text(String(format: "EI %+.1f", cam.evOffset)).frame(width: 70, alignment: .leading)
                    Slider(value: $cam.evOffset, in: -3...3, step: 0.1)
                }
                Toggle("Manual focus", isOn: $cam.manualFocus)
                if cam.manualFocus {
                    Slider(value: $cam.lens, in: 0...1)
                }
            }
            .padding(10)
        }
        .font(.footnote)
        .frame(width: 340, height: 300)
        .background(.black.opacity(0.55))
        .cornerRadius(10)
    }
}
