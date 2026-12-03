import Metal
import QuartzCore
import SwiftUI

enum MonitorMode: Int, CaseIterable, Identifiable {
    case off, log, rec709, lut
    var id: Int { rawValue }
    var name: String { ["Off", "Log", "Rec.709", "LUT"][rawValue] }
}

struct DisplayParams {
    var mode: Int32
    var profile: Int32
    var gain: Float
    var lutSize: Int32
}

final class MonitorRenderer {
    let device = MTLCreateSystemDefaultDevice()!
    var layer: CAMetalLayer?
    private let queue: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private var cache: CVMetalTextureCache?
    private var lutTexture: MTLTexture
    private var lutSize: Int32 = 2
    private let lock = NSLock()
    private let dummyDepth: MTLTexture

    init() {
        queue = device.makeCommandQueue()!
        let lib = device.makeDefaultLibrary()!
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = lib.makeFunction(name: "monitorVertex")
        desc.fragmentFunction = lib.makeFunction(name: "monitorFragment")
        desc.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipeline = try! device.makeRenderPipelineState(descriptor: desc)
        lutTexture = MonitorRenderer.makeLUT(device: device, size: 2, values: [Float16](repeating: 1, count: 32))!
        dummyDepth = makeDummyDepth(device)
        CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
    }

    private static func makeLUT(device: MTLDevice, size n: Int, values: [Float16]) -> MTLTexture? {
        let d = MTLTextureDescriptor()
        d.textureType = .type3D
        d.pixelFormat = .rgba16Float
        d.width = n
        d.height = n
        d.depth = n
        d.usage = .shaderRead
        guard let t = device.makeTexture(descriptor: d) else { return nil }
        values.withUnsafeBytes { raw in
            t.replace(region: MTLRegionMake3D(0, 0, 0, n, n, n), mipmapLevel: 0, slice: 0,
                      withBytes: raw.baseAddress!, bytesPerRow: n * 8, bytesPerImage: n * n * 8)
        }
        return t
    }

    func loadLUT(url: URL) -> String? {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        var n = 0
        var values: [Float16] = []
        for line in text.split(whereSeparator: \.isNewline) {
            let t = line.trimmingCharacters(in: .whitespaces)
            if t.isEmpty || t.hasPrefix("#") { continue }
            if t.hasPrefix("LUT_3D_SIZE") {
                n = Int(t.split(separator: " ").last ?? "") ?? 0
                continue
            }
            let parts = t.split(whereSeparator: { $0 == " " || $0 == "\t" })
            if parts.count == 3, let r = Float(parts[0]), let g = Float(parts[1]), let b = Float(parts[2]) {
                values.append(Float16(r))
                values.append(Float16(g))
                values.append(Float16(b))
                values.append(1)
            }
        }
        guard n >= 2, n <= 128, values.count == n * n * n * 4,
              let tex = MonitorRenderer.makeLUT(device: device, size: n, values: values) else { return nil }
        lock.lock()
        lutTexture = tex
        lutSize = Int32(n)
        lock.unlock()
        return url.deletingPathExtension().lastPathComponent
    }

    private func texture(_ pb: CVPixelBuffer, plane: Int, format: MTLPixelFormat) -> (CVMetalTexture, MTLTexture)? {
        guard let cache else { return nil }
        var t: CVMetalTexture?
        let w = CVPixelBufferGetWidthOfPlane(pb, plane)
        let h = CVPixelBufferGetHeightOfPlane(pb, plane)
        let status = CVMetalTextureCacheCreateTextureFromImage(nil, cache, pb, nil, format, w, h, plane, &t)
        guard status == kCVReturnSuccess, let t, let mt = CVMetalTextureGetTexture(t) else { return nil }
        return (t, mt)
    }

    func render(_ pb: CVPixelBuffer, mode: Int32, profile: Int32, gain: Float, blur: BlurParams, depth: MTLTexture?) {
        guard let layer,
              layer.drawableSize.width > 0,
              let ty = texture(pb, plane: 0, format: .r16Unorm),
              let tc = texture(pb, plane: 1, format: .rg16Unorm),
              let drawable = layer.nextDrawable(),
              let cmd = queue.makeCommandBuffer() else { return }

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = drawable.texture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.colorAttachments[0].storeAction = .store
        guard let enc = cmd.makeRenderCommandEncoder(descriptor: pass) else { return }

        let dw = Double(drawable.texture.width)
        let dh = Double(drawable.texture.height)
        let bw = Double(CVPixelBufferGetWidth(pb))
        let bh = Double(CVPixelBufferGetHeight(pb))
        let scale = min(dw / bw, dh / bh)
        let vw = bw * scale
        let vh = bh * scale
        enc.setViewport(MTLViewport(originX: (dw - vw) / 2, originY: (dh - vh) / 2, width: vw, height: vh, znear: 0, zfar: 1))

        lock.lock()
        let lut = lutTexture
        var params = DisplayParams(mode: mode, profile: profile, gain: gain, lutSize: lutSize)
        lock.unlock()

        enc.setRenderPipelineState(pipeline)
        enc.setFragmentTexture(ty.1, index: 0)
        enc.setFragmentTexture(tc.1, index: 1)
        enc.setFragmentTexture(lut, index: 2)
        enc.setFragmentTexture(depth ?? dummyDepth, index: 3)
        var blurCopy = blur
        enc.setFragmentBytes(&params, length: MemoryLayout<DisplayParams>.size, index: 0)
        enc.setFragmentBytes(&blurCopy, length: MemoryLayout<BlurParams>.size, index: 1)
        enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        enc.endEncoding()
        cmd.present(drawable)
        cmd.addCompletedHandler { _ in
            _ = ty
            _ = tc
            _ = pb
        }
        cmd.commit()
    }
}

final class MonitorUIView: UIView {
    override class var layerClass: AnyClass { CAMetalLayer.self }
    var metalLayer: CAMetalLayer { layer as! CAMetalLayer }

    override func layoutSubviews() {
        super.layoutSubviews()
        let s = contentScaleFactor
        metalLayer.drawableSize = CGSize(width: bounds.width * s, height: bounds.height * s)
    }
}

struct MonitorView: UIViewRepresentable {
    let renderer: MonitorRenderer

    func makeUIView(context: Context) -> MonitorUIView {
        let v = MonitorUIView()
        v.isUserInteractionEnabled = false
        v.backgroundColor = .black
        v.metalLayer.device = renderer.device
        v.metalLayer.pixelFormat = .bgra8Unorm
        v.metalLayer.framebufferOnly = true
        v.metalLayer.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        renderer.layer = v.metalLayer
        return v
    }

    func updateUIView(_ uiView: MonitorUIView, context: Context) {}
}
