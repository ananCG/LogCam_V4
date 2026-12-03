import AVFoundation
import Metal

struct BlurParams {
    var focusInv: Float
    var k: Float
    var maxR: Float
    var enabled: Int32
    static let off = BlurParams(focusInv: 0, k: 0, maxR: 0, enabled: 0)
}

func makeDummyDepth(_ device: MTLDevice) -> MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: 1, height: 1, mipmapped: false)
    d.usage = .shaderRead
    return device.makeTexture(descriptor: d)!
}

final class DepthProcessor {
    private let device = MTLCreateSystemDefaultDevice()!
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private var cache: CVMetalTextureCache?
    private var out: MTLTexture?
    private var focusInv: Float = 0
    private var haveFocus = false
    private var lastPTS: Double = 0

    init() {
        queue = device.makeCommandQueue()!
        let lib = device.makeDefaultLibrary()!
        pipeline = try! device.makeComputePipelineState(function: lib.makeFunction(name: "depthPrep")!)
        CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)
    }

    func reset() {
        haveFocus = false
        out = nil
    }

    func process(_ depth: AVDepthData?, point: CGPoint, pts: Double, aperture: Float, imageWidth: Int) -> (MTLTexture, BlurParams)? {
        var tex = out
        if let depth {
            let d32 = depth.depthDataType == kCVPixelFormatType_DepthFloat32
                ? depth
                : depth.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
            let map = d32.depthDataMap
            updateFocus(map, point, pts)
            tex = prep(map) ?? tex
        }
        guard let t = tex, haveFocus else { return nil }
        let w = Float(imageWidth)
        return (t, BlurParams(focusInv: focusInv, k: w * 0.07 / max(aperture, 0.5), maxR: w * 0.015, enabled: 1))
    }

    private func updateFocus(_ map: CVPixelBuffer, _ p: CGPoint, _ pts: Double) {
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return }
        let w = CVPixelBufferGetWidth(map)
        let h = CVPixelBufferGetHeight(map)
        let bpr = CVPixelBufferGetBytesPerRow(map)
        let cx = Int(min(max(p.x, 0), 1) * CGFloat(w - 1))
        let cy = Int(min(max(p.y, 0), 1) * CGFloat(h - 1))
        var vals: [Float] = []
        for dy in -2...2 {
            for dx in -2...2 {
                let x = min(max(cx + dx, 0), w - 1)
                let y = min(max(cy + dy, 0), h - 1)
                let v = base.advanced(by: y * bpr).assumingMemoryBound(to: Float.self)[x]
                if v.isFinite && v > 0.15 && v < 30 { vals.append(v) }
            }
        }
        let dt = Float(min(max(pts - lastPTS, 0), 0.2))
        lastPTS = pts
        guard !vals.isEmpty else { return }
        vals.sort()
        let target = 1 / vals[vals.count / 2]
        if !haveFocus {
            focusInv = target
            haveFocus = true
        } else {
            focusInv += (target - focusInv) * (1 - exp(-dt / 0.22))
        }
    }

    private func prep(_ map: CVPixelBuffer) -> MTLTexture? {
        guard let cache else { return nil }
        let w = CVPixelBufferGetWidth(map)
        let h = CVPixelBufferGetHeight(map)
        var t: CVMetalTexture?
        let status = CVMetalTextureCacheCreateTextureFromImage(nil, cache, map, nil, .r32Float, w, h, 0, &t)
        guard status == kCVReturnSuccess, let t, let src = CVMetalTextureGetTexture(t) else { return nil }
        if out == nil || out!.width != w || out!.height != h {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Float, width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            out = device.makeTexture(descriptor: d)
        }
        guard let dst = out, let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else { return nil }
        var fb: Float = (haveFocus && focusInv > 0) ? 1 / focusInv : 2.0
        enc.setComputePipelineState(pipeline)
        enc.setTexture(src, index: 0)
        enc.setTexture(dst, index: 1)
        enc.setBytes(&fb, length: MemoryLayout<Float>.size, index: 0)
        enc.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        _ = t
        return dst
    }
}
