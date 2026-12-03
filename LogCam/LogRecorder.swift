import AVFoundation
import Metal
import VideoToolbox

struct ShaderParams {
    var profile: Int32
    var gain: Float
}

final class LogRecorder {
    private let device = MTLCreateSystemDefaultDevice()!
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private var cache: CVMetalTextureCache?
    private let writer: AVAssetWriter
    private let videoInput: AVAssetWriterInput
    private let audioInput: AVAssetWriterInput?
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private var started = false
    private let dummyDepth: MTLTexture
    let url: URL

    init?(url: URL, width: Int, height: Int, audioSettings: [String: Any]?) {
        self.url = url
        guard let lib = device.makeDefaultLibrary(),
              let fn = lib.makeFunction(name: "logConvert"),
              let pso = try? device.makeComputePipelineState(function: fn),
              let q = device.makeCommandQueue(),
              let w = try? AVAssetWriter(outputURL: url, fileType: .mov) else { return nil }
        pipeline = pso
        queue = q
        writer = w
        dummyDepth = makeDummyDepth(device)
        CVMetalTextureCacheCreate(nil, nil, device, nil, &cache)

        let bitrate = width * height >= 8_000_000 ? 120_000_000 : 50_000_000
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoProfileLevelKey: kVTProfileLevel_HEVC_Main10_AutoLevel as String,
                AVVideoAverageBitRateKey: bitrate
            ]
        ]
        videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        videoInput.expectsMediaDataInRealTime = true
        adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoInput,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
                kCVPixelBufferMetalCompatibilityKey as String: true,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:]
            ])
        writer.add(videoInput)

        if let audioSettings {
            let ai = AVAssetWriterInput(mediaType: .audio, outputSettings: audioSettings)
            ai.expectsMediaDataInRealTime = true
            writer.add(ai)
            audioInput = ai
        } else {
            audioInput = nil
        }
    }

    private func texture(_ pb: CVPixelBuffer, plane: Int, format: MTLPixelFormat, write: Bool) -> (CVMetalTexture, MTLTexture)? {
        guard let cache else { return nil }
        var t: CVMetalTexture?
        var attrs: CFDictionary?
        if write {
            let usage = MTLTextureUsage([.shaderRead, .shaderWrite]).rawValue
            attrs = [kCVMetalTextureUsage as String: usage] as CFDictionary
        }
        let w = CVPixelBufferGetWidthOfPlane(pb, plane)
        let h = CVPixelBufferGetHeightOfPlane(pb, plane)
        let status = CVMetalTextureCacheCreateTextureFromImage(nil, cache, pb, attrs, format, w, h, plane, &t)
        guard status == kCVReturnSuccess, let t, let mt = CVMetalTextureGetTexture(t) else { return nil }
        return (t, mt)
    }

    func appendVideo(_ sb: CMSampleBuffer, profile: Int32, gain: Float, blur: BlurParams, depth: MTLTexture?) {
        guard let src = CMSampleBufferGetImageBuffer(sb) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sb)
        if !started {
            guard writer.startWriting() else { return }
            writer.startSession(atSourceTime: pts)
            started = true
        }
        guard writer.status == .writing, videoInput.isReadyForMoreMediaData, let pool = adaptor.pixelBufferPool else { return }

        var outPB: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(nil, pool, &outPB)
        guard let out = outPB else { return }
        CVBufferSetAttachment(out, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, .shouldPropagate)
        CVBufferSetAttachment(out, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)

        guard let iy = texture(src, plane: 0, format: .r16Unorm, write: false),
              let ic = texture(src, plane: 1, format: .rg16Unorm, write: false),
              let oy = texture(out, plane: 0, format: .r16Unorm, write: true),
              let oc = texture(out, plane: 1, format: .rg16Unorm, write: true),
              let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return }

        var params = ShaderParams(profile: profile, gain: gain)
        var blurCopy = blur
        enc.setComputePipelineState(pipeline)
        enc.setTexture(iy.1, index: 0)
        enc.setTexture(ic.1, index: 1)
        enc.setTexture(oy.1, index: 2)
        enc.setTexture(oc.1, index: 3)
        enc.setTexture(depth ?? dummyDepth, index: 4)
        enc.setBytes(&params, length: MemoryLayout<ShaderParams>.size, index: 0)
        enc.setBytes(&blurCopy, length: MemoryLayout<BlurParams>.size, index: 1)
        let grid = MTLSize(width: ic.1.width, height: ic.1.height, depth: 1)
        enc.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        adaptor.append(out, withPresentationTime: pts)
        CVMetalTextureCacheFlush(cache!, 0)
    }

    func appendAudio(_ sb: CMSampleBuffer) {
        guard started, writer.status == .writing, let audioInput, audioInput.isReadyForMoreMediaData else { return }
        audioInput.append(sb)
    }

    func finish(_ done: @escaping (URL?) -> Void) {
        guard started else { done(nil); return }
        videoInput.markAsFinished()
        audioInput?.markAsFinished()
        writer.finishWriting { [url, writer] in
            done(writer.status == .completed ? url : nil)
        }
    }
}
