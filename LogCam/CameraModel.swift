import AVFoundation
import Metal
import Photos
import SwiftUI

enum LogProfile: Int, CaseIterable, Identifiable {
    case slog3, vlog, applelog, hlg
    var id: Int { rawValue }
    var name: String { ["S-Log3", "V-Log", "Apple Log", "HLG"][rawValue] }
}

struct Subject: Identifiable {
    let id: Int
    let rect: CGRect
}

final class CameraModel: NSObject, ObservableObject,
    AVCaptureVideoDataOutputSampleBufferDelegate,
    AVCaptureAudioDataOutputSampleBufferDelegate,
    AVCaptureMetadataOutputObjectsDelegate,
    AVCaptureDataOutputSynchronizerDelegate {

    let session = AVCaptureSession()
    let monitor = MonitorRenderer()
    weak var previewLayer: AVCaptureVideoPreviewLayer?

    private let q = DispatchQueue(label: "logcam.capture")
    private let videoOut = AVCaptureVideoDataOutput()
    private let audioOut = AVCaptureAudioDataOutput()
    private let metaOut = AVCaptureMetadataOutput()
    private let depthOut = AVCaptureDepthDataOutput()
    private let depthProc = DepthProcessor()
    private var sync: AVCaptureDataOutputSynchronizer?
    private var videoInput: AVCaptureDeviceInput?
    private var lidarActive = false
    private var blurPoint = CGPoint(x: 0.5, y: 0.5)
    private var device: AVCaptureDevice?
    private var recorder: LogRecorder?
    private var recording = false
    private var liveProfile: Int32 = 0
    private var liveGain: Float = 1
    private var liveMonitor: Int32 = 0
    private var lastFocusTime = Date.distantPast

    @Published var isRecording = false
    @Published var status = ""
    @Published var profile: LogProfile = .slog3 { didSet { liveProfile = Int32(profile.rawValue) } }
    @Published var evOffset: Float = 0 { didSet { liveGain = pow(2, evOffset) } }
    @Published var width = 3840 {
        didSet {
            if cinematicBlur && width == 3840 { width = 1920; return }
            applyFormat()
        }
    }
    @Published var fps = 30 { didSet { applyFormat() } }
    @Published var manualExposure = false { didSet { applyExposure() } }
    @Published var iso: Float = 100 { didSet { applyExposure() } }
    @Published var shutter: Double = 60 { didSet { applyExposure() } }
    @Published var manualFocus = false { didSet { applyFocus() } }
    @Published var lens: Float = 0.5 { didSet { applyFocus() } }
    @Published var monitorMode: MonitorMode = .off { didSet { liveMonitor = Int32(monitorMode.rawValue) } }
    @Published var lutName = "None"
    @Published var cinematic = false { didSet { applyCinematic() } }
    @Published var subjects: [Subject] = []
    @Published var selectedSubject: Int?
    @Published var autoPick = true
    @Published var cinematicBlur = false { didSet { applyBlur() } }
    @Published var aperture: Float = 2.8

    func start() {
        AVCaptureDevice.requestAccess(for: .video) { ok in
            guard ok else { return }
            AVCaptureDevice.requestAccess(for: .audio) { _ in
                self.q.async { self.configure() }
            }
        }
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { _ in }
    }

    private func configure() {
        guard let dev = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let vin = try? AVCaptureDeviceInput(device: dev) else { return }
        device = dev
        session.beginConfiguration()
        session.automaticallyConfiguresCaptureDeviceForWideColor = false
        session.sessionPreset = .inputPriority
        if session.canAddInput(vin) { session.addInput(vin); videoInput = vin }
        if let mic = AVCaptureDevice.default(for: .audio),
           let ain = try? AVCaptureDeviceInput(device: mic),
           session.canAddInput(ain) { session.addInput(ain) }
        videoOut.alwaysDiscardsLateVideoFrames = true
        audioOut.setSampleBufferDelegate(self, queue: q)
        if session.canAddOutput(videoOut) { session.addOutput(videoOut) }
        if session.canAddOutput(audioOut) { session.addOutput(audioOut) }
        if session.canAddOutput(metaOut) {
            session.addOutput(metaOut)
            metaOut.setMetadataObjectsDelegate(self, queue: .main)
            if metaOut.availableMetadataObjectTypes.contains(.face) {
                metaOut.metadataObjectTypes = [.face]
            }
        }
        session.commitConfiguration()
        applyFormatNow()
        makeSynchronizer()
        session.startRunning()
        fixPreview()
    }

    private func fixPreview() {
        DispatchQueue.main.async {
            if let c = self.previewLayer?.connection, c.isVideoRotationAngleSupported(0) {
                c.videoRotationAngle = 0
            }
        }
    }

    private func makeSynchronizer() {
        let outs: [AVCaptureOutput] = lidarActive ? [videoOut, depthOut] : [videoOut]
        let s = AVCaptureDataOutputSynchronizer(dataOutputs: outs)
        s.setDelegate(self, queue: q)
        sync = s
    }

    private func applyBlur() {
        let on = cinematicBlur
        if on {
            if width == 3840 { width = 1920 }
            if fps == 60 { fps = 30 }
            if !cinematic { cinematic = true }
            if monitorMode == .off { monitorMode = .rec709 }
        }
        depthProc.reset()
        q.async { self.switchDevice(lidar: on) }
    }

    private func switchDevice(lidar: Bool) {
        guard !recording, lidar != lidarActive else { return }
        let type: AVCaptureDevice.DeviceType = lidar ? .builtInLiDARDepthCamera : .builtInWideAngleCamera
        guard let newDev = AVCaptureDevice.default(type, for: .video, position: .back),
              let newIn = try? AVCaptureDeviceInput(device: newDev) else {
            DispatchQueue.main.async {
                self.status = "LiDAR camera not available"
                self.cinematicBlur = false
            }
            return
        }
        sync = nil
        session.beginConfiguration()
        if let old = videoInput { session.removeInput(old) }
        if session.canAddInput(newIn) {
            session.addInput(newIn)
            videoInput = newIn
        }
        if lidar {
            if !session.outputs.contains(depthOut), session.canAddOutput(depthOut) {
                session.addOutput(depthOut)
            }
            depthOut.isFilteringEnabled = true
        } else if session.outputs.contains(depthOut) {
            session.removeOutput(depthOut)
        }
        session.commitConfiguration()
        device = newDev
        lidarActive = lidar
        let ok = applyFormatNow()
        if lidar && !ok {
            lidarActive = true
            switchDevice(lidar: false)
            DispatchQueue.main.async {
                self.status = "LiDAR camera has no 10-bit HLG format for this setting"
                self.cinematicBlur = false
            }
            return
        }
        makeSynchronizer()
        fixPreview()
    }

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer, didOutput collection: AVCaptureSynchronizedDataCollection) {
        guard let sv = collection.synchronizedData(for: videoOut) as? AVCaptureSynchronizedSampleBufferData,
              !sv.sampleBufferWasDropped else { return }
        var depth: AVDepthData?
        if lidarActive,
           let sd = collection.synchronizedData(for: depthOut) as? AVCaptureSynchronizedDepthData,
           !sd.depthDataWasDropped {
            depth = sd.depthData
        }
        handleFrame(sv.sampleBuffer, depth: depth)
    }

    private func handleFrame(_ sb: CMSampleBuffer, depth: AVDepthData?) {
        guard let pb = CMSampleBufferGetImageBuffer(sb) else { return }
        var blur = BlurParams.off
        var tex: MTLTexture?
        if cinematicBlur, lidarActive {
            let pts = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb))
            if let r = depthProc.process(depth, point: blurPoint, pts: pts, aperture: aperture, imageWidth: CVPixelBufferGetWidth(pb)) {
                tex = r.0
                blur = r.1
            }
        }
        recorder?.appendVideo(sb, profile: liveProfile, gain: liveGain, blur: blur, depth: tex)
        if liveMonitor != 0 {
            monitor.render(pb, mode: liveMonitor, profile: liveProfile, gain: liveGain, blur: blur, depth: tex)
        }
    }

    private func applyFormat() {
        q.async { self.applyFormatNow() }
    }

    @discardableResult
    private func applyFormatNow() -> Bool {
        guard let dev = device, !recording else { return false }
        let openGate = width == 4032
        let rate = Double(fps)
        let matches = dev.formats.filter { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            let w = Int(d.width), h = Int(d.height)
            let maxGateW = lidarActive ? 2100 : 100_000
            let shapeOK = openGate ? (w * 3 == h * 4 && w >= 1920 && w <= maxGateW) : (w == width && w * 9 == h * 16)
            return shapeOK
                && CMFormatDescriptionGetMediaSubType(f.formatDescription) == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                && f.supportedColorSpaces.contains(.HLG_BT2020)
                && (!lidarActive || !f.supportedDepthDataFormats.isEmpty)
                && f.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= rate && $0.maxFrameRate >= rate }
        }.sorted { a, b in
            let wa = CMVideoFormatDescriptionGetDimensions(a.formatDescription).width
            let wb = CMVideoFormatDescriptionGetDimensions(b.formatDescription).width
            return wa == wb ? (!a.isVideoBinned && b.isVideoBinned) : wa > wb
        }
        guard let fmt = matches.first else {
            let msg = openGate ? "No 10-bit open gate format at \(fps) fps, try 24 or 30" : "No 10-bit HLG format for this setting"
            DispatchQueue.main.async { self.status = msg }
            return false
        }
        var ok = true
        do {
            try dev.lockForConfiguration()
            dev.activeFormat = fmt
            dev.activeColorSpace = .HLG_BT2020
            let d = CMTime(value: 1, timescale: CMTimeScale(fps))
            dev.activeVideoMinFrameDuration = d
            dev.activeVideoMaxFrameDuration = d
            if lidarActive {
                let depthFormats = fmt.supportedDepthDataFormats.filter {
                    let t = CMFormatDescriptionGetMediaSubType($0.formatDescription)
                    return t == kCVPixelFormatType_DepthFloat32 || t == kCVPixelFormatType_DepthFloat16
                }
                let best = depthFormats.max { a, b in
                    let da = CMVideoFormatDescriptionGetDimensions(a.formatDescription)
                    let db = CMVideoFormatDescriptionGetDimensions(b.formatDescription)
                    return Int(da.width) * Int(da.height) < Int(db.width) * Int(db.height)
                }
                if let best {
                    dev.activeDepthDataFormat = best
                } else {
                    ok = false
                }
            }
            dev.unlockForConfiguration()
            let tenBit = kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            if videoOut.availableVideoPixelFormatTypes.contains(tenBit) {
                videoOut.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: tenBit]
            } else {
                ok = false
                DispatchQueue.main.async { self.status = "10-bit video output not available" }
            }
            if ok {
                let note = (openGate && lidarActive) ? "Open gate with blur runs at \(CMVideoFormatDescriptionGetDimensions(fmt.formatDescription).width)x\(CMVideoFormatDescriptionGetDimensions(fmt.formatDescription).height)" : ""
                DispatchQueue.main.async { self.status = note }
            }
        } catch {
            ok = false
            DispatchQueue.main.async { self.status = "Format error" }
        }
        applyExposureNow()
        applyFocusNow()
        return ok
    }

    private func applyExposure() {
        q.async { self.applyExposureNow() }
    }

    private func applyExposureNow() {
        guard let dev = device else { return }
        let manual = manualExposure
        let isoValue = min(max(iso, dev.activeFormat.minISO), dev.activeFormat.maxISO)
        var dur = CMTime(value: 1, timescale: CMTimeScale(max(shutter, 1)))
        dur = CMTimeMaximum(dur, dev.activeFormat.minExposureDuration)
        dur = CMTimeMinimum(dur, dev.activeMaxExposureDuration)
        do {
            try dev.lockForConfiguration()
            if manual {
                dev.setExposureModeCustom(duration: dur, iso: isoValue, completionHandler: nil)
            } else {
                dev.exposureMode = .continuousAutoExposure
            }
            dev.unlockForConfiguration()
        } catch {}
    }

    private func applyFocus() {
        q.async { self.applyFocusNow() }
    }

    private func applyFocusNow() {
        guard let dev = device else { return }
        let manual = manualFocus
        let pos = lens
        do {
            try dev.lockForConfiguration()
            if manual {
                dev.setFocusModeLocked(lensPosition: pos, completionHandler: nil)
            } else if dev.isFocusModeSupported(.continuousAutoFocus) {
                dev.focusMode = .continuousAutoFocus
            }
            dev.unlockForConfiguration()
        } catch {}
    }

    private func applyCinematic() {
        let on = cinematic
        if on {
            manualFocus = false
        } else {
            subjects = []
            selectedSubject = nil
            autoPick = true
        }
        q.async {
            guard let dev = self.device, dev.isSmoothAutoFocusSupported else { return }
            do {
                try dev.lockForConfiguration()
                dev.isSmoothAutoFocusEnabled = on
                dev.unlockForConfiguration()
            } catch {}
        }
    }

    private func trackFocus(_ p: CGPoint) {
        blurPoint = p
        if manualFocus { return }
        let manualExp = manualExposure
        q.async {
            guard let dev = self.device else { return }
            do {
                try dev.lockForConfiguration()
                if dev.isFocusPointOfInterestSupported {
                    dev.focusPointOfInterest = p
                }
                if dev.isFocusModeSupported(.continuousAutoFocus) {
                    dev.focusMode = .continuousAutoFocus
                }
                if !manualExp, dev.isExposurePointOfInterestSupported {
                    dev.exposurePointOfInterest = p
                    dev.exposureMode = .continuousAutoExposure
                }
                dev.unlockForConfiguration()
            } catch {}
        }
    }

    func tap(_ layerPoint: CGPoint, _ devicePoint: CGPoint) {
        if cinematic, let hit = subjects.first(where: { $0.rect.insetBy(dx: -14, dy: -14).contains(layerPoint) }) {
            selectedSubject = hit.id
            autoPick = true
            trackFocus(devicePoint)
            return
        }
        if cinematic {
            selectedSubject = nil
            autoPick = false
        }
        manualFocus = false
        blurPoint = devicePoint
        q.async {
            guard let dev = self.device, dev.isFocusPointOfInterestSupported else { return }
            do {
                try dev.lockForConfiguration()
                dev.focusPointOfInterest = devicePoint
                dev.focusMode = .autoFocus
                dev.unlockForConfiguration()
            } catch {}
        }
    }

    func metadataOutput(_ output: AVCaptureMetadataOutput, didOutput metadataObjects: [AVMetadataObject], from connection: AVCaptureConnection) {
        guard cinematic, let layer = previewLayer else { return }
        var found: [Subject] = []
        for obj in metadataObjects {
            guard let face = obj as? AVMetadataFaceObject,
                  let t = layer.transformedMetadataObject(for: face) else { continue }
            found.append(Subject(id: face.faceID, rect: t.bounds))
        }
        subjects = found
        if let sel = selectedSubject, !found.contains(where: { $0.id == sel }) {
            selectedSubject = nil
        }
        if selectedSubject == nil, autoPick,
           let big = found.max(by: { $0.rect.width * $0.rect.height < $1.rect.width * $1.rect.height }) {
            selectedSubject = big.id
        }
        guard let s = found.first(where: { $0.id == selectedSubject }) else { return }
        let now = Date()
        if now.timeIntervalSince(lastFocusTime) > 0.2 {
            lastFocusTime = now
            let p = layer.captureDevicePointConverted(fromLayerPoint: CGPoint(x: s.rect.midX, y: s.rect.midY))
            trackFocus(p)
        }
    }

    func loadLUT(_ url: URL) {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        if let name = monitor.loadLUT(url: url) {
            lutName = name
            monitorMode = .lut
            status = ""
        } else {
            status = "Could not read LUT (needs a 3D .cube file)"
        }
    }

    func toggleRecord() {
        q.async {
            if self.recording { self.stopRecording() } else { self.startRecording() }
        }
    }

    private func startRecording() {
        guard let dev = device else { return }
        let dims = CMVideoFormatDescriptionGetDimensions(dev.activeFormat.formatDescription)
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let stamp = Int(Date().timeIntervalSince1970)
        let url = docs.appendingPathComponent("LogCam_\(stamp)_\(profile.name).mov")
        let audio = audioOut.recommendedAudioSettingsForAssetWriter(writingTo: .mov) as? [String: Any]
        guard let r = LogRecorder(url: url, width: Int(dims.width), height: Int(dims.height), audioSettings: audio) else {
            DispatchQueue.main.async { self.status = "Recorder failed to start" }
            return
        }
        recorder = r
        recording = true
        DispatchQueue.main.async { self.isRecording = true; self.status = "" }
    }

    private func stopRecording() {
        guard let r = recorder else { return }
        recorder = nil
        recording = false
        DispatchQueue.main.async { self.isRecording = false }
        r.finish { url in
            guard let url else {
                DispatchQueue.main.async { self.status = "Save failed" }
                return
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
            }) { ok, _ in
                DispatchQueue.main.async { self.status = ok ? "Saved to Photos and Files" : "Saved to Files only" }
            }
        }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        recorder?.appendAudio(sampleBuffer)
    }
}
