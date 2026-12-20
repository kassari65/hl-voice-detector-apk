import AVFoundation
import Foundation

@MainActor
final class AudioRecorderService: NSObject, ObservableObject {
    @Published private(set) var isRecording: Bool = false
    @Published private(set) var audioLevel: Double = 0.0
    @Published private(set) var durationSeconds: TimeInterval = 0.0

    private var recorder: AVAudioRecorder?
    private var meterTimer: Timer?
    private var currentFileURL: URL?
    private var startDate: Date?

    func requestPermission() async -> Bool {
        if #available(iOS 17.0, *) {
            return await AVAudioApplication.requestRecordPermission()
        } else {
            return await withCheckedContinuation { continuation in
                AVAudioSession.sharedInstance().requestRecordPermission { granted in
                    continuation.resume(returning: granted)
                }
            }
        }
    }

    func startRecording() async throws {
        let granted = await requestPermission()
        guard granted else {
            throw VoiceDetectorError.microphonePermissionDenied
        }

        stopAndCleanup(deleteFile: true)

        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(
                .playAndRecord,
                mode: .default,
                options: [.defaultToSpeaker, .allowBluetooth]
            )
            try session.setActive(true, options: [])
        } catch {
            throw VoiceDetectorError.recorderFailed("Không kích hoạt được phiên âm thanh (\(error.localizedDescription)).")
        }

        // Thu trực tiếp Linear PCM WAV 16kHz Mono 16-bit:
        // - Khớp chuẩn 16kHz của mô hình Wav2Vec2-XLS-R + AASIST
        // - Không bị nén lossy AAC làm méo phổ âm học
        let fileURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("hl_recording_\(Int(Date().timeIntervalSince1970)).wav")

        let settings: [String: Any] = [
            AVFormatIDKey: Int(kAudioFormatLinearPCM),
            AVSampleRateKey: 16_000.0,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
            AVEncoderAudioQualityKey: AVAudioQuality.high.rawValue,
        ]

        do {
            let rec = try AVAudioRecorder(url: fileURL, settings: settings)
            rec.isMeteringEnabled = true
            guard rec.prepareToRecord(), rec.record() else {
                throw VoiceDetectorError.recorderFailed("Thiết bị từ chối bắt đầu ghi âm.")
            }
            recorder = rec
            currentFileURL = fileURL
            startDate = Date()
            durationSeconds = 0.0
            audioLevel = 0.06
            isRecording = true
            startMeteringTimer()
        } catch let err as VoiceDetectorError {
            deactivateAudioSession()
            throw err
        } catch {
            deactivateAudioSession()
            throw VoiceDetectorError.recorderFailed(error.localizedDescription)
        }
    }

    func stopRecording() -> (url: URL, duration: TimeInterval)? {
        let elapsed = max(recorder?.currentTime ?? 0.0, startDate.map { Date().timeIntervalSince($0) } ?? 0.0)
        let savedURL = currentFileURL
        stopAndCleanup(deleteFile: false)
        guard let url = savedURL else { return nil }
        return (url, elapsed)
    }

    func cancelRecording() {
        stopAndCleanup(deleteFile: true)
    }

    private func startMeteringTimer() {
        meterTimer?.invalidate()
        meterTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.pollMeters()
            }
        }
    }

    private func pollMeters() {
        guard let rec = recorder, rec.isRecording else { return }
        rec.updateMeters()
        let powerDb = Double(rec.averagePower(forChannel: 0))
        // Ánh xạ dBFS (-55 dB .. -8 dB) -> 0.05 .. 1.0 giống Android App
        let normalized: Double
        if powerDb.isFinite && powerDb > -155.0 {
            normalized = min(1.0, max(0.05, (powerDb + 55.0) / 47.0))
        } else {
            normalized = 0.06
        }
        // Làm mượt nhẹ exponential smoothing để vòng sóng Shazam uyển chuyển ở 60fps
        audioLevel = audioLevel * 0.55 + normalized * 0.45
        if let startDate {
            durationSeconds = max(rec.currentTime, Date().timeIntervalSince(startDate))
        } else {
            durationSeconds = rec.currentTime
        }
    }

    private func stopAndCleanup(deleteFile: Bool) {
        meterTimer?.invalidate()
        meterTimer = nil

        if let rec = recorder {
            if rec.isRecording {
                rec.stop()
            }
            recorder = nil
        }

        if deleteFile, let url = currentFileURL {
            try? FileManager.default.removeItem(at: url)
        }
        currentFileURL = nil
        startDate = nil
        isRecording = false
        audioLevel = 0.0
        durationSeconds = 0.0
        deactivateAudioSession()
    }

    private func deactivateAudioSession() {
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}
