import Combine
import Foundation
import SwiftUI
import UIKit

@MainActor
final class DetectorViewModel: ObservableObject {
    @Published private(set) var isRecording: Bool = false
    @Published private(set) var isLoading: Bool = false
    @Published private(set) var slowWakeup: Bool = false
    @Published private(set) var audioLevel: Double = 0.0
    @Published private(set) var recordingDuration: TimeInterval = 0.0
    @Published private(set) var result: PredictionResult?
    @Published private(set) var resultSourceName: String?
    @Published private(set) var errorMessage: String?
    @Published private(set) var isPermissionDeniedError: Bool = false

    let historyStore: HistoryStore
    private let recorder: AudioRecorderService
    private let api: VoiceDetectorAPI

    private var cancellables = Set<AnyCancellable>()
    private var activeUploadTask: Task<Void, Never>?
    private var slowWakeupTask: Task<Void, Never>?
    private var isBusy: Bool = false

    init(
        historyStore: HistoryStore? = nil,
        recorder: AudioRecorderService? = nil,
        api: VoiceDetectorAPI = VoiceDetectorAPI()
    ) {
        let resolvedHistory = historyStore ?? HistoryStore()
        let resolvedRecorder = recorder ?? AudioRecorderService()
        self.historyStore = resolvedHistory
        self.recorder = resolvedRecorder
        self.api = api

        resolvedRecorder.$isRecording
            .receive(on: RunLoop.main)
            .assign(to: &$isRecording)

        resolvedRecorder.$audioLevel
            .receive(on: RunLoop.main)
            .assign(to: &$audioLevel)

        resolvedRecorder.$durationSeconds
            .receive(on: RunLoop.main)
            .assign(to: &$recordingDuration)

        resolvedHistory.objectWillChange
            .receive(on: RunLoop.main)
            .sink { [weak self] _ in
                self?.objectWillChange.send()
            }
            .store(in: &cancellables)
    }

    var formattedDuration: String {
        let totalSeconds = max(0, Int(recordingDuration.rounded(.down)))
        let mins = totalSeconds / 60
        let secs = totalSeconds % 60
        return String(format: "%02d:%02d", mins, secs)
    }

    var subStatusText: String {
        if isRecording {
            return "Đang lắng nghe (\(formattedDuration)) — Sóng rung theo giọng nói"
        }
        if isLoading {
            if slowWakeup {
                return "Server Hugging Face đang đánh thức & nạp model (~30–60s lần đầu)..."
            }
            return "Đang phân tích phổ âm học Wav2Vec2 + AASIST..."
        }
        if result != nil {
            return "Đã hoàn thành phân tích âm học AI"
        }
        return "Chạm nút logo để bắt đầu phân tích"
    }

    var actionPromptText: String {
        if isRecording {
            return "CHẠM LẠI ĐỂ DỪNG & PHÂN TÍCH"
        }
        if isLoading {
            return "ĐANG KẾT NỐI MÁY CHỦ AI..."
        }
        if result != nil {
            return "CHẠM LOGO ĐỂ GHI ÂM LẠI"
        }
        return "CHẠM ĐỂ BẮT ĐẦU GHI ÂM"
    }

    func wakeUpServer() {
        let baseURL = historyStore.apiBaseURL
        Task { [api] in
            await api.wakeUp(baseURL: baseURL)
        }
    }

    func toggleRecording() {
        guard !isBusy, !isLoading else { return }
        isBusy = true
        clearError()

        if !isRecording {
            Task {
                defer { isBusy = false }
                do {
                    result = nil
                    resultSourceName = nil
                    try await recorder.startRecording()
                    triggerImpactHaptic(.medium)
                } catch let err as VoiceDetectorError {
                    handleError(err)
                } catch {
                    handleError(.recorderFailed(error.localizedDescription))
                }
            }
        } else {
            defer { isBusy = false }
            guard let captured = recorder.stopRecording() else {
                handleError(.recorderFailed("Không lấy được file ghi âm từ thiết bị."))
                return
            }
            triggerImpactHaptic(.light)

            guard captured.duration >= 0.5 else {
                try? FileManager.default.removeItem(at: captured.url)
                handleError(.audioTooShort)
                return
            }

            let fileURL = captured.url
            let timestampLabel = Self.makeRecordingLabel()
            startAnalysis(
                fromFileURL: fileURL,
                displayName: timestampLabel,
                uploadFilename: "recording.wav",
                mimeType: "audio/wav",
                sourceKind: .microphone,
                deleteAfterRead: true
            )
        }
    }

    func handlePickedAudioFile(url: URL) {
        guard !isBusy, !isLoading, !isRecording else { return }
        clearError()

        let hasSecurityScope = url.startAccessingSecurityScopedResource()
        defer {
            if hasSecurityScope {
                url.stopAccessingSecurityScopedResource()
            }
        }

        do {
            let fileData = try Data(contentsOf: url)
            let originalName = url.lastPathComponent.isEmpty ? "audio.m4a" : url.lastPathComponent
            let mimeType = VoiceDetectorAPI.inferMimeType(forFilename: originalName)
            triggerImpactHaptic(.light)
            startAnalysis(
                data: fileData,
                displayName: originalName,
                uploadFilename: originalName,
                mimeType: mimeType,
                sourceKind: .file
            )
        } catch {
            handleError(.networkError("Không thể đọc file âm thanh đã chọn (\(error.localizedDescription))."))
        }
    }

    func cancelActiveAction() {
        if isRecording {
            recorder.cancelRecording()
            clearError()
            triggerImpactHaptic(.soft)
            return
        }

        if isLoading {
            activeUploadTask?.cancel()
            activeUploadTask = nil
            slowWakeupTask?.cancel()
            slowWakeupTask = nil
            isLoading = false
            slowWakeup = false
            clearError()
            triggerImpactHaptic(.soft)
        }
    }

    func selectHistoryItem(_ item: AnalysisHistoryItem) {
        clearError()
        result = item.result
        resultSourceName = item.sourceName
    }

    func openAppSettings() {
        guard let settingsURL = URL(string: UIApplication.openSettingsURLString) else { return }
        UIApplication.shared.open(settingsURL)
    }

    func testServerConnection(url: String) async -> Result<Int, Error> {
        do {
            let latencyMs = try await api.checkConnection(baseURL: url)
            return .success(latencyMs)
        } catch {
            return .failure(error)
        }
    }

    private func startAnalysis(
        fromFileURL fileURL: URL,
        displayName: String,
        uploadFilename: String,
        mimeType: String,
        sourceKind: AudioSourceKind,
        deleteAfterRead: Bool
    ) {
        let fileData: Data
        do {
            fileData = try Data(contentsOf: fileURL)
        } catch {
            if deleteAfterRead {
                try? FileManager.default.removeItem(at: fileURL)
            }
            handleError(.recorderFailed("Không đọc được file ghi âm vừa tạo."))
            return
        }
        if deleteAfterRead {
            try? FileManager.default.removeItem(at: fileURL)
        }
        startAnalysis(
            data: fileData,
            displayName: displayName,
            uploadFilename: uploadFilename,
            mimeType: mimeType,
            sourceKind: sourceKind
        )
    }

    private func startAnalysis(
        data: Data,
        displayName: String,
        uploadFilename: String,
        mimeType: String,
        sourceKind: AudioSourceKind
    ) {
        activeUploadTask?.cancel()
        slowWakeupTask?.cancel()

        let baseURL = historyStore.apiBaseURL
        isLoading = true
        slowWakeup = false
        result = nil
        resultSourceName = nil
        clearError()

        slowWakeupTask = Task { [weak self] in
            try? await Task.sleep(nanoseconds: 8_000_000_000)
            guard !Task.isCancelled else { return }
            self?.slowWakeup = true
        }

        activeUploadTask = Task { [weak self, api] in
            guard let self else { return }
            defer {
                self.slowWakeupTask?.cancel()
                self.slowWakeupTask = nil
                if !Task.isCancelled {
                    self.isLoading = false
                    self.slowWakeup = false
                }
            }

            do {
                let prediction = try await api.analyzeAudio(
                    fileData: data,
                    filename: uploadFilename,
                    mimeType: mimeType,
                    baseURL: baseURL
                )
                guard !Task.isCancelled else { return }

                self.result = prediction
                self.resultSourceName = displayName
                self.historyStore.append(
                    AnalysisHistoryItem(
                        sourceKind: sourceKind,
                        sourceName: displayName,
                        result: prediction
                    )
                )
                self.triggerResultHaptic(for: prediction.label)
            } catch is CancellationError {
                return
            } catch let err as VoiceDetectorError {
                guard !Task.isCancelled else { return }
                self.handleError(err)
            } catch {
                guard !Task.isCancelled else { return }
                self.handleError(.networkError(error.localizedDescription))
            }
        }
    }

    private func clearError() {
        errorMessage = nil
        isPermissionDeniedError = false
    }

    private func handleError(_ err: VoiceDetectorError) {
        errorMessage = err.errorDescription ?? "Đã xảy ra lỗi không xác định."
        isPermissionDeniedError = (err == .microphonePermissionDenied)
        UINotificationFeedbackGenerator().notificationOccurred(.error)
    }

    private func triggerImpactHaptic(_ style: UIImpactFeedbackGenerator.FeedbackStyle) {
        let generator = UIImpactFeedbackGenerator(style: style)
        generator.impactOccurred()
    }

    private func triggerResultHaptic(for label: VoiceLabel) {
        let generator = UINotificationFeedbackGenerator()
        switch label {
        case .real:
            generator.notificationOccurred(.success)
        case .ai:
            generator.notificationOccurred(.warning)
        case .uncertain:
            generator.notificationOccurred(.warning)
        }
    }

    private static func makeRecordingLabel() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "HH:mm:ss"
        return "Ghi âm \(formatter.string(from: Date()))"
    }
}
