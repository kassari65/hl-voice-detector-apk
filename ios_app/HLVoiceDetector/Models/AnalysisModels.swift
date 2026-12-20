import Foundation

public enum VoiceLabel: String, Codable, Sendable, CaseIterable {
    case ai
    case real
    case uncertain

    public static func normalize(_ raw: String?) -> VoiceLabel {
        let key = (raw ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        switch key {
        case "ai", "ai_deepfake", "fake", "spoof":
            return .ai
        case "real", "human_real", "human", "bonafide":
            return .real
        default:
            return .uncertain
        }
    }

    public var badgeText: String {
        switch self {
        case .ai:
            return "PHÁT HIỆN: GIỌNG AI (DEEPFAKE)"
        case .real:
            return "XÁC THỰC: GIỌNG NGƯỜI THẬT (REAL)"
        case .uncertain:
            return "CẢNH BÁO: KHÔNG CHẮC CHẮN"
        }
    }

    public var shortTitle: String {
        switch self {
        case .ai:
            return "Giọng AI"
        case .real:
            return "Người thật"
        case .uncertain:
            return "Không chắc chắn"
        }
    }

    public var defaultDescription: String {
        switch self {
        case .ai:
            return "Phát hiện dấu vết tổng hợp nơ-ron / vocoder trong tín hiệu giọng nói."
        case .real:
            return "Đặc trưng phổ âm học tự nhiên, không ghi nhận bất thường tổng hợp AI."
        case .uncertain:
            return "Âm thanh quá ngắn, nhiều tạp âm hoặc nằm sát ngưỡng phân loại. Hãy thử thu lại rõ hơn."
        }
    }
}

public struct PredictionResult: Codable, Equatable, Sendable {
    public let label: VoiceLabel
    public let probAi: Double
    public let probReal: Double
    public let rawProbAi: Double?
    public let durationSec: Double?
    public let numWindows: Int?
    public let inferenceMs: Int?
    public let modelName: String
    public let explanation: String

    public var confidencePercent: Double {
        switch label {
        case .real:
            return probReal * 100.0
        case .ai:
            return probAi * 100.0
        case .uncertain:
            return max(probAi, probReal) * 100.0
        }
    }

    public init(
        label: VoiceLabel,
        probAi: Double,
        probReal: Double,
        rawProbAi: Double? = nil,
        durationSec: Double? = nil,
        numWindows: Int? = nil,
        inferenceMs: Int? = nil,
        modelName: String = "Wav2Vec2-XLS-R + SA + AASIST + HEM",
        explanation: String? = nil
    ) {
        let clampedAi = min(1.0, max(0.0, probAi))
        let clampedReal = min(1.0, max(0.0, probReal))
        self.label = label
        self.probAi = clampedAi
        self.probReal = clampedReal
        self.rawProbAi = rawProbAi
        self.durationSec = durationSec
        self.numWindows = numWindows
        self.inferenceMs = inferenceMs
        self.modelName = modelName.isEmpty ? "Wav2Vec2-XLS-R + SA + AASIST + HEM" : modelName
        self.explanation = (explanation?.isEmpty == false) ? explanation! : label.defaultDescription
    }

    public static func from(dictionary dict: [String: Any]) -> PredictionResult? {
        guard dict["label"] != nil || dict["prob_ai"] != nil || dict["prob_real"] != nil else {
            return nil
        }

        let rawLabel = dict["label"] as? String
        let normalized = VoiceLabel.normalize(rawLabel)

        let parsedAi = numericDouble(dict["prob_ai"])
        let parsedReal = numericDouble(dict["prob_real"])

        let probAi: Double
        let probReal: Double
        if let ai = parsedAi, let real = parsedReal {
            probAi = min(1.0, max(0.0, ai))
            probReal = min(1.0, max(0.0, real))
        } else if let ai = parsedAi {
            probAi = min(1.0, max(0.0, ai))
            probReal = 1.0 - probAi
        } else if let real = parsedReal {
            probReal = min(1.0, max(0.0, real))
            probAi = 1.0 - probReal
        } else {
            probAi = 0.5
            probReal = 0.5
        }

        let rawProb = numericDouble(dict["raw_prob_ai"])
        let duration = numericDouble(dict["duration_sec"])
        let windows = numericInt(dict["num_windows"])
        let inferMs = numericInt(dict["inference_ms"])
        let model = (dict["model_name"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        let explanation = (dict["explanation"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)

        return PredictionResult(
            label: normalized,
            probAi: probAi,
            probReal: probReal,
            rawProbAi: rawProb,
            durationSec: duration,
            numWindows: windows,
            inferenceMs: inferMs,
            modelName: (model?.isEmpty == false) ? model! : "Wav2Vec2-XLS-R + SA + AASIST + HEM",
            explanation: explanation
        )
    }

    private static func numericDouble(_ value: Any?) -> Double? {
        if let d = value as? Double { return d }
        if let i = value as? Int { return Double(i) }
        if let n = value as? NSNumber { return n.doubleValue }
        if let s = value as? String { return Double(s) }
        return nil
    }

    private static func numericInt(_ value: Any?) -> Int? {
        if let i = value as? Int { return i }
        if let d = value as? Double { return Int(d.rounded()) }
        if let n = value as? NSNumber { return n.intValue }
        if let s = value as? String { return Int(s) }
        return nil
    }
}

public enum AudioSourceKind: String, Codable, Sendable {
    case microphone
    case file

    public var label: String {
        switch self {
        case .microphone: return "Ghi âm trực tiếp"
        case .file: return "File âm thanh"
        }
    }
}

public struct AnalysisHistoryItem: Codable, Identifiable, Equatable, Sendable {
    public let id: UUID
    public let createdAt: Date
    public let sourceKind: AudioSourceKind
    public let sourceName: String
    public let result: PredictionResult

    public init(
        id: UUID = UUID(),
        createdAt: Date = Date(),
        sourceKind: AudioSourceKind,
        sourceName: String,
        result: PredictionResult
    ) {
        self.id = id
        self.createdAt = createdAt
        self.sourceKind = sourceKind
        self.sourceName = sourceName
        self.result = result
    }
}

public enum VoiceDetectorError: LocalizedError, Equatable {
    case invalidURL
    case emptyAudio
    case audioTooShort
    case microphonePermissionDenied
    case recorderFailed(String)
    case uploadFailed(Int, String?)
    case serverError(String)
    case zeroGPUQuotaExceeded
    case invalidResponse(String)
    case networkError(String)

    public var errorDescription: String? {
        switch self {
        case .invalidURL:
            return "Địa chỉ máy chủ API không hợp lệ. Vào Cài đặt để kiểm tra lại URL."
        case .emptyAudio:
            return "File âm thanh bị rỗng (0 bytes). Hãy thử thu âm hoặc chọn file khác."
        case .audioTooShort:
            return "Đoạn ghi âm quá ngắn (< 0.5 giây). Hãy nói rõ tối thiểu 2–4 giây để phân tích chính xác."
        case .microphonePermissionDenied:
            return "Cần cấp quyền Micro trong Cài đặt iPhone để thu âm giọng nói."
        case .recorderFailed(let detail):
            return "Không thể ghi âm trên thiết bị: \(detail)"
        case .uploadFailed(let code, let detail):
            if let detail, !detail.isEmpty {
                return "Lỗi upload file lên Space (HTTP \(code)): \(detail)"
            }
            return "Lỗi upload file lên Space (HTTP \(code))."
        case .serverError(let message):
            return message
        case .zeroGPUQuotaExceeded:
            return "ZeroGPU tạm hết lượt GPU miễn phí cho IP hiện tại. Hãy thử lại sau ít phút hoặc đổi Wi-Fi/4G."
        case .invalidResponse(let detail):
            return detail
        case .networkError(let detail):
            return detail
        }
    }
}
