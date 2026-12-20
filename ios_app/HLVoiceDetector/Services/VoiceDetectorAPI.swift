import Foundation

public struct VoiceDetectorAPI: Sendable {
    public static let defaultBaseURL = "https://uwscarlett-hl-voice-detector.hf.space"

    private let session: URLSession

    public init(session: URLSession? = nil) {
        if let session {
            self.session = session
        } else {
            let cfg = URLSessionConfiguration.default
            cfg.timeoutIntervalForRequest = 180
            cfg.timeoutIntervalForResource = 240
            cfg.waitsForConnectivity = true
            self.session = URLSession(configuration: cfg)
        }
    }

    public static func cleanBaseURL(_ raw: String) -> String {
        var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasSuffix("/") {
            trimmed.removeLast()
        }
        return trimmed
    }

    public static func inferAudioExtension(filename: String?, mimeType: String?) -> String {
        if let name = filename?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty {
            let ext = (name as NSString).pathExtension.lowercased()
            if (2...5).contains(ext.count), ext.allSatisfy({ $0.isLetter || $0.isNumber }) {
                return ext
            }
        }
        let mime = (mimeType ?? "").lowercased()
        if mime.contains("wav") { return "wav" }
        if mime.contains("mpeg") || mime.contains("mp3") { return "mp3" }
        if mime.contains("ogg") || mime.contains("opus") { return "ogg" }
        if mime.contains("flac") { return "flac" }
        if mime.contains("aac") { return "aac" }
        if mime.contains("webm") { return "webm" }
        return "m4a"
    }

    public static func sanitizeAudioFilename(filename: String?, mimeType: String?) -> String {
        let ext = inferAudioExtension(filename: filename, mimeType: mimeType)
        let rawName = (filename ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let baseName = (rawName as NSString).deletingPathExtension

        var cleaned = ""
        var prevUnderscore = false
        for scalar in baseName.unicodeScalars {
            let isAllowed = (scalar.value >= 48 && scalar.value <= 57) // 0-9
                || (scalar.value >= 65 && scalar.value <= 90)          // A-Z
                || (scalar.value >= 97 && scalar.value <= 122)         // a-z
                || scalar == "_" || scalar == "-"
            if isAllowed {
                cleaned.unicodeScalars.append(scalar)
                prevUnderscore = false
            } else if !prevUnderscore {
                cleaned.append("_")
                prevUnderscore = true
            }
        }
        let trimmedStem = cleaned.trimmingCharacters(in: CharacterSet(charactersIn: "_"))
        let stem = trimmedStem.isEmpty ? "audio" : String(trimmedStem.prefix(48))
        return "\(stem).\(ext)"
    }

    public static func inferMimeType(forFilename filename: String, fallback: String? = nil) -> String {
        if let fallback, !fallback.isEmpty {
            return fallback
        }
        let ext = (filename as NSString).pathExtension.lowercased()
        switch ext {
        case "wav": return "audio/wav"
        case "mp3": return "audio/mpeg"
        case "m4a", "mp4": return "audio/mp4"
        case "ogg", "opus": return "audio/ogg"
        case "flac": return "audio/flac"
        case "aac": return "audio/aac"
        case "webm": return "audio/webm"
        default: return "audio/mp4"
        }
    }

    public static func buildMultipartBody(
        fieldName: String,
        filename: String,
        mimeType: String,
        fileData: Data,
        boundary: String
    ) -> Data {
        var body = Data()
        body.append(Data("--\(boundary)\r\n".utf8))
        body.append(Data("Content-Disposition: form-data; name=\"\(fieldName)\"; filename=\"\(filename)\"\r\n".utf8))
        body.append(Data("Content-Type: \(mimeType)\r\n\r\n".utf8))
        body.append(fileData)
        body.append(Data("\r\n--\(boundary)--\r\n".utf8))
        return body
    }

    public static func parseGradioSSE(_ sseText: String) throws -> PredictionResult {
        let normalizedText = sseText.replacingOccurrences(of: "\r\n", with: "\n")
        let blocks = normalizedText.components(separatedBy: "\n\n")

        var completePayload: Any?
        var errorMessage: String?

        for block in blocks {
            let trimmedBlock = block.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmedBlock.isEmpty { continue }

            var eventName = ""
            var dataLines: [String] = []

            for line in trimmedBlock.components(separatedBy: "\n") {
                if line.hasPrefix("event:") {
                    eventName = String(line.dropFirst(6)).trimmingCharacters(in: .whitespaces)
                } else if line.hasPrefix("data:") {
                    dataLines.append(String(line.dropFirst(5)).trimmingCharacters(in: .whitespaces))
                }
            }

            let dataStr = dataLines.joined(separator: "\n")
            if eventName == "complete", !dataStr.isEmpty {
                if let jsonData = dataStr.data(using: .utf8),
                   let parsed = try? JSONSerialization.jsonObject(with: jsonData) {
                    completePayload = parsed
                }
            } else if eventName == "error" {
                if !dataStr.isEmpty && dataStr != "null" {
                    if let jsonData = dataStr.data(using: .utf8),
                       let obj = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any] {
                        let msg = (obj["error"] as? String)
                            ?? (obj["message"] as? String)
                            ?? (obj["detail"] as? String)
                            ?? (obj["title"] as? String)
                        errorMessage = msg ?? dataStr
                    } else {
                        errorMessage = dataStr
                    }
                } else {
                    errorMessage = "Server trả về lỗi khi phân tích âm thanh."
                }
            }
        }

        if let errorMessage {
            let lower = errorMessage.lowercased()
            if lower.contains("quota") || lower.contains("zerogpu") {
                throw VoiceDetectorError.zeroGPUQuotaExceeded
            }
            throw VoiceDetectorError.serverError(errorMessage)
        }

        guard let completePayload else {
            throw VoiceDetectorError.invalidResponse(
                "Không nhận được kết quả từ Gradio Space (có thể server đang ngủ, hãy thử bấm lại)."
            )
        }

        return try extractPrediction(from: completePayload)
    }

    public static func extractPrediction(from jsonObject: Any) throws -> PredictionResult {
        if let arr = jsonObject as? [Any] {
            for element in arr {
                if let dict = element as? [String: Any],
                   let result = PredictionResult.from(dictionary: dict) {
                    return result
                }
            }
        }
        if let dict = jsonObject as? [String: Any],
           let result = PredictionResult.from(dictionary: dict) {
            return result
        }
        throw VoiceDetectorError.invalidResponse("Dữ liệu kết quả từ máy chủ không đúng định dạng.")
    }

    public func wakeUp(baseURL: String) async {
        let clean = Self.cleanBaseURL(baseURL)
        guard let url = URL(string: "\(clean)/gradio_api/info") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 15
        _ = try? await session.data(for: req)
    }

    public func checkConnection(baseURL: String) async throws -> Int {
        let clean = Self.cleanBaseURL(baseURL)
        guard let url = URL(string: "\(clean)/gradio_api/info") else {
            throw VoiceDetectorError.invalidURL
        }
        var req = URLRequest(url: url)
        req.timeoutInterval = 20

        let start = Date()
        let (_, response) = try await session.data(for: req)
        let elapsedMs = Int(Date().timeIntervalSince(start) * 1000)

        guard let http = response as? HTTPURLResponse else {
            throw VoiceDetectorError.invalidResponse("Không nhận được phản hồi HTTP hợp lệ.")
        }
        if (200...299).contains(http.statusCode) {
            return elapsedMs
        }
        // Fallback check for local FastAPI server (/health or /)
        if http.statusCode == 404, let rootUrl = URL(string: clean) {
            var rootReq = URLRequest(url: rootUrl)
            rootReq.timeoutInterval = 15
            let (_, rootResp) = try await session.data(for: rootReq)
            if let rootHttp = rootResp as? HTTPURLResponse, (200...499).contains(rootHttp.statusCode) {
                return Int(Date().timeIntervalSince(start) * 1000)
            }
        }
        throw VoiceDetectorError.serverError("Máy chủ phản hồi mã HTTP \(http.statusCode).")
    }

    public func analyzeAudio(
        fileData: Data,
        filename: String,
        mimeType: String? = nil,
        baseURL: String
    ) async throws -> PredictionResult {
        guard !fileData.isEmpty else {
            throw VoiceDetectorError.emptyAudio
        }
        let clean = Self.cleanBaseURL(baseURL)
        guard !clean.isEmpty, URL(string: clean) != nil else {
            throw VoiceDetectorError.invalidURL
        }

        let safeName = Self.sanitizeAudioFilename(filename: filename, mimeType: mimeType)
        let safeMime = Self.inferMimeType(forFilename: safeName, fallback: mimeType)

        try Task.checkCancellation()

        // Ưu tiên Gradio 5 API (Hugging Face Space ZeroGPU), tự động dự phòng FastAPI /predict nếu server local
        if let gradioResult = try await uploadViaGradio(
            cleanBaseURL: clean,
            fileData: fileData,
            filename: safeName,
            mimeType: safeMime
        ) {
            return gradioResult
        }

        try Task.checkCancellation()
        return try await uploadViaFastAPI(
            cleanBaseURL: clean,
            fileData: fileData,
            filename: safeName,
            mimeType: safeMime
        )
    }

    private func uploadViaGradio(
        cleanBaseURL: String,
        fileData: Data,
        filename: String,
        mimeType: String
    ) async throws -> PredictionResult? {
        guard let uploadURL = URL(string: "\(cleanBaseURL)/gradio_api/upload") else {
            throw VoiceDetectorError.invalidURL
        }

        let boundary = "HLVoiceBoundary-\(UUID().uuidString)"
        var uploadReq = URLRequest(url: uploadURL)
        uploadReq.httpMethod = "POST"
        uploadReq.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        uploadReq.httpBody = Self.buildMultipartBody(
            fieldName: "files",
            filename: filename,
            mimeType: mimeType,
            fileData: fileData,
            boundary: boundary
        )

        let (upData, upResp) = try await performRequest(uploadReq)
        if upResp.statusCode == 404 {
            return nil // Không phải Gradio -> rơi xuống FastAPI /predict
        }
        guard (200...299).contains(upResp.statusCode) else {
            let bodyText = String(data: upData, encoding: .utf8)?.prefix(140)
            throw VoiceDetectorError.uploadFailed(upResp.statusCode, bodyText.map(String.init))
        }

        let serverPath: String
        if let arr = try? JSONSerialization.jsonObject(with: upData) as? [Any],
           let first = arr.first as? String, !first.isEmpty {
            serverPath = first
        } else {
            throw VoiceDetectorError.invalidResponse("Space không trả về đường dẫn file sau khi upload.")
        }

        try Task.checkCancellation()

        // Bước 2: Gọi /gradio_api/call/predict
        guard let callURL = URL(string: "\(cleanBaseURL)/gradio_api/call/predict") else {
            throw VoiceDetectorError.invalidURL
        }
        let callPayload: [String: Any] = [
            "data": [
                [
                    "path": serverPath,
                    "orig_name": filename,
                    "mime_type": mimeType,
                    "meta": ["_type": "gradio.FileData"],
                ]
            ]
        ]

        var callReq = URLRequest(url: callURL)
        callReq.httpMethod = "POST"
        callReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        callReq.httpBody = try JSONSerialization.data(withJSONObject: callPayload)

        let (callData, callResp) = try await performRequest(callReq)
        guard (200...299).contains(callResp.statusCode) else {
            throw VoiceDetectorError.serverError("Không gọi được API phân tích (HTTP \(callResp.statusCode)).")
        }

        guard let callObj = try? JSONSerialization.jsonObject(with: callData) as? [String: Any],
              let eventId = callObj["event_id"] as? String,
              !eventId.isEmpty else {
            throw VoiceDetectorError.invalidResponse("Không nhận được mã tác vụ (event_id) từ Space.")
        }

        try Task.checkCancellation()

        // Bước 3: Đọc kết quả SSE từ /gradio_api/call/predict/{event_id}
        guard let sseURL = URL(string: "\(cleanBaseURL)/gradio_api/call/predict/\(eventId)") else {
            throw VoiceDetectorError.invalidURL
        }
        var sseReq = URLRequest(url: sseURL)
        sseReq.httpMethod = "GET"
        sseReq.setValue("text/event-stream", forHTTPHeaderField: "Accept")

        let (sseData, sseResp) = try await performRequest(sseReq)
        guard (200...299).contains(sseResp.statusCode) else {
            throw VoiceDetectorError.serverError("Lỗi nhận kết quả từ Space (HTTP \(sseResp.statusCode)).")
        }

        let sseText = String(data: sseData, encoding: .utf8) ?? ""
        return try Self.parseGradioSSE(sseText)
    }

    private func uploadViaFastAPI(
        cleanBaseURL: String,
        fileData: Data,
        filename: String,
        mimeType: String
    ) async throws -> PredictionResult {
        guard let predictURL = URL(string: "\(cleanBaseURL)/predict") else {
            throw VoiceDetectorError.invalidURL
        }

        let boundary = "HLVoiceFastAPI-\(UUID().uuidString)"
        var req = URLRequest(url: predictURL)
        req.httpMethod = "POST"
        req.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")
        req.httpBody = Self.buildMultipartBody(
            fieldName: "file",
            filename: filename,
            mimeType: mimeType,
            fileData: fileData,
            boundary: boundary
        )

        let (data, resp) = try await performRequest(req)
        guard (200...299).contains(resp.statusCode) else {
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let detail = obj["detail"] as? String {
                throw VoiceDetectorError.serverError(detail)
            }
            let raw = String(data: data, encoding: .utf8)?.prefix(140) ?? ""
            throw VoiceDetectorError.serverError("Server trả về lỗi \(resp.statusCode)\(raw.isEmpty ? "" : ": \(raw)")")
        }

        let jsonObj = try JSONSerialization.jsonObject(with: data)
        return try Self.extractPrediction(from: jsonObj)
    }

    private func performRequest(_ request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw VoiceDetectorError.invalidResponse("Phản hồi mạng không hợp lệ.")
            }
            return (data, http)
        } catch is CancellationError {
            throw CancellationError()
        } catch let urlError as URLError {
            if urlError.code == .cancelled {
                throw CancellationError()
            }
            if urlError.code == .notConnectedToInternet {
                throw VoiceDetectorError.networkError("Không có kết nối Internet. Hãy kiểm tra Wi-Fi hoặc 4G.")
            }
            if urlError.code == .timedOut {
                throw VoiceDetectorError.networkError("Quá thời gian chờ máy chủ Hugging Face. Hãy thử lại.")
            }
            throw VoiceDetectorError.networkError("Không kết nối được tới máy chủ AI: \(urlError.localizedDescription)")
        } catch let err as VoiceDetectorError {
            throw err
        } catch {
            throw VoiceDetectorError.networkError(error.localizedDescription)
        }
    }
}
