import Foundation

@main
struct RunLogicTests {
    static func assertEqual<T: Equatable>(_ actual: T, _ expected: T, _ label: String) {
        if actual != expected {
            fputs("FAIL [\(label)]: expected \(expected), got \(actual)\n", stderr)
            exit(1)
        }
    }

    static func assertTrue(_ cond: Bool, _ label: String) {
        if !cond {
            fputs("FAIL [\(label)]: condition was false\n", stderr)
            exit(1)
        }
    }

    static func main() {
        // 1. Normalize labels
        assertEqual(VoiceLabel.normalize("ai"), .ai, "normalize ai")
        assertEqual(VoiceLabel.normalize("AI_Deepfake"), .ai, "normalize ai_deepfake")
        assertEqual(VoiceLabel.normalize("human_real"), .real, "normalize human_real")
        assertEqual(VoiceLabel.normalize("real"), .real, "normalize real")
        assertEqual(VoiceLabel.normalize("uncertain"), .uncertain, "normalize uncertain")
        assertEqual(VoiceLabel.normalize(nil), .uncertain, "normalize nil")

        // 2. Filename sanitizer & MIME inference
        assertEqual(
            VoiceDetectorAPI.sanitizeAudioFilename(filename: "Ghi âm tiếng Việt (1).m4a", mimeType: "audio/mp4"),
            "Ghi_m_ti_ng_Vi_t_1.m4a",
            "sanitize Vietnamese filename"
        )
        assertEqual(
            VoiceDetectorAPI.sanitizeAudioFilename(filename: "recording.wav", mimeType: "audio/wav"),
            "recording.wav",
            "sanitize recording.wav"
        )
        assertEqual(
            VoiceDetectorAPI.sanitizeAudioFilename(filename: "???", mimeType: "audio/mpeg"),
            "audio.mp3",
            "fallback stem and mp3 ext"
        )
        assertEqual(VoiceDetectorAPI.inferMimeType(forFilename: "test.wav"), "audio/wav", "mime wav")
        assertEqual(VoiceDetectorAPI.inferMimeType(forFilename: "test.m4a"), "audio/mp4", "mime m4a")

        // 3. Gradio 5 SSE parsing (exact format returned by backend/app.py)
        let sampleSSE = """
        event: generating
        data: null

        event: complete
        data: [{"label":"ai","prob_ai":0.9721,"prob_real":0.0279,"raw_prob_ai":0.84123,"duration_sec":4.25,"num_windows":2,"inference_ms":412,"model_name":"Wav2Vec2-XLS-R + SA + AASIST + HEM","explanation":"Phát hiện đặc trưng tổng hợp nơ-ron."},"### 🔴 PHÁT HIỆN: GIỌNG AI"]

        """
        do {
            let parsed = try VoiceDetectorAPI.parseGradioSSE(sampleSSE)
            assertEqual(parsed.label, .ai, "SSE label")
            assertTrue(abs(parsed.probAi - 0.9721) < 1e-6, "SSE probAi")
            assertTrue(abs(parsed.probReal - 0.0279) < 1e-6, "SSE probReal")
            assertEqual(parsed.numWindows, 2, "SSE numWindows")
            assertEqual(parsed.inferenceMs, 412, "SSE inferenceMs")
            assertEqual(parsed.modelName, "Wav2Vec2-XLS-R + SA + AASIST + HEM", "SSE modelName")
        } catch {
            fputs("FAIL [parseGradioSSE valid]: \(error)\n", stderr)
            exit(1)
        }

        // 4. ZeroGPU quota error detection
        let quotaSSE = """
        event: error
        data: {"message":"ZeroGPU quota exceeded for this IP"}

        """
        do {
            _ = try VoiceDetectorAPI.parseGradioSSE(quotaSSE)
            fputs("FAIL [quotaSSE]: expected error to be thrown\n", stderr)
            exit(1)
        } catch let err as VoiceDetectorError {
            assertEqual(err, .zeroGPUQuotaExceeded, "SSE quota error mapping")
        } catch {
            fputs("FAIL [quotaSSE]: unexpected error type \(error)\n", stderr)
            exit(1)
        }

        // 4b. Gradio 5 {"error": "..."} payload parsing
        let gradioErrSSE = """
        event: error
        data: {"error": "Âm thanh hầu như im lặng (không thu được tiếng nói).", "duration": 10, "visible": true, "title": "Error"}

        """
        do {
            _ = try VoiceDetectorAPI.parseGradioSSE(gradioErrSSE)
            fputs("FAIL [gradioErrSSE]: expected error to be thrown\n", stderr)
            exit(1)
        } catch let err as VoiceDetectorError {
            assertEqual(
                err,
                .serverError("Âm thanh hầu như im lặng (không thu được tiếng nói)."),
                "SSE Gradio 5 error field extraction"
            )
        } catch {
            fputs("FAIL [gradioErrSSE]: unexpected error type \(error)\n", stderr)
            exit(1)
        }

        // 5. Multipart body construction
        let payload = Data([0x52, 0x49, 0x46, 0x46])
        let body = VoiceDetectorAPI.buildMultipartBody(
            fieldName: "files",
            filename: "recording.wav",
            mimeType: "audio/wav",
            fileData: payload,
            boundary: "TESTBOUNDARY"
        )
        let bodyStr = String(data: body, encoding: .utf8) ?? ""
        assertTrue(bodyStr.contains("--TESTBOUNDARY\r\n"), "multipart opening boundary")
        assertTrue(bodyStr.contains("name=\"files\"; filename=\"recording.wav\""), "multipart disposition")
        assertTrue(bodyStr.contains("Content-Type: audio/wav"), "multipart content type")
        assertTrue(bodyStr.contains("RIFF"), "multipart payload bytes")
        assertTrue(bodyStr.contains("--TESTBOUNDARY--\r\n"), "multipart closing boundary")

        print("ALL iOS LOGIC TESTS PASSED (5/5)")
    }
}
