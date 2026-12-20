import SwiftUI

struct SettingsSheetView: View {
    @ObservedObject var viewModel: DetectorViewModel
    @Environment(\.dismiss) private var dismiss

    @State private var draftURL: String = ""
    @State private var testing: Bool = false
    @State private var statusMessage: String?
    @State private var statusIsError: Bool = false

    var body: some View {
        NavigationStack {
            ZStack {
                AppTheme.background.ignoresSafeArea()

                Form {
                    Section {
                        TextField("https://...", text: $draftURL)
                            .keyboardType(.URL)
                            .textInputAutocapitalization(.never)
                            .autocorrectionDisabled()
                            .font(.system(size: 13.5, design: .monospaced))
                            .foregroundColor(.white)

                        Button {
                            Task { await runConnectionTest() }
                        } label: {
                            HStack {
                                if testing {
                                    ProgressView()
                                        .tint(AppTheme.cyanAccent)
                                        .padding(.trailing, 4)
                                } else {
                                    Image(systemName: "antenna.radiowaves.left.and.right")
                                        .foregroundColor(AppTheme.cyanAccent)
                                }
                                Text(testing ? "Đang kiểm tra kết nối..." : "Kiểm tra kết nối máy chủ")
                                    .foregroundColor(AppTheme.cyanAccent)
                            }
                        }
                        .disabled(testing)

                        Button("Khôi phục mặc định (Hugging Face Space)") {
                            draftURL = VoiceDetectorAPI.defaultBaseURL
                            viewModel.historyStore.resetBaseURL()
                            statusMessage = "Đã khôi phục địa chỉ Hugging Face Space mặc định."
                            statusIsError = false
                        }
                        .foregroundColor(AppTheme.subtitleGray)

                        if let statusMessage {
                            Text(statusMessage)
                                .font(.system(size: 12))
                                .foregroundColor(statusIsError ? AppTheme.aiColor : AppTheme.realColor)
                        }
                    } header: {
                        Text("Máy chủ AI (Gradio 5 / FastAPI)")
                    } footer: {
                        Text("Mặc định dùng Hugging Face Space ZeroGPU. Khi bảo vệ đồ án có thể đổi sang IP máy tính chạy FastAPI trong cùng mạng Wi-Fi (ví dụ http://192.168.1.10:8000).")
                    }
                    .listRowBackground(Color.white.opacity(0.06))

                    Section("Thông tin mô hình (v3)") {
                        infoRow("Kiến trúc", "Wav2Vec2-XLS-R + SA + AASIST + HEM")
                        infoRow("Hiệu chỉnh xác suất", "Platt Scaling (a=4.21, b=14.10)")
                        infoRow("Unseen Pooled EER", "5.26% (ROC-AUC 0.9899)")
                        infoRow("Định dạng thu âm", "WAV PCM 16 kHz Mono 16-bit")
                        infoRow("Phiên bản iOS App", "1.0.0")
                    }
                    .listRowBackground(Color.white.opacity(0.06))
                }
                .scrollContentBackground(.hidden)
            }
            .navigationTitle("Cài đặt")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Hủy") {
                        dismiss()
                    }
                    .foregroundColor(AppTheme.subtitleGray)
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Lưu") {
                        let cleaned = VoiceDetectorAPI.cleanBaseURL(draftURL)
                        if !cleaned.isEmpty {
                            viewModel.historyStore.apiBaseURL = cleaned
                            viewModel.wakeUpServer()
                        }
                        dismiss()
                    }
                    .fontWeight(.semibold)
                    .foregroundColor(AppTheme.cyanAccent)
                }
            }
            .onAppear {
                draftURL = viewModel.historyStore.apiBaseURL
            }
        }
        .preferredColorScheme(.dark)
    }

    private func infoRow(_ label: String, _ value: String) -> some View {
        HStack {
            Text(label)
                .font(.system(size: 13))
                .foregroundColor(AppTheme.subtitleGray)
            Spacer()
            Text(value)
                .font(.system(size: 12.5, weight: .medium))
                .foregroundColor(.white)
                .multilineTextAlignment(.trailing)
        }
    }

    private func runConnectionTest() async {
        let cleaned = VoiceDetectorAPI.cleanBaseURL(draftURL)
        guard !cleaned.isEmpty else {
            statusMessage = "Vui lòng nhập URL máy chủ."
            statusIsError = true
            return
        }
        testing = true
        statusMessage = nil
        let testResult = await viewModel.testServerConnection(url: cleaned)
        testing = false

        switch testResult {
        case .success(let latencyMs):
            viewModel.historyStore.apiBaseURL = cleaned
            statusMessage = "Kết nối thành công (\(latencyMs) ms)."
            statusIsError = false
        case .failure(let error):
            statusMessage = error.localizedDescription
            statusIsError = true
        }
    }
}
