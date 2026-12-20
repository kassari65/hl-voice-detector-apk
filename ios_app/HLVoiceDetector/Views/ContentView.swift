import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var viewModel = DetectorViewModel()
    @State private var showFileImporter: Bool = false
    @State private var showHistorySheet: Bool = false
    @State private var showSettingsSheet: Bool = false

    private var allowedAudioTypes: [UTType] {
        var types: [UTType] = [.audio, .mpeg4Audio, .mp3, .wav]
        for ext in ["m4a", "ogg", "opus", "flac", "aac", "webm"] {
            if let t = UTType(filenameExtension: ext) {
                types.append(t)
            }
        }
        return types
    }

    var body: some View {
        ZStack {
            // Nền tối chuẩn Shazam Forensics + ánh sáng trung tâm dịu nhẹ
            AppTheme.background
                .ignoresSafeArea()

            RadialGradient(
                colors: [
                    (viewModel.isLoading ? AppTheme.cyanAccent : Color.white).opacity(
                        (viewModel.isRecording || viewModel.isLoading) ? 0.08 : 0.03
                    ),
                    .clear,
                ],
                center: .center,
                startRadius: 20,
                endRadius: 320
            )
            .ignoresSafeArea()
            .animation(.easeInOut(duration: 0.35), value: viewModel.isRecording)
            .animation(.easeInOut(duration: 0.35), value: viewModel.isLoading)

            GeometryReader { geo in
                ScrollView(showsIndicators: false) {
                    VStack(spacing: 0) {
                    // Thanh công cụ trên cùng: Cancel (trái) + Lịch sử & Cài đặt (phải)
                    topBar
                        .padding(.top, 8)
                        .padding(.bottom, 12)

                    // Header tiêu đề & trạng thái trực tiếp
                    VStack(spacing: 6) {
                        Text("Nhận Diện Giọng Người & AI")
                            .font(.system(size: 22, weight: .bold))
                            .tracking(-0.2)
                            .foregroundColor(.white)
                            .multilineTextAlignment(.center)

                        Text(viewModel.subStatusText)
                            .font(.system(size: 13))
                            .foregroundColor(AppTheme.subtitleGray)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 12)
                            .animation(.easeInOut(duration: 0.2), value: viewModel.subStatusText)
                    }
                    .zIndex(10)

                    Spacer(minLength: 16)

                    // Vùng trung tâm cố định tọa độ: 3 tầng đĩa Shazam + 2 vòng sóng + Nút HL
                    ShazamStageView(
                        isRecording: viewModel.isRecording,
                        isAnalyzing: viewModel.isLoading,
                        audioLevel: viewModel.audioLevel,
                        onTapButton: {
                            viewModel.toggleRecording()
                        }
                    )
                    .zIndex(1)

                    Spacer(minLength: 14)

                    // Footer: 3 vạch sóng Shazam (|||), Lỗi, Thẻ kết quả & Chọn file
                    VStack(spacing: 0) {
                        ShazamSoundBarsView(
                            isRecording: viewModel.isRecording,
                            isAnalyzing: viewModel.isLoading,
                            audioLevel: viewModel.audioLevel
                        )
                        .padding(.bottom, 10)

                        if let errorMessage = viewModel.errorMessage {
                            errorBanner(message: errorMessage)
                                .padding(.bottom, 14)
                                .transition(.opacity.combined(with: .move(edge: .top)))
                        }

                        if let result = viewModel.result {
                            ResultCardView(
                                result: result,
                                sourceName: viewModel.resultSourceName
                            )
                            .padding(.bottom, 16)
                            .transition(.opacity.combined(with: .scale(scale: 0.97)))
                        }

                        Text(viewModel.actionPromptText)
                            .font(.system(size: 13, weight: .bold))
                            .tracking(1.4)
                            .foregroundColor(
                                (viewModel.isRecording || viewModel.isLoading)
                                    ? AppTheme.cyanAccent
                                    : Color(red: 209.0 / 255.0, green: 213.0 / 255.0, blue: 219.0 / 255.0)
                            )
                            .multilineTextAlignment(.center)

                        Text(
                            viewModel.isRecording
                                ? "Khuyên nói rõ 3–6 giây rồi chạm lại vào logo"
                                : "Nói gần micro hoặc chọn file ghi âm để kiểm tra"
                        )
                        .font(.system(size: 11.5))
                        .foregroundColor(AppTheme.mutedGray)
                        .multilineTextAlignment(.center)
                        .padding(.top, 5)

                        Button {
                            showFileImporter = true
                        } label: {
                            HStack(spacing: 8) {
                                Image(systemName: "waveform.badge.plus")
                                    .font(.system(size: 14, weight: .semibold))
                                Text("Chọn file âm thanh (.wav, .mp3, .m4a)")
                                    .font(.system(size: 13, weight: .semibold))
                            }
                            .foregroundColor(Color(red: 229.0 / 255.0, green: 231.0 / 255.0, blue: 235.0 / 255.0))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 13)
                            .padding(.horizontal, 18)
                            .background(Color.white.opacity(0.07))
                            .overlay(
                                RoundedRectangle(cornerRadius: 14, style: .continuous)
                                    .stroke(Color.white.opacity(0.16), lineWidth: 1)
                            )
                            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                        }
                        .disabled(viewModel.isLoading || viewModel.isRecording)
                        .opacity((viewModel.isLoading || viewModel.isRecording) ? 0.45 : 1.0)
                        .padding(.top, 16)
                    }
                    .frame(maxWidth: 380)
                    .zIndex(10)
                }
                    .padding(.horizontal, 20)
                    .padding(.bottom, 24)
                    .frame(maxWidth: .infinity, minHeight: geo.size.height)
                }
            }
        }
        .animation(.easeInOut(duration: 0.25), value: viewModel.result)
        .animation(.easeInOut(duration: 0.22), value: viewModel.errorMessage)
        .onAppear {
            viewModel.wakeUpServer()
        }
        .fileImporter(
            isPresented: $showFileImporter,
            allowedContentTypes: allowedAudioTypes
        ) { pickResult in
            switch pickResult {
            case .success(let selectedURL):
                viewModel.handlePickedAudioFile(url: selectedURL)
            case .failure:
                break
            }
        }
        .sheet(isPresented: $showHistorySheet) {
            HistorySheetView(historyStore: viewModel.historyStore) { selected in
                viewModel.selectHistoryItem(selected)
            }
        }
        .sheet(isPresented: $showSettingsSheet) {
            SettingsSheetView(viewModel: viewModel)
        }
    }

    private var topBar: some View {
        HStack {
            if viewModel.isRecording || viewModel.isLoading {
                Button {
                    viewModel.cancelActiveAction()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "xmark")
                            .font(.system(size: 12, weight: .bold))
                        Text("Cancel")
                            .font(.system(size: 14.5, weight: .semibold))
                    }
                    .foregroundColor(.white)
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .background(Color.white.opacity(0.14))
                    .clipShape(Capsule())
                }
                .transition(.opacity.combined(with: .scale(scale: 0.92)))
            }

            Spacer()

            HStack(spacing: 10) {
                Button {
                    showHistorySheet = true
                } label: {
                    ZStack(alignment: .topTrailing) {
                        Image(systemName: "clock.arrow.circlepath")
                            .font(.system(size: 16, weight: .medium))
                            .foregroundColor(.white.opacity(0.85))
                            .frame(width: 36, height: 36)
                            .background(Color.white.opacity(0.09))
                            .clipShape(Circle())

                        if !viewModel.historyStore.items.isEmpty {
                            Circle()
                                .fill(AppTheme.cyanAccent)
                                .frame(width: 8, height: 8)
                                .offset(x: 1, y: -1)
                        }
                    }
                }
                .accessibilityLabel("Lịch sử phân tích")

                Button {
                    showSettingsSheet = true
                } label: {
                    Image(systemName: "gearshape")
                        .font(.system(size: 16, weight: .medium))
                        .foregroundColor(.white.opacity(0.85))
                        .frame(width: 36, height: 36)
                        .background(Color.white.opacity(0.09))
                        .clipShape(Circle())
                }
                .accessibilityLabel("Cài đặt máy chủ")
            }
        }
        .frame(height: 40)
    }

    private func errorBanner(message: String) -> some View {
        VStack(spacing: 10) {
            Text(message)
                .font(.system(size: 13))
                .foregroundColor(Color(red: 253.0 / 255.0, green: 164.0 / 255.0, blue: 175.0 / 255.0))
                .multilineTextAlignment(.center)
                .lineSpacing(3)

            if viewModel.isPermissionDeniedError {
                Button("Mở Cài đặt iPhone") {
                    viewModel.openAppSettings()
                }
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundColor(.white)
                .padding(.horizontal, 14)
                .padding(.vertical, 7)
                .background(Color(red: 244.0 / 255.0, green: 63.0 / 255.0, blue: 94.0 / 255.0).opacity(0.4))
                .clipShape(Capsule())
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 11)
        .frame(maxWidth: .infinity)
        .background(Color(red: 244.0 / 255.0, green: 63.0 / 255.0, blue: 94.0 / 255.0).opacity(0.14))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(Color(red: 244.0 / 255.0, green: 63.0 / 255.0, blue: 94.0 / 255.0).opacity(0.35), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
}
