import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var viewModel = DetectorViewModel()
    @State private var showFileImporter: Bool = false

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
        ZStack(alignment: .topLeading) {
            AppTheme.background
                .ignoresSafeArea()

            GeometryReader { geo in
                ScrollView(showsIndicators: false) {
                    VStack(spacing: 0) {
                        // Header tối giản giống hệt bản Android APK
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
                        }
                        .padding(.top, 52)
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

                        // Footer giống hệt bản Android APK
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
                                    .transition(.opacity)
                            }

                            if let result = viewModel.result {
                                ResultCardView(result: result)
                                    .padding(.bottom, 16)
                                    .transition(.opacity)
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

                            Text("Nói gần micro hoặc chọn file ghi âm để kiểm tra")
                                .font(.system(size: 11))
                                .foregroundColor(AppTheme.mutedGray)
                                .multilineTextAlignment(.center)
                                .padding(.top, 4)

                            Button {
                                showFileImporter = true
                            } label: {
                                Text("Chọn file âm thanh (.wav, .mp3, .m4a)")
                                    .font(.system(size: 13, weight: .semibold))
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
                    .padding(.bottom, 28)
                    .frame(maxWidth: .infinity, minHeight: geo.size.height)
                }
            }

            // Thanh trên cùng: CHỈ có nút Cancel giống hệt bản Android APK
            if viewModel.isRecording || viewModel.isLoading {
                Button {
                    viewModel.cancelActiveAction()
                } label: {
                    HStack(spacing: 7) {
                        Text("✕")
                            .font(.system(size: 13, weight: .heavy))
                        Text("Cancel")
                            .font(.system(size: 15, weight: .semibold))
                    }
                    .foregroundColor(.white)
                    .padding(.horizontal, 15)
                    .padding(.vertical, 8)
                    .background(Color.white.opacity(0.14))
                    .clipShape(Capsule())
                }
                .padding(.top, 10)
                .padding(.leading, 16)
                .zIndex(30)
                .transition(.opacity)
            }
        }
        .animation(.easeInOut(duration: 0.22), value: viewModel.result)
        .animation(.easeInOut(duration: 0.20), value: viewModel.errorMessage)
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
        .padding(.vertical, 10)
        .frame(maxWidth: .infinity)
        .background(Color(red: 244.0 / 255.0, green: 63.0 / 255.0, blue: 94.0 / 255.0).opacity(0.14))
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .stroke(Color(red: 244.0 / 255.0, green: 63.0 / 255.0, blue: 94.0 / 255.0).opacity(0.35), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
    }
}
