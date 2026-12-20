import SwiftUI

enum AppTheme {
    static let background = Color(red: 1.0 / 255.0, green: 15.0 / 255.0, blue: 18.0 / 255.0)
    static let launchDark = Color(red: 0.0 / 255.0, green: 13.0 / 255.0, blue: 19.0 / 255.0)
    static let buttonFill = Color(red: 51.0 / 255.0, green: 60.0 / 255.0, blue: 67.0 / 255.0)
    static let cyanAccent = Color(red: 34.0 / 255.0, green: 211.0 / 255.0, blue: 238.0 / 255.0)
    static let subtitleGray = Color(red: 156.0 / 255.0, green: 163.0 / 255.0, blue: 175.0 / 255.0)
    static let mutedGray = Color(red: 107.0 / 255.0, green: 114.0 / 255.0, blue: 128.0 / 255.0)

    static let aiColor = Color(red: 251.0 / 255.0, green: 113.0 / 255.0, blue: 133.0 / 255.0)
    static let aiBadgeBg = Color(red: 244.0 / 255.0, green: 63.0 / 255.0, blue: 94.0 / 255.0).opacity(0.18)
    static let aiBadgeBorder = Color(red: 244.0 / 255.0, green: 63.0 / 255.0, blue: 94.0 / 255.0).opacity(0.38)

    static let realColor = Color(red: 52.0 / 255.0, green: 211.0 / 255.0, blue: 153.0 / 255.0)
    static let realBadgeBg = Color(red: 16.0 / 255.0, green: 185.0 / 255.0, blue: 129.0 / 255.0).opacity(0.18)
    static let realBadgeBorder = Color(red: 16.0 / 255.0, green: 185.0 / 255.0, blue: 129.0 / 255.0).opacity(0.38)

    static let uncertainColor = Color(red: 251.0 / 255.0, green: 191.0 / 255.0, blue: 36.0 / 255.0)
    static let uncertainBadgeBg = Color(red: 245.0 / 255.0, green: 158.0 / 255.0, blue: 11.0 / 255.0).opacity(0.18)
    static let uncertainBadgeBorder = Color(red: 245.0 / 255.0, green: 158.0 / 255.0, blue: 11.0 / 255.0).opacity(0.38)

    static func color(for label: VoiceLabel) -> Color {
        switch label {
        case .ai: return aiColor
        case .real: return realColor
        case .uncertain: return uncertainColor
        }
    }

    static func badgeBg(for label: VoiceLabel) -> Color {
        switch label {
        case .ai: return aiBadgeBg
        case .real: return realBadgeBg
        case .uncertain: return uncertainBadgeBg
        }
    }

    static func badgeBorder(for label: VoiceLabel) -> Color {
        switch label {
        case .ai: return aiBadgeBorder
        case .real: return realBadgeBorder
        case .uncertain: return uncertainBadgeBorder
        }
    }
}

private struct HaloDiscSpec {
    let radius: CGFloat
    let activeAlpha: Double
    let idleAlpha: Double
    let phaseDelay: Double
    let pulseMax: Double
    let voiceBoost: Double
}

private let haloDiscSpecs: [HaloDiscSpec] = [
    HaloDiscSpec(radius: 172, activeAlpha: 0.12, idleAlpha: 0.035, phaseDelay: 0.34, pulseMax: 1.05, voiceBoost: 0.11),
    HaloDiscSpec(radius: 140, activeAlpha: 0.20, idleAlpha: 0.055, phaseDelay: 0.17, pulseMax: 1.06, voiceBoost: 0.09),
    HaloDiscSpec(radius: 108, activeAlpha: 0.28, idleAlpha: 0.075, phaseDelay: 0.00, pulseMax: 1.07, voiceBoost: 0.07),
]

struct ShazamStageView: View {
    let isRecording: Bool
    let isAnalyzing: Bool
    let audioLevel: Double
    let onTapButton: () -> Void

    private var isLive: Bool { isRecording || isAnalyzing }
    private var baseTint: Color { isAnalyzing ? AppTheme.cyanAccent : .white }
    private let buttonSize: CGFloat = 164

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: !isLive)) { timeline in
            let now = timeline.date.timeIntervalSinceReferenceDate
            ZStack {
                // 2 vòng sóng mảnh lan tỏa rộng ra sát viền màn hình giống Shazam
                if isLive {
                    ForEach(0..<2, id: \.self) { idx in
                        let duration = isAnalyzing ? 2.8 : 2.4
                        let delay = Double(idx) * (duration / 2.0)
                        let rawT = ((now + delay).truncatingRemainder(dividingBy: duration)) / duration
                        let progress = rawT < 0 ? rawT + 1.0 : rawT
                        let eased = 1.0 - pow(1.0 - progress, 3.0)
                        let scale = 1.0 + eased * 2.45
                        let opacity = waveOpacity(for: progress)

                        Circle()
                            .stroke(baseTint, lineWidth: 1.5)
                            .frame(width: 216, height: 216)
                            .scaleEffect(scale)
                            .opacity(opacity)
                            .allowsHitTesting(false)
                    }
                }

                // 3 tầng đĩa đặc bán trong suốt đồng tâm chuẩn Shazam
                ForEach(0..<haloDiscSpecs.count, id: \.self) { idx in
                    let spec = haloDiscSpecs[idx]
                    let pulseScale = discPulseScale(now: now, spec: spec)
                    let voiceScale = 1.0 + (isRecording ? audioLevel * spec.voiceBoost : 0.0)
                    let fillOpacity = isLive ? spec.activeAlpha : spec.idleAlpha

                    Circle()
                        .fill(baseTint.opacity(fillOpacity))
                        .frame(width: spec.radius * 2, height: spec.radius * 2)
                        .scaleEffect(pulseScale * voiceScale)
                        .allowsHitTesting(false)
                }

                // Nút trung tâm mang logo HL
                Button(action: onTapButton) {
                    ZStack {
                        Circle()
                            .fill(AppTheme.buttonFill)
                            .overlay(
                                Circle()
                                    .stroke(buttonBorderColor, lineWidth: 1.8)
                            )
                            .shadow(color: .black.opacity(0.75), radius: 20, x: 0, y: 12)

                        Image("HLLogo")
                            .resizable()
                            .scaledToFit()
                            .frame(width: 126, height: 126)
                            .opacity(isAnalyzing ? 0.30 : 1.0)

                        if isAnalyzing {
                            Circle()
                                .fill(AppTheme.background.opacity(0.45))
                            ProgressView()
                                .progressViewStyle(CircularProgressViewStyle(tint: AppTheme.cyanAccent))
                                .scaleEffect(1.45)
                        }
                    }
                    .frame(width: buttonSize, height: buttonSize)
                    .clipShape(Circle())
                }
                .buttonStyle(ShazamPressButtonStyle())
                .disabled(isAnalyzing)
                .scaleEffect(1.0 + (isRecording ? audioLevel * 0.05 : 0.0))
                .accessibilityLabel(isRecording ? "Dừng ghi âm và phân tích" : "Bắt đầu ghi âm giọng nói")
            }
            .frame(width: 344, height: 344)
        }
    }

    private var buttonBorderColor: Color {
        if isAnalyzing {
            return AppTheme.cyanAccent.opacity(0.75)
        }
        if isRecording {
            return Color.white.opacity(0.78)
        }
        return Color.white.opacity(0.55)
    }

    private func discPulseScale(now: TimeInterval, spec: HaloDiscSpec) -> Double {
        guard isLive else { return 1.0 }
        let fullCycle = isAnalyzing ? 2.5 : 1.9
        let phase = ((now - spec.phaseDelay) / fullCycle) * 2.0 * .pi
        let unit = (sin(phase) + 1.0) * 0.5 // 0..1
        return 1.0 + unit * (spec.pulseMax - 1.0)
    }

    private func waveOpacity(for progress: Double) -> Double {
        if progress < 0.14 {
            return (progress / 0.14) * 0.34
        } else if progress < 0.65 {
            let t = (progress - 0.14) / (0.65 - 0.14)
            return 0.34 + t * (0.16 - 0.34)
        } else {
            let t = (progress - 0.65) / (1.0 - 0.65)
            return max(0.0, 0.16 * (1.0 - t))
        }
    }
}

private struct ShazamPressButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.94 : 1.0)
            .animation(.spring(response: 0.22, dampingFraction: 0.65), value: configuration.isPressed)
    }
}

struct ShazamSoundBarsView: View {
    let isRecording: Bool
    let isAnalyzing: Bool
    let audioLevel: Double

    private var isLive: Bool { isRecording || isAnalyzing }

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 60.0, paused: !isLive)) { timeline in
            let now = timeline.date.timeIntervalSinceReferenceDate
            let delays: [Double] = [0.0, 0.14, 0.28]
            let period = isAnalyzing ? 1.04 : 0.64
            let voiceBoost = 0.82 + (isRecording ? audioLevel * 0.50 : 0.12)

            HStack(spacing: 5) {
                ForEach(0..<3, id: \.self) { idx in
                    let wave = (sin(((now - delays[idx]) / period) * 2.0 * .pi) + 1.0) * 0.5
                    let baseScale = 0.38 + wave * 0.62
                    let scaleY = isLive ? min(1.35, baseScale * voiceBoost) : 0.45

                    Capsule()
                        .fill(isAnalyzing ? AppTheme.cyanAccent : .white)
                        .frame(width: 5, height: 20)
                        .scaleEffect(x: 1.0, y: scaleY, anchor: .center)
                }
            }
            .frame(height: 26)
            .opacity(isLive ? 1.0 : 0.0)
            .animation(.easeInOut(duration: 0.2), value: isLive)
        }
    }
}
