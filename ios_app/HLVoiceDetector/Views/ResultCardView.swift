import SwiftUI

struct ResultCardView: View {
    let result: PredictionResult

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Hàng trên cùng: Badge kết quả & độ tin cậy %
            HStack(alignment: .center, spacing: 8) {
                Text(result.label.badgeText)
                    .font(.system(size: 11, weight: .bold))
                    .tracking(0.4)
                    .foregroundColor(AppTheme.color(for: result.label))
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 4)
                    .background(AppTheme.badgeBg(for: result.label))
                    .overlay(
                        Capsule()
                            .stroke(AppTheme.badgeBorder(for: result.label), lineWidth: 1)
                    )
                    .clipShape(Capsule())

                Spacer(minLength: 4)

                Text(String(format: "%.1f%%", result.confidencePercent))
                    .font(.system(size: 13, weight: .bold, design: .monospaced))
                    .foregroundColor(Color(red: 229.0 / 255.0, green: 231.0 / 255.0, blue: 235.0 / 255.0))
            }

            Text(result.modelName)
                .font(.system(size: 14, weight: .bold))
                .foregroundColor(.white)
                .padding(.top, 10)

            Text(result.explanation)
                .font(.system(size: 12))
                .foregroundColor(AppTheme.subtitleGray)
                .lineSpacing(3)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, 4)

            // Thanh tỷ lệ xác suất AI vs Người thật
            VStack(spacing: 6) {
                HStack {
                    Text(String(format: "AI: %.1f%%", result.probAi * 100.0))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(AppTheme.aiColor)
                    Spacer()
                    Text(String(format: "Người thật: %.1f%%", result.probReal * 100.0))
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundColor(AppTheme.realColor)
                }

                GeometryReader { geo in
                    ZStack(alignment: .leading) {
                        Capsule()
                            .fill(AppTheme.realColor.opacity(0.35))
                        Capsule()
                            .fill(AppTheme.aiColor)
                            .frame(width: max(0, geo.size.width * CGFloat(result.probAi)))
                            .animation(.easeOut(duration: 0.35), value: result.probAi)
                    }
                }
                .frame(height: 6)
            }
            .padding(.top, 12)

            Text("Ước lượng của mô hình, không phải kết luận tuyệt đối.")
                .font(.system(size: 11))
                .foregroundColor(AppTheme.mutedGray)
                .padding(.top, 10)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.white.opacity(0.06))
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .stroke(Color.white.opacity(0.12), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 18, style: .continuous))
    }
}
