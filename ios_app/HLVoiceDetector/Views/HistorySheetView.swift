import SwiftUI

struct HistorySheetView: View {
    @ObservedObject var historyStore: HistoryStore
    let onSelect: (AnalysisHistoryItem) -> Void
    @Environment(\.dismiss) private var dismiss

    private static let dateFormatter: DateFormatter = {
        let df = DateFormatter()
        df.dateFormat = "dd/MM HH:mm"
        return df
    }()

    var body: some View {
        NavigationStack {
            ZStack {
                AppTheme.background.ignoresSafeArea()

                if historyStore.items.isEmpty {
                    VStack(spacing: 12) {
                        Image(systemName: "clock.arrow.circlepath")
                            .font(.system(size: 42))
                            .foregroundColor(AppTheme.mutedGray)
                        Text("Chưa có lịch sử phân tích")
                            .font(.system(size: 16, weight: .semibold))
                            .foregroundColor(.white)
                        Text("Các kết quả ghi âm hoặc kiểm tra file âm thanh sẽ được lưu tự động tại đây.")
                            .font(.system(size: 13))
                            .foregroundColor(AppTheme.subtitleGray)
                            .multilineTextAlignment(.center)
                            .padding(.horizontal, 32)
                    }
                } else {
                    List {
                        ForEach(historyStore.items) { item in
                            Button {
                                onSelect(item)
                                dismiss()
                            } label: {
                                historyRow(item)
                            }
                            .listRowBackground(Color.white.opacity(0.05))
                            .listRowSeparatorTint(Color.white.opacity(0.08))
                        }
                        .onDelete(perform: historyStore.delete)
                    }
                    .listStyle(.insetGrouped)
                    .scrollContentBackground(.hidden)
                }
            }
            .navigationTitle("Lịch sử phân tích")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    if !historyStore.items.isEmpty {
                        Button("Xóa hết", role: .destructive) {
                            historyStore.clearHistory()
                        }
                        .foregroundColor(AppTheme.aiColor)
                    }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Đóng") {
                        dismiss()
                    }
                    .foregroundColor(AppTheme.cyanAccent)
                }
            }
        }
        .preferredColorScheme(.dark)
    }

    private func historyRow(_ item: AnalysisHistoryItem) -> some View {
        HStack(spacing: 12) {
            Circle()
                .fill(AppTheme.badgeBg(for: item.result.label))
                .overlay(
                    Image(systemName: item.sourceKind == .microphone ? "mic.fill" : "doc.fill")
                        .font(.system(size: 14, weight: .semibold))
                        .foregroundColor(AppTheme.color(for: item.result.label))
                )
                .frame(width: 38, height: 38)

            VStack(alignment: .leading, spacing: 3) {
                Text(item.sourceName)
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundColor(.white)
                    .lineLimit(1)

                HStack(spacing: 6) {
                    Text(item.result.label.shortTitle)
                        .font(.system(size: 11.5, weight: .bold))
                        .foregroundColor(AppTheme.color(for: item.result.label))
                    Text("•")
                        .foregroundColor(AppTheme.mutedGray)
                    Text(Self.dateFormatter.string(from: item.createdAt))
                        .font(.system(size: 11.5))
                        .foregroundColor(AppTheme.subtitleGray)
                }
            }

            Spacer()

            VStack(alignment: .trailing, spacing: 2) {
                Text(String(format: "%.1f%%", item.result.confidencePercent))
                    .font(.system(size: 14, weight: .bold, design: .monospaced))
                    .foregroundColor(.white)
                Text(String(format: "AI %.0f%%", item.result.probAi * 100.0))
                    .font(.system(size: 10.5, design: .monospaced))
                    .foregroundColor(AppTheme.subtitleGray)
            }
        }
        .padding(.vertical, 4)
    }
}
