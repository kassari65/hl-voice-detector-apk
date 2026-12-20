import Foundation

@MainActor
final class HistoryStore: ObservableObject {
    @Published private(set) var items: [AnalysisHistoryItem] = []
    @Published var apiBaseURL: String {
        didSet {
            UserDefaults.standard.set(apiBaseURL, forKey: Self.apiURLKey)
        }
    }

    private static let historyKey = "hl_voice_detector_history_v1"
    private static let apiURLKey = "hl_voice_detector_api_url_v1"
    private static let maxItems = 40

    init() {
        let savedURL = UserDefaults.standard.string(forKey: Self.apiURLKey)?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        self.apiBaseURL = (savedURL?.isEmpty == false) ? savedURL! : VoiceDetectorAPI.defaultBaseURL
        loadHistory()
    }

    func append(_ item: AnalysisHistoryItem) {
        items.insert(item, at: 0)
        if items.count > Self.maxItems {
            items = Array(items.prefix(Self.maxItems))
        }
        saveHistory()
    }

    func delete(at offsets: IndexSet) {
        for index in offsets.sorted(by: >) where items.indices.contains(index) {
            items.remove(at: index)
        }
        saveHistory()
    }

    func clearHistory() {
        items.removeAll()
        saveHistory()
    }

    func resetBaseURL() {
        apiBaseURL = VoiceDetectorAPI.defaultBaseURL
    }

    private func loadHistory() {
        guard let data = UserDefaults.standard.data(forKey: Self.historyKey),
              let decoded = try? JSONDecoder().decode([AnalysisHistoryItem].self, from: data) else {
            items = []
            return
        }
        items = decoded
    }

    private func saveHistory() {
        guard let data = try? JSONEncoder().encode(items) else { return }
        UserDefaults.standard.set(data, forKey: Self.historyKey)
    }
}
