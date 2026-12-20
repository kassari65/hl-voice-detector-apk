# HL Voice Detector — Native iOS App (SwiftUI)

Ứng dụng iOS bản gốc (Native SwiftUI, iOS 16+) cho đồ án **Phân biệt Giọng Người thật & Giọng AI Tiếng Việt (v3)**, kết nối trực tiếp tới Hugging Face Space ZeroGPU (`https://uwscarlett-hl-voice-detector.hf.space`) hoặc server FastAPI cục bộ.

## Tính năng chính
- **Giao diện Shazam Forensics Dark Mode:** 3 tầng đĩa đồng tâm & 2 vòng sóng lan tỏa rung 60fps theo cường độ micro (`AVAudioRecorder` dBFS metering) kèm phản hồi rung Haptic.
- **Thu âm chất lượng phân tích (Forensic Audio):** Ghi trực tiếp **WAV Linear PCM 16 kHz Mono 16-bit** khớp 100% đầu vào mô hình `Wav2Vec2-XLS-R + SA + AASIST + HEM`, tránh méo nén AAC.
- **Chọn file âm thanh từ iPhone / iCloud Drive:** Hỗ trợ `.wav`, `.mp3`, `.m4a`, `.aac`, `.ogg`, `.flac`.
- **Nút Cancel tức thì:** Hủy ghi âm hoặc ngắt request đang chờ server ngay lập tức.
- **Lịch sử phân tích & Cài đặt Server:** Lưu lịch sử các lần kiểm tra ngay trên máy để trình diễn bảo vệ đồ án; cho phép đổi nhanh sang IP server LAN nếu cần.

---

## Cách cài lên iPhone cá nhân HOÀN TOÀN MIỄN PHÍ (0 đồng)

### Cách 1: KHÔNG CẦN CÁP USB, không cần Xcode, không hết hạn sau 7 ngày (Khuyên dùng!)
1. Trên iPhone, mở **Safari** và truy cập: **https://kassari65.github.io/hl-voice-detector-apk/**
2. Bấm nút **Chia sẻ (⬆)** ở cạnh dưới màn hình Safari → chọn **Thêm vào Màn hình chính (Add to Home Screen)** → bấm **Thêm**.
3. Biểu tượng **HL Voice** sẽ xuất hiện ngoài màn hình chính iPhone, mở lên chạy toàn màn hình ẩn thanh Safari, ghi âm trực tiếp **WAV 16 kHz Mono** và kết nối thẳng tới mô hình AI v3.

### Cách 2: Cài file native `.ipa` bằng Sideloadly (khi có cáp USB, ~2 phút)
1. Vào tab **Actions** trên GitHub repo → chọn workflow **Build iOS IPA** mới nhất (màu xanh) → tải artifact **`HL-Voice-Detector-IPA`** và giải nén ra file `HL-Voice-Detector.ipa`.
2. Tải miễn phí **Sideloadly** cho macOS tại https://sideloadly.io và mở lên.
3. Cắm iPhone vào máy Mac bằng cáp USB (bấm **Tin cậy / Trust** trên iPhone).
4. Kéo file `HL-Voice-Detector.ipa` thả vào Sideloadly → nhập **Apple ID thường** của bạn → bấm **Start**.
5. Lần đầu cài trên iPhone, mở **Cài đặt → Cài đặt chung → Quản lý VPN & Thiết bị** → chọn Apple ID của bạn → bấm **Tin cậy (Trust)**.
   *(Nếu iPhone chạy iOS 16+, bật thêm **Cài đặt → Quyền riêng tư & Bảo mật → Chế độ nhà phát triển / Developer Mode** rồi khởi động lại máy).*
6. Mở **HL Voice Detector** và sử dụng! *(Với Apple ID miễn phí, sau 7 ngày chỉ cần bấm Start lại trong Sideloadly để gia hạn).*

### Cách 3: Mở trực tiếp bằng Xcode trên máy Mac
1. Cài **Xcode** miễn phí từ Mac App Store.
2. Mở file `ios_app/HLVoiceDetector.xcodeproj`.
3. Chọn target **HLVoiceDetector** → tab **Signing & Capabilities** → chọn **Team** là Apple ID cá nhân (Personal Team). *(Nếu trùng Bundle ID, đổi `com.hlforensics.voicedetector` thành `com.<tên-của-bạn>.voicedetector`)*.
4. Cắm iPhone vào Mac, chọn iPhone ở thanh trên cùng và bấm **Run (⌘R)**.
