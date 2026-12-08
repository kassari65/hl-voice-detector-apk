# HL Audio Forensics Lab — ZeroGPU Backend (Gradio SDK)

Backend dành riêng cho **Hugging Face Spaces (Gradio + ZeroGPU)** và **App Android HL Voice Detector**.

## Lưu ý cực quan trọng khi upload lên Hugging Face Space
- **KHÔNG ghi đè file `README.md`** mà Hugging Face vừa tự tạo khi cậu bấm *Create Space* (vì file đó chứa sẵn cấu hình phần cứng ZeroGPU chuẩn cho Space của cậu).
- Chỉ cần upload **5 file** sau vào tab **Files** của Space:
  1. `app.py` (trong thư mục `backend/`)
  2. `requirements.txt` (trong thư mục `backend/`)
  3. `packages.txt` (trong thư mục `backend/`)
  4. `deploy_config.json` (trong thư mục `backend/`)
  5. `best_wav2vec2_aasist_v3.pt` (file `1,2 GB` nằm tại `deploy_bundle_v3/deploy_bundle_v3-20261201T085549Z-1-002/deploy_bundle_v3/best_wav2vec2_aasist_v3.pt`)
