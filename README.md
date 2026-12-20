# Vietnamese Human vs. AI Voice Detection (v3)

End-to-end Vietnamese audio deepfake detection system built with **Wav2Vec2-XLS-R-300M + 2D Self-Attentive Aggregation (SA) + AASIST + Hard Example Mining (HEM)**, calibrated with **Platt Scaling**, deployed on **Hugging Face Spaces (ZeroGPU)**, and paired with a **React Native (Expo) Android app**.

- **Live Web / API Demo (Hugging Face ZeroGPU):** https://huggingface.co/spaces/uwscarlett/hl-voice-detector
- **Pretrained Checkpoint (Hugging Face Hub):** https://huggingface.co/uwscarlett/hl-voice-detector-v3

---

## Key Results (Unseen-Generator Test Set — 1,008 Clips)

Evaluated strictly on **unseen AI generators** (`piper_vais1000` TTS and `knn_vc` Voice Conversion) against real Vietnamese speech (`ViMD`), with validation-calibrated threshold (`0.0248`):

| Model | Unseen Pooled EER ↓ | TTS EER (`piper_vais1000`) ↓ | VC EER (`knn_vc`) ↓ | ROC-AUC ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Acoustic Spectral Baseline (CNN-BiGRU) | 19.64% | 0.00% | 27.48% | 0.8919 |
| Wav2Vec2-XLS-R + SA + AASIST (Stage 1) | 6.15% | 0.30% | 10.71% | 0.9837 |
| **Wav2Vec2-XLS-R + SA + AASIST + HEM (v3)** | **5.26%** | **0.10%** | **6.75%** | **0.9899** |

- **Dataset (`v3_11generators`):** 10,076 preprocessed Vietnamese utterances (5,037 real ViMD + 5,039 AI across 11 TTS & VC generators: `edge_tts`, `gtts`, `f5_tts_vi`, `zerotts`, `vixtts`, `seed_vc`, `mms_tts`, `vieneu_tts`, `openvoice_v2`, `piper_vais1000`, `knn_vc`).
- **Shortcut Mitigation:** Symmetric 16 kHz DSP pipeline (`30 Hz` high-pass, `7.2 kHz` low-pass, `±200 ms` VAD trimming, soft limiter, `-20 dBFS ± 0.5 dB` RMS normalization, `-68 dBFS` micro-dither) + on-the-fly RawBoost, room reverb, crest-factor jitter, and MP3 codec augmentation.

---

## Repository Structure

```text
├── configs/
│   ├── config.yaml                  # Dataset splits, DSP, training, and HEM configuration
│   └── deploy_config.json           # Thresholds, Platt Scaling parameters & v3 benchmark metrics
├── src/
│   ├── audio/
│   │   ├── preprocessing.py         # Symmetric DSP shortcut-mitigation pipeline & sliding windows
│   │   ├── augmentation.py          # RawBoost, RIR reverb, MP3 roundtrip, crest jitter, SNR mixing
│   │   └── features.py              # 14-feature acoustic shortcut audit & single-feature AUC
│   ├── data/
│   │   └── dataset.py               # PyTorch 64,600-sample (4.04s) audio dataset
│   ├── models/
│   │   └── wav2vec2_aasist.py       # Wav2Vec2-XLS-R-300M + 2D SA + AASIST graph backend
│   ├── evaluation/
│   │   ├── metrics.py               # EER, TTS/VC-balanced EER, ROC-AUC, per-generator metrics
│   │   └── calibration.py           # Target-FPR operating points & Platt Scaling calibration
│   └── inference/
│       └── predictor.py             # Local PyTorch inference wrapper (auto-downloads from HF Hub)
├── scripts/
│   ├── preprocess_dataset.py        # CLI: MD5 dedup + parallel DSP preprocessing + shortcut audit
│   ├── train.py                     # CLI: Stage-1 SSL-AASIST + Stage-2 Hard Example Mining (HEM)
│   ├── evaluate.py                  # CLI: Unseen-generator evaluation + Platt Scaling export
│   ├── diagnose_shortcuts.py        # CLI: Acoustic feature & noise-injection invariance diagnostics
│   └── predict.py                   # CLI: Classify local audio files or folders
├── backend/                         # Hugging Face Spaces (ZeroGPU + Gradio 5 REST/SSE API)
├── android_app/                     # React Native (Expo) Android app (Shazam-style listening UI)
├── ios_app/                         # Native SwiftUI iOS app (iOS 16+, Shazam-style listening UI)
├── .github/workflows/build-apk.yml  # CI/CD pipeline to build signed Android APK
├── .github/workflows/build-ios-ipa.yml # CI/CD pipeline to build iOS IPA (ARM64)
└── requirements.txt
```

---

## Quickstart

### 1. Installation

```bash
pip install -r requirements.txt
```

*(Requires `ffmpeg` on `PATH` for `.m4a` / `.mp3` / `.ogg` decoding.)*

### 2. Run Inference on Local Audio

Automatically downloads `best_wav2vec2_aasist_v3.pt` from Hugging Face Hub (`uwscarlett/hl-voice-detector-v3`) if `--checkpoint` is not provided:

```bash
python -m scripts.predict path/to/sample.wav
```

### 3. Preprocessing, Training & Evaluation Pipeline

```bash
# 1) Symmetric DSP preprocessing + post-preprocessing shortcut audit
python -m scripts.preprocess_dataset --manifest data/raw/master_manifest_v3.csv --out-dir data/clean_v3

# 2) Two-stage training (Stage 1 Baseline + Stage 2 Hard Example Mining)
python -m scripts.train --data-dir data/clean_v3 --out-dir outputs/checkpoints_v3 --config configs/config.yaml

# 3) Unseen-generator evaluation + Platt Scaling calibration
python -m scripts.evaluate --checkpoint outputs/checkpoints_v3/best_wav2vec2_aasist_v3.pt --data-dir data/clean_v3 --export-config configs/deploy_config.json

# 4) Acoustic shortcut & noise-injection diagnostics (no retraining required)
python -m scripts.diagnose_shortcuts --clips quiet.m4a meet.m4a classroom.wav --noise-clip classroom.wav --snr-db 20
```

### 4. Backend, Android & iOS Apps

- **Hugging Face Spaces Deployment:** Set `HF_TOKEN` in your local `.env` and run `python backend/upload_to_hf.py`.
- **Android APK CI/CD:** Changes under `android_app/` trigger `.github/workflows/build-apk.yml` to build and upload `HL-Voice-Detector.apk` as a GitHub Actions artifact.
- **iOS IPA CI/CD:** Changes under `ios_app/` trigger `.github/workflows/build-ios-ipa.yml` on macOS to build and upload `HL-Voice-Detector.ipa` (installable for free on personal iPhone via Sideloadly or Xcode; see `ios_app/README.md`).
