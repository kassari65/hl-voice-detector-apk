"""
Đẩy trọng số best_wav2vec2_aasist_v3.pt (1,2 GB) lên Hugging Face Model Repo
(uwscarlett/hl-voice-detector-v3 — miễn phí 100 GB) và đẩy 4 file code nhẹ
lên Hugging Face Space (uwscarlett/hl-voice-detector — giới hạn 1 GB, không ghi đè README.md).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

# Tắt hf_xet để tránh lỗi tràn bộ đệm 64MB (memory allocation failed) trên Windows
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from huggingface_hub import CommitOperationAdd, HfApi, get_token

SPACE_REPO_ID = "uwscarlett/hl-voice-detector"
MODEL_REPO_ID = "uwscarlett/hl-voice-detector-v3"
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent


def load_hf_token() -> Optional[str]:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok

    for env_path in [PROJECT_ROOT / ".env", Path.home() / ".env"]:
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = line.strip()
                if line.startswith("HF_TOKEN="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val

    return get_token()


def find_pt_file() -> Path:
    candidates = sorted((PROJECT_ROOT / "deploy_bundle_v3").rglob("best_wav2vec2_aasist_v3.pt"))
    if not candidates:
        raise FileNotFoundError("Không tìm thấy best_wav2vec2_aasist_v3.pt trong deploy_bundle_v3/")
    return candidates[0]


def main() -> None:
    token = load_hf_token()
    if not token:
        print("CHUA CO HF_TOKEN! Hay luu token quyen Write vao file .env truoc khi chay.")
        sys.exit(1)

    pt_path = find_pt_file()
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Da xac thuc tai khoan Hugging Face: {who.get('name', 'unknown')}")

    code_only = "--code-only" in sys.argv
    if not code_only:
        # Buoc 1: Tao & day trong so 1.2 GB len Model Repo (khong bi gioi han 1 GB cua Space)
        print(f"\n[1/2] Tao/kiem tra Model Repo: https://huggingface.co/{MODEL_REPO_ID}")
        api.create_repo(repo_id=MODEL_REPO_ID, repo_type="model", private=False, exist_ok=True)
        model_files = [
            ("deploy_config.json", APP_DIR / "deploy_config.json"),
            ("best_wav2vec2_aasist_v3.pt", pt_path),
        ]
        for rp, lp in model_files:
            print(f"  + {rp:30s} ({lp.stat().st_size / (1024*1024):7.2f} MB)")

        print("Dang upload trong so len Model Repo (file 1.2 GB, xin cho vai phut)...")
        m_commit = api.create_commit(
            repo_id=MODEL_REPO_ID,
            repo_type="model",
            operations=[CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(lp)) for rp, lp in model_files],
            commit_message="Upload Wav2Vec2-XLS-R + SA + AASIST + HEM v3 weights",
        )
        print(f"OK Model Repo: {m_commit.commit_url}")

    # Buoc 2: Day 4 file code nhe (< 30 KB) len Space (khong ghi de README.md)
    print(f"\n[2/2] Dang day code len Space: https://huggingface.co/spaces/{SPACE_REPO_ID}")
    space_files = [
        ("app.py", APP_DIR / "app.py"),
        ("requirements.txt", APP_DIR / "requirements.txt"),
        ("packages.txt", APP_DIR / "packages.txt"),
        ("deploy_config.json", APP_DIR / "deploy_config.json"),
    ]
    for rp, lp in space_files:
        print(f"  + {rp:30s} ({lp.stat().st_size / 1024:7.2f} KB)")

    s_commit = api.create_commit(
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        operations=[CommitOperationAdd(path_in_repo=rp, path_or_fileobj=str(lp)) for rp, lp in space_files],
        commit_message="Deploy HL Voice Detector v3 ZeroGPU backend",
    )
    print("\nHOAN THANH 100%!")
    print(f"  Model Repo : https://huggingface.co/{MODEL_REPO_ID}")
    print(f"  Space Web  : https://huggingface.co/spaces/{SPACE_REPO_ID}")
    print(f"  Space API  : https://uwscarlett-hl-voice-detector.hf.space")
    print(f"  Commit     : {s_commit.commit_url}")


if __name__ == "__main__":
    main()
