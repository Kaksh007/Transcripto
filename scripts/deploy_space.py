"""Deploy Transcripto to a Hugging Face Space (Gradio SDK, free CPU hardware).

Builds a clean folder with only what the Space needs (app code, static files, run.py,
requirements.txt, the converted Swift model and a Space README) and uploads it. Secrets such
as .env, local databases and virtualenvs are never included.

Usage (after `hf auth login` with a WRITE token):
    python scripts/deploy_space.py --space <your-hf-username>/transcripto
    python scripts/deploy_space.py --space <user>/transcripto --set-db-secret   # also store DATABASE_URL
    python scripts/deploy_space.py --space <user>/transcripto --dry-run         # only list files
    --hardware zero-a10g (default, free ZeroGPU) | cpu-basic (needs PRO)
"""

import argparse
import getpass
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "swift-ct2-int8"
# Gradio 5.x: qwen-asr pins transformers 4.57, which needs huggingface-hub<1.0 (Gradio 6 needs >=1.16).
GRADIO_VERSION = "5.49.1"
# Extra packages only the Space needs (Srota on the ZeroGPU GPU). Docker/local installs stay lean.
SPACE_EXTRA_REQUIREMENTS = """
# --- Hugging Face ZeroGPU Space only: Srota on the GPU (added by scripts/deploy_space.py) ---
torch==2.8.0
qwen-asr==0.0.6
"""
GITHUB_URL = "https://github.com/Kaksh007/Transcripto"

SPACE_README = f"""---
title: Transcripto
emoji: 🎙️
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: {GRADIO_VERSION}
python_version: "3.12"
app_file: run.py
pinned: false
short_description: Real-time Hinglish speech to text
---

# Transcripto

Real-time Hindi + English (Hinglish) speech-to-text. Speak, watch the words appear live, and manage
your transcripts in the History tab.

Live text comes from the open-source [Oriserve/Whisper-Hindi2Hinglish-Swift](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Swift)
model on the CPU (faster-whisper). Each finished sentence is then re-transcribed on a ZeroGPU GPU by
[Srota](https://huggingface.co/moorlee/qwen3-asr-0.6b-hinglish), which writes Hindi in Devanagari and
English in Latin script. Source code: {GITHUB_URL}
"""

# Everything the Space gets: (source, destination inside the Space)
INCLUDE = [
    (ROOT / "app", "app"),
    (ROOT / "static", "static"),
    (ROOT / "run.py", "run.py"),
    (MODEL_DIR, "models/swift-ct2-int8"),
]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "_uitest", ".DS_Store")


def build(staging: Path) -> list[Path]:
    if not (MODEL_DIR / "model.bin").is_file():
        sys.exit(
            f"Converted model not found at {MODEL_DIR}.\nRun once:\n"
            "  ct2-transformers-converter --model Oriserve/Whisper-Hindi2Hinglish-Swift "
            "--output_dir models/swift-ct2-int8 --quantization int8 "
            "--copy_files tokenizer.json preprocessor_config.json"
        )
    for src, dest in INCLUDE:
        target = staging / dest
        if src.is_dir():
            shutil.copytree(src, target, ignore=IGNORE)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
    (staging / "README.md").write_text(SPACE_README, encoding="utf-8")
    base = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    (staging / "requirements.txt").write_text(base.rstrip() + "\n" + SPACE_EXTRA_REQUIREMENTS, encoding="utf-8")
    return sorted(p for p in staging.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", required=True, help="Space id, e.g. myname/transcripto")
    parser.add_argument("--set-db-secret", action="store_true", help="ask for the Neon DATABASE_URL and store it as a Space secret")
    parser.add_argument("--dry-run", action="store_true", help="build and list the files without uploading")
    parser.add_argument("--engine", default="hybrid", help="STT_ENGINE for the Space: hybrid (default) or whisper")
    parser.add_argument(
        "--hardware", default="zero-a10g",
        help="Space hardware for a NEW Space: zero-a10g (ZeroGPU, free for Gradio Spaces) or cpu-basic (needs PRO)",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="transcripto-space-") as tmp:
        staging = Path(tmp)
        files = build(staging)
        total = sum(f.stat().st_size for f in files)
        print(f"Files to upload ({len(files)}, {total / 2**20:.1f} MB):")
        for f in files:
            print(f"  {f.relative_to(staging).as_posix():45} {f.stat().st_size / 1024:>9.1f} KB")
        if args.dry_run:
            return

        from huggingface_hub import HfApi

        api = HfApi()
        user = api.whoami()["name"]
        print(f"\nLogged in to Hugging Face as {user}")

        from huggingface_hub.errors import HfHubHTTPError

        try:
            api.create_repo(args.space, repo_type="space", space_sdk="gradio", space_hardware=args.hardware, exist_ok=True)
        except HfHubHTTPError as exc:
            if exc.response is not None and exc.response.status_code == 402:
                sys.exit(
                    f"Hugging Face refused '{args.hardware}' hardware without a PRO plan:\n  {exc}\n"
                    "Try --hardware zero-a10g, or create the Space in the browser and re-run this script."
                )
            raise

        # hybrid = Swift live preview + Srota on the GPU for finished sentences
        api.add_space_variable(args.space, "STT_ENGINE", args.engine)

        if args.set_db_secret:
            url = getpass.getpass("Paste the Neon DATABASE_URL (input hidden): ").strip()
            if url:
                api.add_space_secret(args.space, "DATABASE_URL", url)
                print("Stored secret DATABASE_URL on the Space.")

        api.upload_folder(
            repo_id=args.space,
            repo_type="space",
            folder_path=staging,
            commit_message="Deploy Transcripto",
            # keep the Space in sync: remove files we no longer ship (but never .gitattributes)
            delete_patterns=["app/**", "static/**", "models/**", "*.py", "requirements.txt", "README.md"],
        )

    owner, name = args.space.split("/", 1)
    print("\nUploaded. The Space is building now (first build takes a few minutes).")
    print(f"  Build logs: https://huggingface.co/spaces/{args.space}?logs=container")
    print(f"  App URL:    https://{owner.lower()}-{name.lower().replace('_', '-')}.hf.space")


if __name__ == "__main__":
    main()
