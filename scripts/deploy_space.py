"""Deploy Transcripto to a Hugging Face Space.

Builds a clean folder with only what the Space needs (app code, static files, run.py,
requirements.txt, the converted Swift model and a Space README) and uploads it. Secrets such
as .env, local databases and virtualenvs are never included.

The Space uses the Gradio SDK (run.py starts our FastAPI app; there is no Gradio UI) on
CPU basic hardware, which Hugging Face currently offers to PRO accounts.

Usage (after `hf auth login` with a WRITE token):
    python scripts/deploy_space.py --space <user>/transcripto --set-db-secret   # first deploy
    python scripts/deploy_space.py --space <user>/transcripto                   # later updates
    python scripts/deploy_space.py --space <user>/transcripto --dry-run         # only list files
"""

import argparse
import getpass
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "swift-ct2-int8"
GRADIO_VERSION = "6.33.0"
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

Runs the open-source [Oriserve/Whisper-Hindi2Hinglish-Swift](https://huggingface.co/Oriserve/Whisper-Hindi2Hinglish-Swift)
model on CPU with faster-whisper. Source code: {GITHUB_URL}
"""

# Everything the Space gets: (source, destination inside the Space)
INCLUDE = [
    (ROOT / "app", "app"),
    (ROOT / "static", "static"),
    (ROOT / "run.py", "run.py"),
    (ROOT / "requirements.txt", "requirements.txt"),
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
    return sorted(p for p in staging.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", required=True, help="Space id, e.g. myname/transcripto")
    parser.add_argument("--set-db-secret", action="store_true", help="ask for the DATABASE_URL and store it as a Space secret")
    parser.add_argument("--dry-run", action="store_true", help="build and list the files without uploading")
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
        from huggingface_hub.errors import HfHubHTTPError

        api = HfApi()
        print(f"\nLogged in to Hugging Face as {api.whoami()['name']}")

        try:
            api.create_repo(args.space, repo_type="space", space_sdk="gradio", space_hardware="cpu-basic", exist_ok=True)
        except HfHubHTTPError as exc:
            if exc.response is not None and exc.response.status_code == 402:
                sys.exit(f"Hugging Face requires a PRO plan for a CPU Space:\n  {exc}")
            raise

        if args.set_db_secret:
            url = getpass.getpass("Paste the DATABASE_URL (input hidden): ").strip()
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
