"""Check that GEMINI_API_KEY can open a Live session with the configured model.

Usage:  python scripts/check_live.py [model ...]     (reads settings from env / .env)
Google's model list does not report Live support, so this connects for real instead.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.services.gemini_live import open_transcriber  # noqa: E402


async def check(model: str) -> None:
    settings = get_settings().model_copy(update={"gemini_model": model})
    try:
        async with asyncio.timeout(15):
            async with open_transcriber(settings) as t:
                await t.send_audio(b"\x00" * 3200)
        print(f"OK    {model}  (api {settings.gemini_api_version})")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL  {model}: {exc}")


if not get_settings().gemini_api_key:
    sys.exit("Set GEMINI_API_KEY first.")
for name in sys.argv[1:] or [get_settings().gemini_model]:
    asyncio.run(check(name))
