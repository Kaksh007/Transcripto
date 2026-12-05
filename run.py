"""Start the app with `python run.py` (also the entry point on Hugging Face Spaces, port 7860)."""

import os

import uvicorn

from app.main import app

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        port=int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860),
        proxy_headers=True,  # behind the host's HTTPS proxy
        forwarded_allow_ips="*",
        log_level="info",
    )
