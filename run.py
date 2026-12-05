"""Entry point for Hugging Face Spaces (Gradio SDK) and plain `python run.py`.

A Gradio Space runs this file and expects a web server on port 7860. We don't need a Gradio UI:
we start our own FastAPI app (UI, REST API and WebSocket) with uvicorn on that port.
"""

import os

import uvicorn

from app.main import app

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        port=int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860),
        proxy_headers=True,          # the Space sits behind Hugging Face's HTTPS proxy
        forwarded_allow_ips="*",
        log_level="info",
    )
