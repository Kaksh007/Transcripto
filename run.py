"""Entry point for Hugging Face Spaces (Gradio SDK) and plain `python run.py`.

A Gradio Space runs this file and expects a web server on port 7860. We don't need a Gradio UI:
we start our own FastAPI app (page, REST API and WebSocket) with uvicorn on that port.

On a ZeroGPU Space (SPACES_ZERO_GPU is set) we also:
  * import `spaces` first and load Srota onto the GPU (srota_zerogpu registers the @spaces.GPU
    function ZeroGPU requires at startup), and
  * add ZeroGPUMiddleware, which reports startup to ZeroGPU and gives each request/WebSocket the
    visitor context used for GPU quota.
"""

import os

ZEROGPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "true")

if ZEROGPU:
    import spaces  # noqa: F401  (must come before anything that initialises CUDA)
    from spaces.zero import ZeroGPUMiddleware

    from app.services import srota_zerogpu  # noqa: F401  (loads Srota, registers the GPU function)

import uvicorn  # noqa: E402

from app.main import app  # noqa: E402

if ZEROGPU:
    app.add_middleware(ZeroGPUMiddleware)

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        port=int(os.environ.get("PORT") or os.environ.get("GRADIO_SERVER_PORT") or 7860),
        proxy_headers=True,          # the Space sits behind Hugging Face's HTTPS proxy
        forwarded_allow_ips="*",
        log_level="info",
    )
