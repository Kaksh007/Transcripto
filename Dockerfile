# ---- Stage 1: download Oriserve/Whisper-Hindi2Hinglish-Swift and convert it to CTranslate2 int8.
# torch/transformers are only needed for the conversion and stay out of the final image.
FROM python:3.12-slim AS model
ENV PIP_NO_CACHE_DIR=1
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install ctranslate2==4.9.2 transformers==5.26.0
ARG WHISPER_HF_MODEL=Oriserve/Whisper-Hindi2Hinglish-Swift
RUN ct2-transformers-converter --model "$WHISPER_HF_MODEL" --output_dir /models/swift-ct2-int8 \
      --quantization int8 --copy_files tokenizer.json preprocessor_config.json

# ---- Stage 2: the app.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd --create-home --uid 1000 appuser
COPY --from=model --chown=appuser /models ./models
COPY --chown=appuser app ./app
COPY --chown=appuser static ./static
USER appuser

# PaaS hosts may inject PORT; Hugging Face Spaces uses app_port from README.md (8000).
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
