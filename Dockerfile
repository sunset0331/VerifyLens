# VerifyLens API on Linux (CPU). Models download on the first request and are cached
# in /home/app/.cache; mount a volume there to keep them between runs.
#
#   docker build -t verifylens .
#   docker run -p 8000:8000 -v verifylens-cache:/home/app/.cache verifylens
#   docker run ... -e VERIFYLENS_HF_ADAPTER=<user>/<adapter-repo> verifylens   # fine-tuned adapter
#   docker run ... -e VERIFYLENS_EXTRACTION_MODE=ocr_llm_gguf \
#                  -e VERIFYLENS_GGUF_MODEL=<user>/<repo>/verifylens-q5_k_m.gguf verifylens   # the faster CPU back end
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements-docker.txt \
    && pip install --no-cache-dir --no-deps facenet-pytorch==2.6.0

COPY src/ src/
COPY configs/ configs/

RUN useradd --create-home app && mkdir -p /app/logs && chown app /app/logs
USER app
ENV VERIFYLENS_EXTRACTION_MODE=ocr_llm_hf \
    PYTHONUNBUFFERED=1

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "src.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
