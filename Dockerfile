# Triton с зависимостями для tokenizer
ARG TRITON_VERSION=25.08
FROM nvcr.io/nvidia/tritonserver:${TRITON_VERSION}-py3

RUN pip install --no-cache-dir \
    transformers>=4.30.0 \
    tokenizers>=0.13.0 \
    numpy>=1.24.0

EXPOSE 8000 8001 8002

ENV MODEL_REPOSITORY=/models

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/v2/health/ready || exit 1

CMD ["tritonserver", "--model-repository=/models", "--disable-auto-complete-config"]
