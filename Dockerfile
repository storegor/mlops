FROM nvcr.io/nvidia/tritonserver:25.08-py3

RUN pip install --no-cache-dir \
    faiss-cpu>=1.7.4 \
    numpy>=1.24.0

EXPOSE 8000 8001 8002

CMD ["tritonserver", "--model-repository=/models", "--disable-auto-complete-config"]

