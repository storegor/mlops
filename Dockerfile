FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    g++ \
    make \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pybind11 build

COPY src/ ./src/
COPY pyproject.toml setup.py Makefile README.md MANIFEST.in ./

RUN python3 -m build

RUN pip install dist/cholesky_decomposition-*.whl

RUN pip install --no-cache-dir numpy scipy

COPY test.py ./

CMD ["python3", "test.py"]
