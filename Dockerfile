# CPU image that reproduces the test environment. Default command: the tests.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-test.txt .
# CPU wheels only. See requirements-test.txt for why torch is pinned.
RUN pip install --no-cache-dir -r requirements-test.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY . .
RUN pip install --no-cache-dir --no-deps -e .
CMD ["pytest", "-q"]
