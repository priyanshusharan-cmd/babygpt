# CPU image for the BabyGPT chat server. A 42M model runs at ~100 tokens/s on CPU.
#   docker build -t babygpt .
#   docker run -p 8000:8000 -v "$PWD/out:/app/out" babygpt
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only PyTorch is a fraction of the size of the default CUDA build.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY babygpt ./babygpt
COPY server ./server
RUN pip install -e ".[app,rag]"

EXPOSE 8000
# Mount or copy the chat checkpoint to /app/out/sft_42m/best.pt
CMD ["python", "-m", "server", "--ckpt", "out/sft_42m/best.pt", "--host", "0.0.0.0", "--device", "cpu"]
