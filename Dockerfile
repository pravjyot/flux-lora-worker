# Same base image family as RunPod's own stock templates (confirmed earlier against this account's
# real templates) -- CUDA + PyTorch + Python preinstalled.
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Fail the build, not the live worker, if the libraries do not fit together.
RUN python3 -c "import torch, torchvision; from diffusers import FluxPipeline; print(torch.__version__, torchvision.__version__)"

COPY handler.py .

CMD ["python3", "-u", "handler.py"]
