# Same base image family as RunPod's own stock templates (confirmed earlier against this account's
# real templates) -- CUDA + PyTorch + Python preinstalled.
# CUDA 12.8 + torch 2.8: the first torch builds with kernels for the newest GPU generation (RTX 5090 / Blackwell, sm_120).
# The previous torch 2.4 / CUDA 12.4 base failed on those cards with "no kernel image is available for execution on the device".
FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Fail the build, not the live worker, if the libraries do not fit together.
RUN python3 -c "import torch, torchvision; from diffusers import FluxPipeline; print(torch.__version__, torchvision.__version__); print(torch.cuda.get_arch_list()); assert 'sm_120' in torch.cuda.get_arch_list(), 'torch build has no RTX 5090 kernels'"

COPY handler.py .

CMD ["python3", "-u", "handler.py"]
