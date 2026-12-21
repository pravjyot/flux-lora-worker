"""
RunPod serverless handler for FLUX.1-dev with LoRA support.

Replaces ghcr.io/aspireco/runpod-diffusers-worker (the pre-built image the Flux SFW endpoint
currently runs) -- that image's handler.py has no load_lora_weights call anywhere, confirmed by
reading its source directly. This handler adds exactly that: an optional `lora` field in the job
input, read from a file sitting on the RunPod network volume (mounted at /runpod-volume inside the
container once a volume is attached to the endpoint).

Base model loading is unchanged from the current setup -- still pulled from Hugging Face via
MODEL_NAME (RunPod's own Model Caching pre-fetches it before this process starts), not from the
volume. The volume is reserved for LoRA files only, which are small (~100-800MB each) compared to
the ~24GB base model.

Job input/output shapes deliberately match lib/runpodFlux.ts exactly, so the Next.js app does not
need to change its request-building or response-parsing code:
  input:  { prompt, negative_prompt, width, height, num_inference_steps, guidance_scale, seed,
            lora?: { url | filename, strength },   (a single LoRA)
            loras?: [{ url | filename, strength }, ...] }   (several, applied together; wins over lora)
  output: { "image_url": "data:image/png;base64,<...>" }
"""
import base64
import hashlib
import os
import urllib.request
from io import BytesIO

import runpod
import torch
from diffusers import FluxPipeline

MODEL_NAME = os.environ.get("MODEL_NAME", "black-forest-labs/FLUX.1-dev")
LORA_DIR = os.environ.get("LORA_DIR", "/runpod-volume/flux-loras")
# LoRAs given by URL (the same files fal.ai loads) are downloaded once and kept here for as long as the worker lives.
LORA_CACHE_DIR = os.environ.get("LORA_CACHE_DIR", "/tmp/flux-lora-cache")
MAX_LORAS = 4  # more than this on one picture mostly adds memory use and muddy results

print(f"[flux-lora-worker] Loading {MODEL_NAME} from Hugging Face (slow part of a cold start)...")
pipe = FluxPipeline.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    token=os.environ.get("HF_TOKEN"),  # FLUX.1-dev is gated -- token's account must have accepted its license
)
# Offloads idle submodules to CPU RAM instead of keeping everything on the GPU at once -- gives
# headroom on 24-48GB cards. Remove if deployed on a card with plenty of spare VRAM and faster
# generation matters more than the memory safety margin.
pipe.enable_model_cpu_offload()
print("[flux-lora-worker] Pipeline loaded and ready.")


def _download_lora(url):
    """Fetches a LoRA by URL into the cache (once per URL) and returns its path. Only https is accepted. A download that fails
    raises, so the job fails visibly instead of generating without the LoRA."""
    if not url.startswith("https://"):
        raise ValueError("lora.url must be an https URL.")
    os.makedirs(LORA_CACHE_DIR, exist_ok=True)
    path = os.path.join(LORA_CACHE_DIR, hashlib.sha256(url.encode()).hexdigest()[:32] + ".safetensors")
    if os.path.isfile(path):
        return path
    request = urllib.request.Request(url)
    token = os.environ.get("HF_TOKEN")
    if token and url.startswith("https://huggingface.co/"):
        request.add_header("Authorization", f"Bearer {token}")  # lets a private repo of the same account work too
    tmp = path + ".part"
    with urllib.request.urlopen(request, timeout=300) as response, open(tmp, "wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, path)  # never leaves a half-written file under the final name
    return path


def _lora_path(lora_input):
    """Resolves one LoRA request to a file: from lora.url when given (downloaded once and cached), otherwise from lora.filename on the
    network volume. Raises a clear error if it cannot be found rather than silently generating without it -- a silent miss here would be
    much harder to notice than a job failure."""
    url = lora_input.get("url")
    if url:
        return _download_lora(url)
    filename = lora_input.get("filename")
    if not filename:
        raise ValueError("lora.url or lora.filename is required for each lora.")
    lora_path = os.path.join(LORA_DIR, filename)
    if not os.path.isfile(lora_path):
        raise FileNotFoundError(
            f"LoRA file not found at {lora_path}. Confirm it was uploaded to the network volume "
            f"under {LORA_DIR} and that this endpoint has that volume attached."
        )
    return lora_path


def _apply_loras(loras):
    """Loads every requested LoRA onto the pipeline for this job and sets each one's strength, so they act together (for example a
    character LoRA plus a style LoRA). The pipeline is shared between jobs, so the caller must unload them afterwards."""
    names, weights = [], []
    try:
        for i, lora_input in enumerate(loras):
            name = f"lora{i}"
            pipe.load_lora_weights(_lora_path(lora_input), adapter_name=name)
            names.append(name)
            weights.append(float(lora_input.get("strength", 1.0)))
        pipe.set_adapters(names, adapter_weights=weights)
    except Exception:
        if names:
            pipe.unload_lora_weights()  # a half-loaded set must not stay attached for the next job
        raise



def handler(job):
    job_input = job.get("input", {})
    prompt = job_input.get("prompt")
    if not prompt:
        raise ValueError("input.prompt is required.")
    width = job_input.get("width", 1024)
    height = job_input.get("height", 1024)
    steps = job_input.get("num_inference_steps", 28)
    guidance_scale = job_input.get("guidance_scale", 3.5)
    seed = job_input.get("seed", 0)
    # "loras" is a list (applied together, each with its own strength); the older single "lora" field still works.
    loras = job_input.get("loras") or ([job_input["lora"]] if job_input.get("lora") else [])
    if len(loras) > MAX_LORAS:
        raise ValueError(f"At most {MAX_LORAS} loras per job.")

    lora_applied = False
    try:
        if loras:
            _apply_loras(loras)
            lora_applied = True

        generator = torch.Generator("cpu").manual_seed(seed)
        # FLUX.1-dev is guidance-distilled: this diffusers version's FluxPipeline takes no negative_prompt (passing one raised
        # "unexpected keyword argument"), so it is accepted in the job input but not used.
        image = pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
    finally:
        # The pipeline instance is reused across jobs on a warm worker -- a LoRA loaded for one
        # job must not bleed into the next job's generation, including a job with no lora field at
        # all. Unload unconditionally (a no-op when nothing was loaded) rather than only on success,
        # so a mid-generation failure can't leave a stale adapter attached either.
        if lora_applied:
            pipe.unload_lora_weights()

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return {"image_url": f"data:image/png;base64,{image_b64}"}


runpod.serverless.start({"handler": handler})
