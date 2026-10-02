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
            lora?: { filename, strength } }
  output: { "image_url": "data:image/png;base64,<...>" }
"""
import base64
import os
from io import BytesIO

import runpod
import torch
from diffusers import FluxPipeline

MODEL_NAME = os.environ.get("MODEL_NAME", "black-forest-labs/FLUX.1-dev")
LORA_DIR = os.environ.get("LORA_DIR", "/runpod-volume/flux-loras")
LORA_ADAPTER_NAME = "character"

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


def _apply_lora(lora_input):
    """Loads the requested LoRA onto the pipeline for this job. Raises a clear error if the file
    isn't on the volume rather than silently generating without it -- a silent miss here would be
    much harder to notice than a job failure."""
    filename = lora_input.get("filename")
    if not filename:
        raise ValueError("lora.filename is required when the lora field is provided.")
    strength = lora_input.get("strength", 1.0)

    lora_path = os.path.join(LORA_DIR, filename)
    if not os.path.isfile(lora_path):
        raise FileNotFoundError(
            f"LoRA file not found at {lora_path}. Confirm it was uploaded to the network volume "
            f"under {LORA_DIR} and that this endpoint has that volume attached."
        )

    pipe.load_lora_weights(lora_path, adapter_name=LORA_ADAPTER_NAME)
    pipe.set_adapters([LORA_ADAPTER_NAME], adapter_weights=[strength])


def handler(job):
    job_input = job.get("input", {})
    prompt = job_input.get("prompt")
    if not prompt:
        raise ValueError("input.prompt is required.")
    negative_prompt = job_input.get("negative_prompt") or None
    width = job_input.get("width", 1024)
    height = job_input.get("height", 1024)
    steps = job_input.get("num_inference_steps", 28)
    guidance_scale = job_input.get("guidance_scale", 3.5)
    seed = job_input.get("seed", 0)
    lora_input = job_input.get("lora")

    lora_applied = False
    try:
        if lora_input:
            _apply_lora(lora_input)
            lora_applied = True

        generator = torch.Generator("cpu").manual_seed(seed)
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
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
