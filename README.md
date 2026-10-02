# FLUX.1-dev RunPod worker with LoRA support

Replaces `ghcr.io/aspireco/runpod-diffusers-worker` (the current Flux SFW image, which has no LoRA
support at all) with a custom worker that can apply a character LoRA loaded from a file on the
RunPod network volume. Base model loading (via Hugging Face + `MODEL_NAME`) is unchanged.

## 1. Build and push the image

No local Docker needed -- this folder already has a GitHub Actions workflow
(`.github/workflows/build.yml`) that builds the Dockerfile and pushes the result to `ghcr.io`
automatically, using GitHub's own runners and built-in token.

1. Create a new repository on github.com (public is simplest -- the worker code has no secrets;
   `HF_TOKEN` stays as a RunPod env var, never in this repo).
2. From this folder: `git remote add origin <your new repo's URL>` then `git push -u origin main`.
3. Watch the "Actions" tab on that repo -- it builds and pushes automatically on every push to
   `main` (a few minutes; the base image already has CUDA/PyTorch, so it's mostly just `pip
   install`). It can also be triggered manually from Actions -> "Build and push worker image" ->
   "Run workflow".
4. The image lands at `ghcr.io/<your-github-username>/flux-lora-worker:latest`.
5. GHCR packages pushed this way default to **private** regardless of the repo's own visibility.
   Go to the repo -> Packages -> `flux-lora-worker` -> Package settings -> change visibility to
   Public (simplest -- RunPod can then pull it with no credentials), or add a GitHub PAT with
   `read:packages` as a container registry credential on the RunPod endpoint instead.

(If you'd rather build locally once Docker is available: `docker build -t
ghcr.io/<username>/flux-lora-worker:latest .` then `docker login ghcr.io` + `docker push` -- same
result, just skips GitHub Actions.)

## 2. Point the endpoint at the new image

On the RunPod dashboard, edit the existing Flux endpoint (`xr6hftikxvlr0q`) and change its image to
`ghcr.io/<your-github-username>/flux-lora-worker:latest`. `MODEL_NAME` and `HF_TOKEN` stay as
already configured -- this handler reads the same env vars.

## 3. LoRA files

The handler looks for LoRA files under `LORA_DIR` (default `/runpod-volume/flux-loras`), a path
that only resolves once a network volume is actually attached to the endpoint -- not done yet by
this step alone. A job with no `lora` field in its input generates exactly as before, with no
change in behavior.

## Job input/output (unchanged from lib/runpodFlux.ts's existing contract, plus one new field)

```json
{
  "input": {
    "prompt": "...",
    "negative_prompt": "...",
    "width": 1024,
    "height": 1024,
    "num_inference_steps": 28,
    "guidance_scale": 3.5,
    "seed": 12345,
    "lora": { "filename": "character.safetensors", "strength": 1.0 }
  }
}
```
Output: `{"image_url": "data:image/png;base64,<...>"}` -- same shape `checkFluxRunpodJob` already
parses, so no app-side changes are needed for this worker swap by itself.
