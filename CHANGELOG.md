# Changelog

## 0.1.0 - 2026-12-24

First version.

### Added
- **KDX Save Image**: PNG with 8 or 16 bits, WebP and JPEG, with metadata for Civitai, the ComfyUI workflow, both or none.
- Prompt, sampler, seed, model, LoRA and VAE are read from the workflow; files are recognised by their hash.
- `PNG 16-bit` is used only for images that have more than 8 bits; others are saved with 8.
- `info_json` output and optional `.json` files for scripts.
- Three example workflows with notes.
