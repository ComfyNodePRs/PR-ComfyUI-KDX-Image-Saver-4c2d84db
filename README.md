# KDX Image Saver

**One save node for ComfyUI that writes what Civitai needs and keeps the workflow in the same file.** Connect the image;
prompt, sampler, seed, model and LoRAs are read from the workflow.

![KDX Save Image](docs/images/save-image.webp)

[Install](#install) · [First use](#first-use) · [What is written](#what-is-written) · [Formats](#formats) ·
[Automation](#automation) · [Limits](#limits)

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/korodexios/ComfyUI-KDX-Image-Saver.git
# restart ComfyUI
```

No extra Python packages, no other node pack.

## First use

1. Replace **Save Image** with **💾 KDX • Save Image** (menu **KDX/Image**).
2. Press **Run**. The first image with a new model takes longer: the file is read once to get its hash.
3. Upload the image to Civitai.

Ready examples: **Templates → ComfyUI-KDX-Image-Saver**.

## What is written

| `metadata` | Civitai data | ComfyUI workflow |
|---|---|---|
| **Civitai + workflow** | yes | yes |
| **workflow only** | no | yes, like the ordinary Save Image |
| **Civitai without workflow** | yes | no |
| **none** | no | no |

The Civitai data are the prompts, sampler, scheduler, steps, CFG, seed, size, and the model, VAE, LoRAs (with strength) and
embeddings with the hash Civitai knows them by. The text is the same that A1111 writes, so other programs read it too.

**Something is missing?** A message after the run says what. Two inputs help:

- `positive`, `negative`: connect the text when it is made during the run (by an LLM, by wildcards). It is not in the
  workflow then.
- `civitai_resources`: for files Civitai cannot recognise, such as a GGUF you made yourself. One per line: the address of
  the model page with `modelVersionId=`, the version number, or an AIR, then the strength:
  `https://civitai.com/models/1?modelVersionId=2 0.8`

To see inside the node what was written: right-click it > **Show info in the node** (all nodes: *Settings > KDX*).

## Formats

| `format` | Good for |
|---|---|
| **PNG 8-bit** | the usual choice, exact pixels |
| **PNG 16-bit** | later editing of brightness and colour; about three times larger. Used only when the image has more than 8 bits |
| **WebP** | small files; keeps the workflow |
| **WebP lossless** | exact pixels, smaller than PNG |
| **JPEG** | sharing; cannot hold the workflow or transparency |

`PNG 16-bit` is an upper limit: the node looks at the values of every image. If they are all plain 8-bit steps, for example a
loaded picture, 16 bits would only make the file larger, so 8 are saved. An 8-bit picture that was resized or edited in the
workflow has finer values again and counts as more than 8. `bits` in `info_json` and the info box say what was used.

## File names

`filename` may contain folders and these words:

| | |
|---|---|
| `%model%` `%lora%` `%vae%` `%clip%` | file name without its ending; `%model_2%` is the second one |
| `%seed%` `%steps%` `%cfg%` `%sampler%` `%scheduler%` `%denoise%` | settings of the sampler |
| `%width%` `%height%` | size of the image |
| `%date:yyyy-MM-dd_hhmmss%` | date and time |

A number is added at the end. Nothing is overwritten and nothing is written outside the output folder.

## Automation

The output `info_json`, and with `save_json` a file next to the image, has everything under fixed keys:

```json
{
  "model_1": "z_image_turbo_bf16.safetensors",
  "lora_1": "style.safetensors", "lora_1_strength": 0.8,
  "clip_1": "qwen_3_4b.safetensors", "vae_1": "ae.safetensors",
  "sampler": "euler", "scheduler": "simple", "steps": 9, "cfg": 1.0, "seed": 42,
  "width": 1024, "height": 1024, "positive": "…", "negative": "",
  "details": {"model_1": {"sha256": "…", "civitai_hash": "…"}},
  "bits": 8,
  "images": ["2026-12-24/z_image_turbo_bf16_42_00001.png"]
}
```

The input `info_json` takes the same keys and replaces what was read from the workflow. **KDX Info Collector** (KDX Loaders)
and `sweep_info` of **KDX KSampler** (KDX Sweep) fit there.

## Limits

- With several samplers, the one that starts from noise is described, not the refining passes after it.
- Nodes inside unknown packs are recognised by their input names; a loader that hides its file name is not found.
- `Civitai without workflow` and JPEG put the LoRA strength into the prompt as `<lora:name:0.8>`; there is no other place.
- ComfyUI started with `--disable-metadata` writes none, whatever the node says.
- Checked with Civitai's own reader (`@civitai/generation-metadata` 0.5.4), not with an upload to the site.

## Where things are

Hashes are kept in `ComfyUI/user/kdx_image_saver/hashes.json`. A file is read again only after it changed. Hashes that a
download manager left next to the model (`.sha256`, `.civitai.info`, `.metadata.json`) are used. Nothing is sent anywhere.

## License

MIT, see [LICENSE](LICENSE).
