# SECourses RMBG Pro (V12)

Background removal with **RMBG-3.0** (Bria's 8B image-editing matting model) and the whole **BiRefNet** family
(RMBG-2.0, BiRefNet General / HR / Dynamic / Matting / Portrait / Lite, Lucida, ToonOut and the paper checkpoints),
with INT8 ConvRot acceleration, batch folders, video, a persistent job queue and a modern Gradio 6 interface.
V12 adds the video models **Bria VRMBG-3.0**, **Meta SAM 3.1**, **Matting Anything 2** and **CorridorKey**, a
**SAM 3.1 Studio** tab and a **Green Screen Keyer** tab.

Patreon post, installers and full guide: https://www.patreon.com/posts/121679760

## Highlights

- **RMBG-3.0 INT8 ConvRot**: about 2x faster than BF16 with mattes practically identical to BF16; runs on 8 GB
  GPUs by streaming transformer blocks from RAM, fully on the GPU from 24 GB.
- **BiRefNet family** with CUDA graphs, fused attention and INT8 ConvRot (Swin linears).
- Instant background swaps (transparent, colour, image, blur) and edge refinement on the cached matte, no re-run.
- Batch: multiple files or whole folder trees (mirrored output, skip already processed).
- Video engines: VRMBG-3.0 (automatic video matting, steady edges), Matting Anything 2 (soft hair-level alpha that
  follows chosen subjects), CorridorKey (green / blue screen) or the per-frame image model. SAM 3.1 keeps only the
  subject you pick (everything, by text or by clicks and a box). Trim, Try 3 s preview, scene-cut reset, encoding
  options (codec, quality, custom FFmpeg arguments).
- Video outputs: transparent WebM, ProRes 4444 with alpha, green screen, mask video, PNG frames, original audio kept.
- SAM 3.1 Studio: find objects by words, clicks, a box or an example; highlight, cut out, remove, blur or pixelate,
  colour splash, spotlight, new background; Matting Anything 2 soft edges; per-object masks, cut-outs, 16-bit ID
  map, JSON, COCO, YOLO-seg and counts for pictures, folders and videos.
- Green Screen Keyer (CorridorKey): colour, SAM 3.1 subject, AI matte or your own matte as the hint; despill,
  despeckle, refiner; straight, premultiplied and 16-bit alpha outputs; pictures, folders and videos.
- Compare models side by side on your own image.
- Queue: add as many jobs as you like; they run in a separate GPU worker and survive restarts. Cancel or force stop.
- Presets (built-in and your own), VRAM presets for 8 to 32 GB cards, light and dark theme.
- Models download automatically on first use: multi-connection, resumable, SHA-256 verified.
- Your own BiRefNet checkpoints (.safetensors / .pth) in `pretrained_models/custom` appear as "Custom: name".

## Install

Windows: run `Windows_Install_or_Update.bat`, then `Windows_Start_App.bat` (both are in the Patreon zip).
Linux / RunPod / SimplePod / Massed Compute: see the instruction files in the zip.
Requirements: Python 3.12, Git, FFmpeg, an NVIDIA GPU with a recent driver (CUDA 13 wheels).

## Command line

```
python App_HQ.py [--share] [--server 0.0.0.0] [--port 7860] [--offline] [--allowed_paths D:/a,E:/b] [--no-browser]
python -m rmbg_app.download_models [--all]
```

Model architecture code for BiRefNet comes from https://github.com/ZhengPeng7/BiRefNet; RMBG-3.0, RMBG-2.0 and
VRMBG-3.0 are by Bria AI (https://huggingface.co/briaai); SAM 3.1 is by Meta
(https://huggingface.co/facebook/sam3.1); Matting Anything 2 is by Chenyi Zhang et al.
(https://github.com/ChenyiZhang007/Matting-Anything-2); CorridorKey comes from
https://github.com/nikopueringer/CorridorKey.
