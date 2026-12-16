# SECourses Cutout Studio V1.0: AI Background Remover for Pictures and Video

**SECourses Cutout Studio** removes backgrounds from pictures and videos, keeps only the objects you choose, keys
green and blue screens and exports masks and datasets, locally on your own NVIDIA GPU from 8 GB, on Windows and Linux.
Built for paid work: product photos and videos for online shops, ads and social media reels, YouTube and course
videos, real estate and car dealer clips, game and anime assets, VFX rotoscoping and AI dataset preparation.

- **Pictures:** Bria **RMBG-3.0** (8B matting model, INT8 ConvRot), RMBG-2.0, **BEN3** (hair, fur and sheer
  veils), the whole **BiRefNet** family (General, HR, HR Matting, Dynamic, Portrait, Lite, Lucida, ToonOut and more)
  and the **BiRefNet-V2** specialists (thin structures, camouflage), single pictures or whole folder trees.
- **Video background removal:** Bria **VRMBG-3.0** (steady edges, no clicks), **Matting Anything 2** (hair-level
  soft edges), **CorridorKey** (green and blue screen keyer) or any picture model frame by frame; transparent WebM,
  ProRes 4444, green screen MP4 and mask video, with the original sound.
- **Object Studio (Meta SAM 3.1):** find any object by words, clicks, a box or an example; keep, count, label, blur
  or pixelate (faces, number plates), colour splash, spotlight, cut out, new background; masks, COCO and YOLO-seg.
- **Motion Capture (GEM-X or FlowHMR):** a video of people becomes a 77-joint skeleton animation (body and fingers) with foot and
  palm contact cleanup and face expressions (ARKit 52); FBX, BVH, Unreal Engine 5 Manny / Quinn, animated GLB.
- A job queue, presets, VRAM presets for 8 to 32 GB cards and models that download themselves (SHA-256 verified).

*Formerly SECourses RMBG Pro (V1 to V12) and the SECourses BiRefNet HR app: same installers, same update path.*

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
- Object Studio (SAM 3.1): find objects by words, clicks, a box or an example; highlight, cut out, remove, blur or pixelate,
  colour splash, spotlight, new background; Matting Anything 2 soft edges; per-object masks, cut-outs, 16-bit ID
  map, JSON, COCO, YOLO-seg and counts for pictures, folders and videos.
- Green Screen Keyer (CorridorKey): colour, SAM 3.1 subject, AI matte or your own matte as the hint; despill,
  despeckle, refiner; straight, premultiplied and 16-bit alpha outputs; pictures, folders and videos.
- Motion Capture: SAM 3.1 follows the people you describe, GEM-X or FlowHMR reconstructs their 3D motion (fixed
  camera, up to 60 s per run); smoothing, foot / palm lock, no-drift, hip height, floor and origin placement, 24-60 fps
  exports; FBX (T / A / bind rest pose), BVH, UE5 Manny / Quinn FBX, animated GLB shown in a 3D viewer, Live Link Face
  CSV, preview video.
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
