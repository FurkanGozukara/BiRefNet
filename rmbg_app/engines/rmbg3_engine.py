"""RMBG-3.0 engine: FIBO-2 DiT (4 steps) + Qwen3-VL-4B prompt/image encoder + FLUX.2 VAE.

Staged execution so a batch can run with only one big model on the GPU at a time:
  1. prepare: exact-size resize to a ~1 MP size divisible by 16 (no centre crop, so the matte maps back exactly)
  2. encode: Qwen3-VL sees the image (<= 768 px) with the fixed matte instruction -> prompt embeddings
  3. denoise: 4 flow-matching steps of the DiT with the image's VAE latents as context
  4. decode: VAE decode -> grey matte -> resized back to the source size

Precision: the DiT and the language half of Qwen3-VL can run as INT8 ConvRot (comfy_kitchen W8A8 GEMMs);
the vision tower, embedders, modulation and output layers stay BF16.
"""
from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image

from . import int8_convrot as q8


def _quiet_libraries():
    """Keep the console readable: diffusers / transformers info notices (dtype hints, experimental attention API)
    are not actionable for app users; errors still print."""
    try:
        from diffusers.utils import logging as dl

        dl.set_verbosity_error()
    except Exception:
        pass
    try:
        from transformers.utils import logging as tl

        tl.set_verbosity_error()
    except Exception:
        pass


_quiet_libraries()

INSTRUCTION = (
    "Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the "
    "background to black. Produce soft, anti-aliased grayscale gradients at the edges of the "
    "subject to represent fine details and transparency."
)
PROMPT = json.dumps({"edit_instruction": INSTRUCTION})
FFN_PAD = 9728  # FIBO-2 FFN hidden 9536 padded to a multiple of 256 (zero rows/cols: exact)

ProgressFn = Optional[Callable[[str, float], None]]


class Cancelled(Exception):
    pass


@dataclass
class RMBG3Paths:
    transformer: str              # diffusers folder (bf16) or INT8 .safetensors file
    transformer_config: str       # folder holding config.json for the DiT
    text_encoder: str             # folder (bf16) or INT8 .safetensors file
    text_encoder_config: str      # folder holding config.json for Qwen3-VL
    vae: str                      # folder (config + weights) or a .safetensors file
    processor: str                # Qwen3-VL processor folder
    scheduler: str                # folder with scheduler_config.json
    vae_config: str = ""          # folder holding the VAE config.json when `vae` is a file


def paths_from_models_dir(models_dir: str, dit: str = "int8", te: str = "int8") -> "RMBG3Paths":
    root = os.path.join(models_dir, "rmbg3")
    cfg = os.path.join(root, "config")
    return RMBG3Paths(
        transformer=os.path.join(root, "rmbg3_dit_int8_convrot.safetensors" if dit == "int8" else "rmbg3_dit_bf16.safetensors"),
        transformer_config=os.path.join(cfg, "transformer"),
        text_encoder=os.path.join(root, "qwen3vl4b_te_int8_convrot.safetensors" if te == "int8" else "qwen3vl4b_te_bf16.safetensors"),
        text_encoder_config=os.path.join(cfg, "text_encoder"),
        vae=os.path.join(root, "flux2_vae.safetensors"), vae_config=os.path.join(cfg, "vae"),
        processor=os.path.join(cfg, "processor"), scheduler=os.path.join(cfg, "scheduler"))


@dataclass
class RMBG3Options:
    steps: int = 4
    megapixels: float = 1.0       # target area; the model was trained around 1 MP
    seed: int = 0
    attention: str = "auto"       # auto | sage | cudnn | native
    residency: str = "auto"       # auto | all_gpu | swap_text_encoder | offload_blocks
    blocks_on_gpu: int = -1       # with offload_blocks: DiT blocks kept on the GPU (-1 = automatic)
    vram_budget_gb: float = 0.0   # 0 = measure free VRAM; >0 = plan as if the GPU had this much (VRAM presets)
    encode_chunk: int = 16        # images encoded per text-encoder pass when the encoder is swapped


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def pick_size(width: int, height: int, megapixels: float = 1.0) -> tuple[int, int]:
    """Nearest size with the source aspect ratio, area ~megapixels, both sides divisible by 16."""
    area = megapixels * 1024 * 1024
    ar = width / height
    h = math.sqrt(area / ar)
    w = h * ar
    w16 = max(64, int(round(w / 16)) * 16)
    h16 = max(64, int(round(h / 16)) * 16)
    return w16, h16


def pad_ffn_state_dict(sd: dict, prefix_filter=("layers.", "noise_refiner.", "perceiver.")) -> dict:
    """Zero-pad FFN w1/w3 rows and w2 columns from 9536 to 9728 (pure BF16 tensors only)."""
    out = dict(sd)
    for k, v in sd.items():
        if not k.startswith(prefix_filter) or v.dim() != 2:
            continue
        if (k.endswith(("feed_forward.w1.weight", "feed_forward.w3.weight", "ffn.w1.weight", "ffn.w3.weight"))
                and v.shape[0] == 9536):
            out[k] = torch.cat([v, v.new_zeros(FFN_PAD - 9536, v.shape[1])], 0)
        elif k.endswith(("feed_forward.w2.weight", "ffn.w2.weight")) and v.shape[1] == 9536:
            out[k] = torch.cat([v, v.new_zeros(v.shape[0], FFN_PAD - 9536)], 1)
    return out


def pad_ffn_modules(model: torch.nn.Module) -> int:
    """Resize FFN Linear modules (meta or real) to the padded width so padded weights load."""
    n = 0
    for name, mod in list(model.named_modules()):
        for attr, axis in (("w1", 0), ("w3", 0), ("w2", 1)):
            lin = getattr(mod, attr, None)
            if not isinstance(lin, torch.nn.Linear):
                continue
            if axis == 0 and lin.out_features == 9536:
                new = torch.nn.Linear(lin.in_features, FFN_PAD, bias=lin.bias is not None,
                                      device=lin.weight.device, dtype=lin.weight.dtype)
            elif axis == 1 and lin.in_features == 9536:
                new = torch.nn.Linear(FFN_PAD, lin.out_features, bias=lin.bias is not None,
                                      device=lin.weight.device, dtype=lin.weight.dtype)
            else:
                continue
            setattr(mod, attr, new)
            n += 1
    return n


def transformer_quant_select(name: str, lin: torch.nn.Linear) -> bool:
    """Default INT8 policy for the DiT: attention and FFN Linears of the repeated stacks."""
    if "adaLN" in name or name.startswith(("x_embedder", "t_embedder", "final_layer", "cap_embedder")):
        return False
    return name.startswith(("layers.", "noise_refiner.", "perceiver.")) and lin.in_features >= 1024


def text_encoder_quant_select(name: str, lin: torch.nn.Linear) -> bool:
    return name.startswith("model.language_model.layers.")


class _TextEncoderWrapper(torch.nn.Module):
    """Runs Qwen3-VL for hidden states only (skips the LM head over every position)."""

    def __init__(self, te):
        super().__init__()
        self.te = te

    @property
    def dtype(self):
        return self.te.dtype

    @property
    def device(self):
        return self.te.device

    def forward(self, **kw):
        kw.pop("output_hidden_states", None)
        return self.te.model(**kw, output_hidden_states=True)


class RMBG3Engine:
    def __init__(self, paths: RMBG3Paths, device: str = "cuda", log: Callable[[str], None] = print):
        self.paths = paths
        self.device = torch.device(device)
        self.log = log
        self.transformer = None
        self.text_encoder = None
        self.vae = None
        self.processor = None
        self.scheduler = None
        self.pipe = None
        self.attention = None
        self.timings: dict = {}
        self.plan = None
        self._swapper = None
        self._te_slot = None
        self._warm = False

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _is_quantized(sd: dict) -> bool:
        return any(k.endswith(".comfy_quant") for k in sd)

    def _load_transformer(self):
        from accelerate import init_empty_weights
        from diffusers import BriaFibo2Transformer2DModel
        from safetensors.torch import load_file

        p = self.paths.transformer
        t0 = time.time()
        cfg = BriaFibo2Transformer2DModel.load_config(self.paths.transformer_config)
        with init_empty_weights(include_buffers=False):
            model = BriaFibo2Transformer2DModel.from_config(cfg)
        sd = load_file(p)
        quant = self._is_quantized(sd)
        if any(k.endswith("feed_forward.w2.weight") and v.shape[-1] == FFN_PAD for k, v in sd.items()):
            pad_ffn_modules(model)
        if not quant:
            sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()}
        q8.load_quantized(model, sd, compute_dtype=torch.bfloat16, strict=True, assign=True)
        q8.set_compute_dtype(model, torch.bfloat16)
        model.eval().requires_grad_(False)
        self.log(f"[RMBG-3] transformer loaded in {time.time() - t0:.1f}s ({'INT8 ConvRot' if quant else 'BF16'})")
        return model

    def _load_text_encoder(self):
        from accelerate import init_empty_weights
        from safetensors.torch import load_file
        from transformers import AutoConfig, Qwen3VLForConditionalGeneration

        p = self.paths.text_encoder
        t0 = time.time()
        cfg = AutoConfig.from_pretrained(self.paths.text_encoder_config)
        with init_empty_weights(include_buffers=False):
            model = Qwen3VLForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16)
        sd = load_file(p)
        quant = self._is_quantized(sd)
        if "lm_head.weight" not in sd:
            sd["lm_head.weight"] = sd["model.language_model.embed_tokens.weight"]
        if not quant:
            sd = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in sd.items()}
        q8.load_quantized(model, sd, compute_dtype=torch.bfloat16, strict=False, assign=True)
        model.eval().requires_grad_(False)
        self.log(f"[RMBG-3] text encoder loaded in {time.time() - t0:.1f}s ({'INT8 ConvRot' if quant else 'BF16'})")
        return model

    def _load_vae(self):
        from diffusers import AutoencoderKLFlux2
        from safetensors.torch import load_file

        if os.path.isfile(self.paths.vae):
            cfg = AutoencoderKLFlux2.load_config(self.paths.vae_config)
            vae = AutoencoderKLFlux2.from_config(cfg)
            vae.load_state_dict(load_file(self.paths.vae))
            vae = vae.to(torch.bfloat16)
        else:
            vae = AutoencoderKLFlux2.from_pretrained(self.paths.vae, torch_dtype=torch.bfloat16)
        return vae.eval().requires_grad_(False)

    def load(self, opts: RMBG3Options):
        from diffusers import BriaFibo2Pipeline, FlowMatchEulerDiscreteScheduler
        from transformers import Qwen3VLProcessor

        if self.pipe is not None:
            return
        if self.device.type != "cuda":
            raise RuntimeError("RMBG-3.0 needs an NVIDIA GPU (CUDA). Use a BiRefNet model on this computer.")
        self.processor = Qwen3VLProcessor.from_pretrained(self.paths.processor)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(self.paths.scheduler)
        self.vae = self._load_vae()
        self.transformer = self._load_transformer()
        if os.environ.get("RMBG3_FAST", "1") != "0":
            from . import fibo2_fast

            fibo2_fast.apply(self.transformer, log=self.log)
        self.text_encoder = self._load_text_encoder()
        self.pipe = BriaFibo2Pipeline(transformer=self.transformer, scheduler=self.scheduler, vae=self.vae,
                                      text_encoder=self.text_encoder, processor=self.processor)
        self.set_attention(opts.attention)

    def set_attention(self, mode: str):
        chosen = "native"
        if mode in ("auto", "sage"):
            try:
                import sageattention  # noqa: F401

                major, _ = torch.cuda.get_device_capability(self.device)
                if major >= 8 or mode == "sage":
                    chosen = "sage"
            except Exception:
                chosen = "native"
        if chosen == "native" and mode in ("auto", "cudnn"):
            chosen = "_native_cudnn"
        try:
            if chosen != "native":
                self.transformer.set_attention_backend(chosen)
        except Exception as exc:
            self.log(f"[RMBG-3] attention backend {chosen} unavailable ({exc}); using PyTorch SDPA")
            chosen = "native"
        self.attention = chosen
        self.log(f"[RMBG-3] attention: {chosen}")

    def unload(self):
        if self._swapper is not None:
            self._swapper.remove()
        self._swapper = self._te_slot = self.plan = None
        self.pipe = self.transformer = self.text_encoder = self.vae = None
        self._warm = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ residency
    @staticmethod
    def _bytes(m) -> int:
        from .offload import module_bytes

        return module_bytes(m) if m is not None else 0

    def _held_on_gpu(self) -> int:
        n = 0
        for m in (self.transformer, self.text_encoder, self.vae):
            if m is None:
                continue
            for t in list(m.parameters()) + list(m.buffers()):
                if t.is_cuda:
                    n += t.numel() * t.element_size()
        return n

    def make_plan(self, opts: RMBG3Options) -> dict:
        blocks = list(self.transformer.layers)
        block_b = max(self._bytes(b) for b in blocks)
        dit_total = self._bytes(self.transformer)
        dit_core = dit_total - sum(self._bytes(b) for b in blocks)
        te_b, vae_b = self._bytes(self.text_encoder), self._bytes(self.vae)
        act = int((2.6 * max(0.25, opts.megapixels) + 0.6) * 2**30)
        if opts.vram_budget_gb > 0:
            budget = int(opts.vram_budget_gb * 2**30) - int(1.0 * 2**30)  # desktop / driver share
        else:
            free, _total = torch.cuda.mem_get_info(self.device)
            budget = free + self._held_on_gpu() - int(0.5 * 2**30)
        mode = opts.residency
        resident_blocks = len(blocks)
        if mode == "auto":
            if dit_total + te_b + vae_b + act <= budget:
                mode = "all_gpu"
            elif dit_total + vae_b + act <= budget:
                mode = "swap_text_encoder"
            else:
                mode = "offload_blocks"
        if mode == "offload_blocks":
            if opts.blocks_on_gpu >= 0:
                resident_blocks = min(len(blocks), opts.blocks_on_gpu)
            else:
                # denoise: core + resident blocks + two streaming buffers + activations
                room = budget - dit_core - vae_b - act - 2 * block_b
                # encode: the swapped-in text encoder shares the GPU with the resident DiT part
                room_enc = budget - dit_core - vae_b - te_b - int(0.7 * 2**30)
                resident_blocks = max(0, min(len(blocks), min(room, room_enc) // block_b))
        return {"mode": mode, "resident_blocks": int(resident_blocks), "blocks": len(blocks),
                "te_on_gpu": mode == "all_gpu", "budget_gb": round(budget / 2**30, 2),
                "dit_gb": round(dit_total / 2**30, 2), "te_gb": round(te_b / 2**30, 2)}

    def apply_plan(self, plan: dict):
        from .offload import BlockSwapper, _Slot

        if self.plan is not None and all(self.plan.get(k) == plan.get(k) for k in ("mode", "resident_blocks")):
            return
        if self._swapper is not None:
            self._swapper.remove()
            self._swapper = None
        dev = self.device
        self.vae.to(dev)
        blocks = list(self.transformer.layers)
        for name, child in self.transformer.named_children():
            if name != "layers":
                child.to(dev)
        for _n, prm in self.transformer.named_parameters(recurse=False):
            prm.data = prm.data.to(dev)
        if plan["mode"] == "offload_blocks" and plan["resident_blocks"] < len(blocks):
            self._swapper = BlockSwapper(blocks, plan["resident_blocks"], dev)
        else:
            for b in blocks:
                b.to(dev)
        if plan["te_on_gpu"]:
            if self._te_slot is not None:
                self._te_slot.activate(dev, torch.cuda.current_stream())
                self._te_slot = None
            self.text_encoder.to(dev)
        elif self._te_slot is None:
            self.text_encoder.to("cpu")
            self._te_slot = _Slot(self.text_encoder, pin=True)
        gc.collect()
        torch.cuda.empty_cache()
        self.plan = plan
        self.log(f"[RMBG-3] memory plan: {plan}")

    # ------------------------------------------------------------------ stages
    @torch.inference_mode()
    def encode(self, te_images: List[Image.Image]):
        wrapper = _TextEncoderWrapper(self.text_encoder)
        embeds, mask = self.pipe._get_qwen_prompt_embeds(
            wrapper, self.processor, [PROMPT], image=te_images, device=self.device,
            max_sequence_length=self.pipe.tokenizer_max_length,
            prompt_template=self.pipe.prompt_template_encode,
            hidden_states_layers=self.pipe.text_encoder_out_layers)
        return embeds, mask

    @torch.inference_mode()
    def denoise(self, embeds, mask, vae_images, width, height, opts: RMBG3Options, step_cb=None):
        from diffusers.pipelines.bria_fibo2.pipeline_bria_fibo2 import calculate_shift, retrieve_timesteps

        pipe = self.pipe
        if mask is not None and bool(mask.all()):
            mask = None
        gen = torch.Generator(self.device).manual_seed(int(opts.seed))
        latents = pipe.prepare_latents(embeds.shape[0], self.transformer.config.in_channels, height, width,
                                       self.device, gen, None)
        image_latents = pipe.prepare_image_latents(vae_images, latents.shape[0], self.device, torch.bfloat16)
        patch = self.transformer.config.patch_size
        seq = (latents.shape[2] // patch) * (latents.shape[3] // patch)
        sc = self.scheduler.config
        mu = calculate_shift(seq, sc.base_image_seq_len, sc.max_image_seq_len, sc.base_shift, sc.max_shift)
        sigmas = np.linspace(1.0, 1 / opts.steps, opts.steps)
        timesteps, _ = retrieve_timesteps(self.scheduler, opts.steps, self.device, sigmas=sigmas, mu=mu)
        for i, t in enumerate(timesteps):
            noise = self.transformer(hidden_states=latents.to(torch.bfloat16), timestep=t.expand(latents.shape[0]) / 1000,
                                     encoder_hidden_states=embeds, encoder_attention_mask=mask,
                                     context_latents=image_latents, return_dict=False)[0].float()
            latents = self.scheduler.step(noise, t, latents, return_dict=False)[0]
            if step_cb:
                step_cb(i + 1, len(timesteps))
        return latents

    @torch.inference_mode()
    def decode(self, latents) -> torch.Tensor:
        pipe = self.pipe
        lat = pipe._patchify_latents(latents)
        mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
        scale = (1 / torch.sqrt(self.vae.bn.running_var + self.vae.config.batch_norm_eps)).view(1, -1, 1, 1)
        lat = lat / scale.to(lat.device, lat.dtype) + mean
        lat = pipe._unpatchify_latents(lat)
        img = self.vae.decode(lat.to(self.vae.dtype), return_dict=False)[0]  # [-1, 1], B x 3 x H x W
        return ((img.float().clamp(-1, 1) + 1) / 2).mean(dim=1)             # channel mean = grey matte

    def _prepare(self, src: Image.Image, opts: RMBG3Options):
        src = src.convert("RGB")
        w, h = pick_size(src.width, src.height, opts.megapixels)
        work = src.resize((w, h), Image.LANCZOS) if (w, h) != src.size else src
        vae_images, te_images = self.pipe.image_processor.preprocess(
            [work], height=h, width=w, mask=None, area=w * h,
            text_encoder_image_size=self.pipe.text_encoder_image_size)
        return src.size, (w, h), vae_images, te_images

    @torch.inference_mode()
    def warmup(self, opts: RMBG3Options):
        """One tiny run so the first real image does not pay CUDA / kernel start-up costs."""
        if self._warm:
            return
        t0 = time.time()
        img = Image.new("RGB", (512, 512), (128, 128, 128))
        o = RMBG3Options(**{**opts.__dict__, "megapixels": 0.25, "steps": 1})
        self.predict([img], o, _warmup=True)
        self._warm = True
        self.log(f"[RMBG-3] warm-up done in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------ public
    @torch.inference_mode()
    def predict(self, images: Sequence[Image.Image], opts: RMBG3Options, progress: ProgressFn = None,
                cancel=None, _warmup: bool = False) -> List[np.ndarray]:
        """Return float32 mattes (H, W) in [0, 1] at each source image's size."""
        self.load(opts)
        if not _warmup:
            self.apply_plan(self.make_plan(opts))
        if not _warmup and not self._warm:
            self.warmup(opts)
        dev = self.device
        n = len(images)
        results: List[Optional[np.ndarray]] = [None] * n
        tm = {"encode": 0.0, "denoise": 0.0, "decode": 0.0, "swap": 0.0}
        chunk = n if self.plan["te_on_gpu"] else max(1, int(opts.encode_chunk))
        for c0 in range(0, n, chunk):
            idxs = list(range(c0, min(n, c0 + chunk)))
            prepared = {}
            # stage 1: encode the chunk (the text encoder visits the GPU once per chunk when it is swapped)
            if self._te_slot is not None:
                _sync(); ts = time.time()
                self._te_slot.activate(dev, torch.cuda.current_stream())
                _sync(); tm["swap"] += time.time() - ts
            try:
                for i in idxs:
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()
                    src_size, size, vae_images, te_images = self._prepare(images[i], opts)
                    _sync(); t0 = time.time()
                    embeds, mask = self.encode(te_images)
                    _sync(); tm["encode"] += time.time() - t0
                    prepared[i] = (src_size, size, vae_images, embeds, mask)
                    if progress and not _warmup:
                        progress(f"Encoded {i + 1}/{n}", (i + 0.15) / n)
            finally:
                if self._te_slot is not None:
                    ts = time.time()
                    self._te_slot.release()
                    torch.cuda.empty_cache()
                    tm["swap"] += time.time() - ts
            # stage 2: denoise + decode each image
            for i in idxs:
                src_size, (w, h), vae_images, embeds, mask = prepared.pop(i)

                def step_cb(k, total, i=i):
                    if progress and not _warmup:
                        progress(f"Image {i + 1}/{n}: step {k}/{total}", (i + 0.15 + 0.8 * k / total) / n)
                    if cancel is not None and cancel.is_set():
                        raise Cancelled()

                t0 = time.time()
                lat = self.denoise(embeds, mask, vae_images, w, h, opts, step_cb)
                _sync(); tm["denoise"] += time.time() - t0
                t0 = time.time()
                matte = self.decode(lat)[0]
                _sync(); tm["decode"] += time.time() - t0
                sw, sh = src_size
                if matte.shape[-2:] != (sh, sw):
                    matte = torch.nn.functional.interpolate(matte[None, None], size=(sh, sw), mode="bicubic",
                                                            align_corners=False)[0, 0]
                results[i] = matte.clamp(0, 1).cpu().numpy().astype(np.float32)
                del embeds, lat
        if not _warmup:
            self.timings = tm
        return results  # type: ignore[return-value]
