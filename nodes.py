# SPDX-License-Identifier: Apache-2.0
"""StrideAR text-to-video node. It calls the installed `stridear` package through its Python interface (StrideAR README,
"Use from Python") and changes nothing inside it."""
import gc
import importlib.metadata
import logging
import os
import time
import types

import comfy.model_management as mm
import comfy.utils
import folder_paths
import torch

FPS = 16.0
HIGH_VRAM_GIB = 75    # an "80 GB" H100 reports about 79.6 GiB
_loaded = None        # (weights, low_vram, backbone, loaded models): one model set stays loaded between runs
_load_count = 0
MIN_STRIDEAR = (0, 2, 0)            # the Krea node
MIN_STRIDEAR_LONGLIVE = (0, 3, 0)   # the LongLive node: the first version with LongLive's block_callback
MISSING_PACKAGE = (
    "StrideAR needs the `stridear` package, and ComfyUI-Manager does not install it because it pins exact library "
    "versions, including torch. In a separate Python environment, from the ComfyUI folder, run:\n"
    '    pip install -r requirements.txt "stridear[krea] @ git+https://github.com/statite-ai/StrideAR"\n'
    "(for the LongLive node: stridear[longlive], in its own environment), then restart ComfyUI. "
    "Full steps: https://github.com/statite-ai/ComfyUI-StrideAR#install"
)
OLD_PACKAGE = (
    "This StrideAR node needs `stridear` {needed} or newer, and version {found} is installed. In the Python environment "
    "ComfyUI runs in, run:\n"
    '    pip install --upgrade "stridear[{extra}] @ git+https://github.com/statite-ai/StrideAR"\n'
    "then restart ComfyUI."
)


def _stridear_problem(minimum=MIN_STRIDEAR, extra="krea"):
    """None when a new enough `stridear` is installed, otherwise the message to show."""
    try:
        found = importlib.metadata.version("stridear")
    except importlib.metadata.PackageNotFoundError:
        return MISSING_PACKAGE
    numbers = []
    for part in found.split(".")[:3]:
        digits = part[:len(part) - len(part.lstrip("0123456789"))]   # "0rc1" -> "0"
        numbers.append(int(digits or 0))
    if tuple(numbers) < minimum:
        return OLD_PACKAGE.format(found=found, needed=".".join(map(str, minimum)), extra=extra)
    return None


if _stridear_problem():
    logging.warning(_stridear_problem())


def _pinned(tensor):
    cpu = tensor.to("cpu")
    try:
        return cpu.pin_memory()
    except RuntimeError:  # the machine does not allow this much pinned memory; plain RAM only copies slower
        return cpu


class _Swap:
    """Keeps a module's weights in pinned RAM and copies them to the GPU only while the module is active.

    Weights never change during generation, so eviction drops the GPU copy instead of copying it back. Modules in the
    same group are exclusive: activating one evicts the others.
    """

    def __init__(self, module, group=()):
        self.module, self.group, self.active = module, group, False
        self.params = {}
        self.buffers = {}
        with torch.inference_mode(False):
            for m in module.modules():
                for p in m._parameters.values():
                    if p is not None and id(p) not in self.params:
                        self.params[id(p)] = (p, _pinned(p.data))
                        p.data = self.params[id(p)][1]
                for b in m._buffers.values():
                    if b is not None:
                        self.buffers[id(b)] = b
                        b.data = b.data.to("cpu")
        torch.cuda.empty_cache()

    def activate(self):
        for other in self.group:
            if other is not self:
                other.evict()
        if self.active:
            return
        with torch.inference_mode(False):  # hooks fire inside the session's inference_mode
            for p, cpu in self.params.values():
                p.data = cpu.to("cuda", non_blocking=True)
            for b in self.buffers.values():
                b.data = b.data.to("cuda")
        self.active = True

    def evict(self):
        if not self.active:
            return
        with torch.inference_mode(False):
            for p, cpu in self.params.values():
                p.data = cpu
            for b in self.buffers.values():
                b.data = b.data.to("cpu")
        self.active = False
        torch.cuda.empty_cache()


def _exclusive(modules):
    """Offload `modules` so that calling one moves it to the GPU and moves the others out."""
    group = []
    for module in modules:
        swap = _Swap(module, group)
        group.append(swap)
        module.register_forward_pre_hook(lambda _m, _args, s=swap: s.activate())
    return group


def _free():
    global _loaded
    _loaded = None
    gc.collect()
    torch.cuda.empty_cache()


def _load_krea(weights, low_vram):
    from stridear.model_krea import Models
    # The text encoder only encodes the prompt, so it never stays on the GPU. With offload the transformers are loaded
    # into RAM as well and only the active one is copied to the GPU.
    models = Models(weights, transformer_device="cpu" if low_vram else "cuda", text_encoder_device="cpu")
    t5_swap = _Swap(models.text_encoder)
    for wrapper in (models.target, models.drafter):
        for block in wrapper.model.blocks:  # loading fused these into to_qkv and forward only reads to_qkv
            del block.self_attn.q, block.self_attn.k, block.self_attn.v
    torch.cuda.empty_cache()
    if low_vram:
        _exclusive([models.target, models.drafter])
    return types.SimpleNamespace(models=models, t5_swap=t5_swap, embeds=(None, None))   # embeds: (prompt, its embeddings)


def _load_longlive(weights):
    from stridear.model_longlive import LongLiveStrideAR, Models
    return LongLiveStrideAR(Models(weights))   # one KV cache shared by the 4-step and 2-step models


def _model(weights, low_vram, backbone="krea"):
    global _loaded, _load_count
    key = (weights, low_vram, backbone)
    if _loaded and _loaded[:3] == key:
        return _loaded[3]
    _free()
    _load_count += 1
    logging.info(f"StrideAR load #{_load_count}: {backbone}, {weights}, low_vram_offload={low_vram}")
    model = _load_longlive(weights) if backbone == "longlive" else _load_krea(weights, low_vram)
    _loaded = (*key, model)
    return model


def _generate(model, prompt, anchors, blocks, seed, tick):
    from stridear.model_krea import StrideARSession
    if model.embeds[0] != prompt:
        start = time.perf_counter()
        model.t5_swap.activate()
        embeds = model.models.encode_prompts([prompt])[prompt]
        model.t5_swap.evict()
        model.embeds = (prompt, embeds)
        logging.info(f"StrideAR prompt encoded in {time.perf_counter() - start:.3f} s")
    frames = []

    def on_frames(pixels, event):  # same conversion as stridear.cli.run and write_mp4
        event.synchronize()
        frames.append(pixels.cpu().add_(1.0).mul_(0.5).clamp_(0.0, 1.0))

    session = StrideARSession(model.models, prompt, seed, blocks, anchors, prompt_embeds=model.embeds[1],
                              frame_callback=on_frames)
    for _ in range(blocks):
        session.generate_block()
        tick()
    return (torch.cat(frames, dim=1)[0].permute(0, 2, 3, 1) * 255).to(torch.uint8), session.all_latents


def _generate_longlive(engine, prompt, anchors, blocks, seed, tick):
    """Returns (uint8 frames [N, 720, 1280, 3], latents, seconds per block)."""
    latents, frames, block_seconds = engine.generate(prompt, anchors, blocks, seed, block_callback=lambda block: tick(block.index + 1))
    return torch.from_numpy(frames), latents, block_seconds


WEIGHTS_ROOT = os.path.join(folder_paths.models_dir, "stridear")
folder_paths.add_model_folder_path("stridear", WEIGHTS_ROOT, is_default=True)
# Weights downloaded under the old name (models/specar, or a `specar` entry in extra_model_paths.yaml) are still found.
folder_paths.add_model_folder_path("stridear", os.path.join(folder_paths.models_dir, "specar"))
for _old in folder_paths.get_folder_paths("specar") if "specar" in folder_paths.folder_names_and_paths else []:
    folder_paths.add_model_folder_path("stridear", _old)


def _weights_dirs():
    """Weights folders by name, from every models/stridear path (including extra_model_paths.yaml); the first path wins."""
    dirs = {}
    for root in folder_paths.get_folder_paths("stridear"):
        if os.path.isdir(root):
            with os.scandir(root) as entries:
                for entry in entries:
                    # A symlinked folder counts: only someone with access to this machine can create one. A broken
                    # link is skipped.
                    if entry.is_dir():
                        dirs.setdefault(entry.name, entry.path)
    return dirs


def _weights_choices(default="krea"):
    # The default folder is always listed so a missing download gets a clear error.
    return [default] + sorted(set(_weights_dirs()) - {default})


def _weights_path(name, backbone="krea"):
    # Only a folder found by _weights_dirs reaches the loader, so a typed path or network share never does.
    path = _weights_dirs().get(name)
    if path is None:
        if name != backbone:
            raise ValueError(f"Unknown StrideAR weights {name!r}; pick a folder under models/stridear")
        path = os.path.join(WEIGHTS_ROOT, backbone)
        flags = f"--backbone {backbone} --all" if backbone == "krea" else f"--backbone {backbone}"
        raise FileNotFoundError(f"No weights in {path}. Run: stridear download {flags} --weights {path}")
    return path


class StrideARGenerate:
    CATEGORY = "StrideAR"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")

    @classmethod
    def INPUT_TYPES(cls):
        small_gpu = torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < HIGH_VRAM_GIB * 2**30
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": "A papercraft coral reef full of colorful fish"}),
            "k": ("INT", {"default": 7, "min": 1, "max": 999, "display_name": "k (quality)", "tooltip": "How much of the video the large model generates. Higher is slower; 2 is the fastest setting."}),
            "seconds": ("FLOAT", {"default": 26.6, "min": 0.5, "max": 600.0, "step": 0.1, "tooltip": "Video length, rounded to the nearest 0.75 s. 26.6 is the tested length."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
            "weights": (_weights_choices(), {"default": "krea", "tooltip": "A folder under models/stridear."}),
            "keep_loaded": ("BOOLEAN", {"default": True, "tooltip": "Keep the models loaded for the next run."}),
            "low_vram_offload": ("BOOLEAN", {"default": small_gpu, "tooltip": "Keep only the active model on the GPU."}),
        }}

    def generate(self, prompt, k, seconds, seed, weights, keep_loaded, low_vram_offload):
        problem = _stridear_problem()
        if problem:
            raise RuntimeError(problem)
        from stridear import blocks_for_seconds, uniform_k
        if not prompt.strip():
            raise ValueError("StrideAR needs a prompt")
        blocks = blocks_for_seconds("krea", seconds)
        k = min(k, blocks)  # a short video has fewer blocks than k
        anchors = uniform_k(k, blocks)
        weights = _weights_path(weights)

        mm.unload_all_models()
        torch.cuda.empty_cache()
        bar = comfy.utils.ProgressBar(blocks)

        def tick():
            bar.update(1)
            mm.throw_exception_if_processing_interrupted()

        # ComfyUI runs nodes under inference_mode. The stridear CLI loads and sets up with gradients off instead, and
        # tensors made under inference_mode cannot be changed in place later, so match the CLI here.
        with torch.inference_mode(False), torch.no_grad():
            model = _model(weights, low_vram_offload)
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            frames, latents = _generate(model, prompt, anchors, blocks, seed, tick)
            elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**30
        logging.info(f"StrideAR: {len(frames)} frames, k={k}, seed={seed}, generated in {elapsed:.1f} s, "
              f"peak GPU memory {peak:.1f} GiB, loads so far {_load_count}")
        del model, latents
        if keep_loaded:
            torch.cuda.empty_cache()
        else:
            _free()
        return (frames.float() / 255.0, FPS)


class StrideARGenerateLongLive:
    """LongLive-2.0 5B: the 4-step model generates k blocks spread over the video, the 2-step model the rest, through
    one shared KV cache. 1280x720 at 24 fps; a block is 32 frames."""
    CATEGORY = "StrideAR"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "fps")
    FPS = 24.0

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": "A papercraft coral reef full of colorful fish"}),
            "k": ("INT", {"default": 2, "min": 1, "max": 999, "display_name": "k (quality)", "tooltip": "How many blocks the 4-step model generates. Higher is slower; 2 is the fastest setting."}),
            "seconds": ("FLOAT", {"default": 31.9, "min": 1.2, "max": 600.0, "step": 0.1, "tooltip": "Video length, rounded to whole blocks of 32 frames (1.33 s). 15.9 and 31.9 are the tested lengths."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
            "weights": (_weights_choices("longlive"), {"default": "longlive", "tooltip": "A folder under models/stridear."}),
            "keep_loaded": ("BOOLEAN", {"default": True, "tooltip": "Keep the models loaded for the next run."}),
        }}

    def generate(self, prompt, k, seconds, seed, weights, keep_loaded):
        problem = _stridear_problem(MIN_STRIDEAR_LONGLIVE, "longlive")
        if problem:
            raise RuntimeError(problem)
        from stridear import blocks_for_seconds, uniform_k
        if not prompt.strip():
            raise ValueError("StrideAR needs a prompt")
        blocks = blocks_for_seconds("longlive", seconds)
        k = min(k, blocks)  # a short video has fewer blocks than k
        anchors = uniform_k(k, blocks)
        weights = _weights_path(weights, "longlive")

        mm.unload_all_models()
        torch.cuda.empty_cache()
        bar = comfy.utils.ProgressBar(blocks)

        def tick(done):  # blocks finished so far, from stridear.Block.index
            bar.update_absolute(done)
            mm.throw_exception_if_processing_interrupted()

        with torch.inference_mode(False), torch.no_grad():  # as in the Krea node: match the stridear CLI
            engine = _model(weights, False, "longlive")
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            frames, latents, block_seconds = _generate_longlive(engine, prompt, anchors, blocks, seed, tick)
            elapsed = time.perf_counter() - start
        diffusion = sum(block_seconds)
        peak = torch.cuda.max_memory_allocated() / 2**30
        logging.info(f"StrideAR LongLive: {len(frames)} frames, k={k}, seed={seed}, diffusion {diffusion:.1f} s "
                     f"({len(frames) / diffusion:.1f} fps), with VAE decode {elapsed:.1f} s, peak GPU memory {peak:.1f} GiB, "
                     f"loads so far {_load_count}")
        del engine, latents
        if keep_loaded:
            torch.cuda.empty_cache()
        else:
            _free()
        return (frames.float().div_(255.0), self.FPS)


class SpecARGenerate(StrideARGenerate):
    """Old node id, kept so saved workflows still load; hidden from the node menu."""
    DEPRECATED = True


NODE_CLASS_MAPPINGS = {"StrideARGenerate": StrideARGenerate, "StrideARGenerateLongLive": StrideARGenerateLongLive,
                       "SpecARGenerate": SpecARGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {"StrideARGenerate": "StrideAR Generate", "StrideARGenerateLongLive": "StrideAR Generate (LongLive 2.0)",
                              "SpecARGenerate": "StrideAR Generate (old SpecAR id)"}
