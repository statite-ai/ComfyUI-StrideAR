# ComfyUI-StrideAR

Runs [StrideAR](https://github.com/statite-ai/StrideAR) text-to-video in ComfyUI. It adds two nodes, **StrideAR Generate**
(Krea Realtime 14B) and **StrideAR Generate (LongLive 2.0)** (LongLive-2.0 5B), and calls the installed `stridear` package.

Project page: [statite.ai/stridear](https://statite.ai/stridear/) · Paper: [PDF](https://statite.ai/stridear/stridear.pdf) · Earlier preprint: [PDF](https://statite.ai/stridear/specar.pdf) · Code: [statite-ai/StrideAR](https://github.com/statite-ai/StrideAR)

## Install

```bash
git clone https://github.com/comfyanonymous/ComfyUI && cd ComfyUI
python3.11 -m venv .venv-krea && source .venv-krea/bin/activate
pip install -r requirements.txt "stridear[krea] @ git+https://github.com/statite-ai/StrideAR"
git clone https://github.com/statite-ai/ComfyUI-StrideAR custom_nodes/ComfyUI-StrideAR
stridear download --backbone krea --all --weights models/stridear/krea
python main.py
```

`stridear` pins exact library versions, including torch, so use a separate environment. The download is about 46 GB.

This node needs `stridear` 0.2.0 or newer. If you installed an earlier one, upgrade it in the same environment and restart
ComfyUI:

```bash
pip install --upgrade "stridear[krea] @ git+https://github.com/statite-ai/StrideAR"
```

### LongLive 2.0

LongLive needs different library versions from Krea, so it gets its own environment in the same ComfyUI folder:

```bash
python3.11 -m venv .venv-longlive && source .venv-longlive/bin/activate
pip install -r requirements.txt "stridear[longlive] @ git+https://github.com/statite-ai/StrideAR"
stridear download --backbone longlive --weights models/stridear/longlive
python main.py
```

The LongLive node needs `stridear` 0.3.0 or newer (the Krea node works with 0.2.0). The download is about 51 GB. Add
**StrideAR Generate (LongLive 2.0)** from the node menu and connect it to Create Video
and Save Video the same way as in the StrideAR template; there is no LongLive template yet. It makes 1280x720 video at
24 fps, text-to-video only. `k` is the number of blocks the 4-step model generates (default 2), and `seconds` is rounded
to whole blocks of 1.33 s (31.9 s and 15.9 s are the tested lengths).

Measured for a 31.9 s video at k = 2:

| GPU | Attention | Diffusion | With VAE decode | Peak GPU memory |
|---|---|---|---|---|
| H100 | FlashAttention 3 | 21.5 s (35.5 fps) | 68.6 s | 73.9 GiB |
| A100 80 GB | FlashAttention 2 | 55.5 s (13.8 fps) | 148.3 s | 73.8 GiB |

On both GPUs the node's latents matched the `stridear` package's own latents bit for bit for three videos (31.9 s at
k = 2 and k = 5, 15.9 s at k = 2). There is no low-VRAM mode for LongLive.

## Use

1. Open http://127.0.0.1:8188. If ComfyUI runs on a remote GPU machine, first run `ssh -L 8188:127.0.0.1:8188 user@your-gpu-machine` on your own computer.
2. Go to **Templates**, find **ComfyUI-StrideAR** and open **StrideAR**. You can also drag `example_workflows/StrideAR.json` onto the page.
3. Type your prompt in **StrideAR Generate**.

![The StrideAR workflow in ComfyUI](assets/comfyui-workflow.png)

4. Click **Run**. The first run loads the models, which takes about 3 minutes. Later runs start right away.
5. The video plays in **Save Video** and is saved in `output/video`.

![A finished StrideAR video in ComfyUI](assets/comfyui-result.png)

### Settings

| Input | Meaning |
|---|---|
| `prompt` | The text prompt |
| `k (quality)` | How much of the video the large target model generates; the small drafter generates the rest. Higher is slower, and 2 is the fastest setting |
| `seconds` | Video length, rounded to the nearest 0.75 s. 26.6 s (426 frames) is the tested length |
| `seed` | Random seed. Set it to fixed to reproduce a video |
| `weights` | A folder under `models/stridear` (default `krea`). To keep weights on another disk, symlink the folder here or add a `stridear` path in `extra_model_paths.yaml`. Refresh the page to see a new folder |
| `keep_loaded` | Keep the models loaded for the next run. Changing the prompt then takes under a second |
| `low_vram_offload` | Keep only the active model on the GPU. On by default on GPUs under 75 GiB |

## GPU memory

Measured on one H100 for a 26.6 s video:

| Setting | Peak GPU memory | Generation time, k = 2 | Generation time, k = 7 |
|---|---|---|---|
| `low_vram_offload` off | 44.5 GiB | 30 s | 39 s |
| `low_vram_offload` on | 41.9 GiB | 34 s | 46 s |

Offload also ran within a 48 GB limit set on the H100. Either setting needs more than 40 GB of GPU memory, because the
target model and its context cache must be on the GPU together. Offload keeps the model weights in system RAM, which we
estimate at about 40 GB.

Tested on H100 (FlashAttention 3) and B200 (FlashAttention 4), which are selected automatically. Peak memory is the same on
both, and on a B200 a 26.6 s video at k = 2 generates in 19 s. Other NVIDIA GPUs with enough memory need FlashAttention 2
(`pip install flash-attn`) and are untested. A different attention kernel can give a different video for the same seed, so
the reference hashes apply only to FlashAttention 3 on Hopper GPUs.

## Reproducibility

With FlashAttention 3 on an H100, the latents and 8-bit frames from this node matched `stridear generate` bit for bit, and
the latents matched the `stridear-benchmark` reference hashes, with offload on or off. Save Video uses its own encoder, so
the mp4 file differs from the one `stridear generate` writes, and encoding adds about 30 s at 426 frames.

## Citation

```bibtex
@misc{hassan2026stridear,
  title  = {StrideAR: Strided Target Blocks for Fast Autoregressive Video Generation},
  author = {Hassan, Hudeifa},
  year   = {2026},
  note   = {Preprint},
  url    = {https://statite.ai/stridear/}
}
```

## License

This node is Apache-2.0. It imports `stridear` and contains none of its code. StrideAR's Krea backend is CC BY-NC-SA 4.0,
which allows non-commercial use only, and model weights carry their own licenses. See the
[StrideAR license notes](https://github.com/statite-ai/StrideAR#license).
