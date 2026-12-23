# aso-clip-drop: ComfyUI CLIP Drop for Apple Silicon

Frees a text encoder's memory after encoding, so it is not held while the image or video model samples. Written for Apple Silicon, where it matters most; it works on any platform.

## The problem on Apple Silicon

- The CPU and GPU share one pool of RAM. ComfyUI "unloads" a model by moving it to its offload device, which on a Mac is that same RAM, so nothing is freed.
- ComfyUI's disk-backed offload (`--fast-disk`, comfy-aimdo) only runs on Windows and Linux. On macOS the log says `comfy-aimdo currently only supports Windows and Linux`, and `comfy/storage.py` reports `fast_disk=False` for every path.
- The CLIP Loader's output stays in ComfyUI's execution cache between runs, so its weights stay referenced.

With MiniMax H3's 32B Qwen3-VL encoder that is 15.7 GB (NVFP4) to 27 GB (int8) held through sampling. On a 96 GB machine this builds into heavy compression and swap, and raising the GPU wired limit to compensate gets ComfyUI killed by macOS. On a 256 GB machine it never shows.

## Automatic mode (no workflow edits)

With `config.json` set to `"core_clip_loader_types": ["minimax"]`, ComfyUI's own CLIP Loader returns a droppable encoder for that type, so every existing H3 workflow uses it as is. Before each diffusion model load (first pass, every window of a chain, an upscale pass) the pack:

1. deletes every loaded droppable encoder,
2. runs the garbage collector and `torch.mps.empty_cache()`, which hands Metal's cached blocks back to macOS.

The next encode reloads the encoder from disk. `"empty_metal_cache_before_sampling": true` does step 2 even when no encoder was loaded. Set `core_clip_loader_types` to `[]` to turn automatic mode off and use only the nodes below. Each drop is logged as `CLIP Drop (before sampling): freed ...` with Metal and system memory before and after.

## The nodes

**CLIP Loader (droppable)**: a drop-in replacement for CLIP Loader, with the same inputs. It returns a small stand-in that behaves like a CLIP to every node downstream. The real encoder loads from disk the first time a node uses it, so ComfyUI's cache only ever holds the stand-in.

**Drop CLIP (free memory)**: an explicit drop at a point of your choosing. Wire the conditioning through it; after that it deletes the real encoder and empties the Metal cache. The `report` output gives Metal allocated, Metal driver, process RSS and system-available memory before and after.

If anything uses the CLIP after a drop, the stand-in reloads it, so a drop costs time rather than correctness. Clones (CLIP Set Last Layer, CLIP LoRAs) are stand-ins too, and their settings are replayed on reload.

```
CLIP Loader (droppable) ──clip──► H3 conditioning node ──conditioning──► Drop CLIP ──value──► sampler
                         └────────────────── clip ─────────────────────►┘
```

## Measured (M3 Ultra, 96 GB, H3 Image, 4 reference pictures, NVFP4 encoder, same seed)

| | CLIP Loader | droppable + Drop CLIP |
|---|---|---|
| Time | 147 s | 144 s (6 s reload included) |
| Peak compressed memory | 26 GB | 1 GB |
| Worst memory pressure | warning | normal |
| Output | | pixel-identical |

At the drop: Metal allocated 14.9 -> 0.1 GiB, Metal driver 50.3 -> 1.3 GiB, system available 26.7 -> 78.7 GiB. Most of the saving is Metal's pool, which grows while the encoder reads reference pictures and is not returned without `empty_cache()`.

## Measured on video (MiniMax H3 Ref2VA, NVFP4 encoder, automatic mode, same seeds)

| | Ref2VA chain, 243 frames, 800x448 | | Ref2VA 124 frames 1024x576 + latent upscale to 1536x864 | |
|---|---|---|---|---|
| | before | automatic drop | before | automatic drop |
| Time | 142 s | 141 s | 744 s | 709 s |
| Peak compressed memory | 22 GB | 0.4 GB | 42 GB | 26 GB |
| Swap growth | 0.1 GB | 0.3 GB | 14 GB | 3 GB |
| Worst pressure | normal | normal | critical | critical, briefly |
| Output | | byte-identical | | byte-identical |

Before the first sampling pass of the upscale graph, the Metal driver held 76 GiB; emptying the cache took it to 1.8 GiB and raised system available from 10 to 26 GiB. With ComfyUI's cache set to keep nothing, the encoder had already been released by then: the saving came from returning Metal's pool. The upscale refine pass itself (int8 diffusion model plus 1536x864x124 activations and the VAE decode) still peaks near the limit on 96 GB.

## Trade

Each run reloads the encoder from disk, in exchange for its whole size being free during sampling. On a memory-limited Mac that is usually faster overall, because it avoids compression and swap.

## Install

Clone into `ComfyUI/custom_nodes/` and restart ComfyUI. No extra dependencies (`psutil` ships with ComfyUI). Automatic mode is on for the `minimax` CLIP type by default; edit `config.json` to change it.

## Licence

GPL-3.0, the same as ComfyUI and ComfyUI-AppleSilicon-Optimized. See `LICENSE`.
