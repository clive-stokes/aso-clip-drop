"""ComfyUI CLIP Drop: free a text encoder's memory before sampling, on Apple Silicon.

On Apple Silicon the CPU and GPU share one pool of RAM. ComfyUI unloads a model by
moving it to its offload device, which on a Mac is that same RAM, and its disk-backed
offload (comfy-aimdo, --fast-disk) only runs on Windows and Linux. The CLIP Loader's
output also stays in ComfyUI's execution cache, so a text encoder's weights, and the
Metal memory pool that grew while it encoded, are held through sampling.

A droppable CLIP is a small stand-in that behaves like a CLIP to every node. The real
encoder loads from disk the first time a node uses it, and is deleted:
  - automatically, whenever a diffusion model is about to be loaded for sampling
    (first pass, each window of a chain, an upscale pass), and
  - explicitly, by the Drop CLIP node.
After a drop the stand-in reloads on its next use, so a drop costs time, never
correctness.

config.json:
  core_clip_loader_types: CLIP types for which ComfyUI's own CLIP Loader returns a
    droppable CLIP, so existing workflows need no edits. Empty list = off.
  empty_metal_cache_before_sampling: also return Metal's cached blocks to macOS each
    time a diffusion model loads, even when there was no encoder to drop.
"""
import gc
import json
import logging
import os
import time
import weakref

import psutil
import torch

import comfy.model_base
import comfy.model_management as mm
import nodes as comfy_nodes

log = logging.getLogger("clip_drop")
GiB = 1024 ** 3

with open(os.path.join(os.path.dirname(__file__), "config.json")) as f:
    CONFIG = json.load(f)

_core_load_clip = comfy_nodes.CLIPLoader.load_clip
_holders = weakref.WeakSet()


class _AnyType(str):
    def __ne__(self, other):
        return False


ANY = _AnyType("*")


def _mem():
    vm = psutil.virtual_memory()
    out = {"rss": psutil.Process(os.getpid()).memory_info().rss / GiB, "sys_avail": vm.available / GiB}
    if torch.backends.mps.is_available():
        out["mps_alloc"] = torch.mps.current_allocated_memory() / GiB
        out["mps_driver"] = torch.mps.driver_allocated_memory() / GiB
    return out


def _fmt(before, after):
    names = {"mps_alloc": "Metal allocated", "mps_driver": "Metal driver", "rss": "process RSS", "sys_avail": "system available"}
    return "; ".join(f"{names[k]} {before[k]:.1f} -> {after[k]:.1f} GiB" for k in names if k in before)


class _Holder:
    """Owns the one real CLIP for a loader, and every stand-in made from it."""

    def __init__(self, clip_name, clip_type, device):
        self.clip_name, self.clip_type, self.device = clip_name, clip_type, device
        self.base = None
        self.proxies = weakref.WeakSet()
        self.loads = 0
        _holders.add(self)

    def get(self):
        if self.base is None:
            t0 = time.time()
            self.base = _core_load_clip(comfy_nodes.CLIPLoader(), self.clip_name, self.clip_type, self.device)[0]
            self.loads += 1
            log.info("CLIP Drop: loaded %s in %.1fs (load #%d)", self.clip_name, time.time() - t0, self.loads)
        return self.base

    def loaded(self):
        return self.base is not None or any(p._real is not None for p in self.proxies)

    def drop(self):
        patchers = [p._real.patcher for p in self.proxies if p._real is not None]
        for p in self.proxies:
            p._real = None
        if self.base is not None:
            patchers.append(self.base.patcher)
            self.base = None
        for patcher in patchers:
            mm.unload_model_and_clones(patcher)


def drop_all(reason):
    """Drop every loaded droppable CLIP and return Metal's cached memory. Returns a report."""
    held = [h for h in _holders if h.loaded()]
    if not held and not CONFIG["empty_metal_cache_before_sampling"]:
        return None
    t0 = time.time()
    before = _mem()
    for h in held:
        h.drop()
    gc.collect()
    mm.soft_empty_cache(force=True)
    after = _mem()
    freed = f"freed {', '.join(h.clip_name for h in held)}" if held else "no encoder left to free (ComfyUI already released it, as it does with --cache-none); returned Metal's cached memory to macOS"
    rep = f"CLIP Drop ({reason}): {freed} in {time.time() - t0:.1f}s. {_fmt(before, after)}"
    log.info(rep)
    return rep


class DroppableCLIP:
    """Stand-in for comfy.sd.CLIP that realises the encoder on first use."""

    def __init__(self, holder, ops=(), is_clone=False):
        object.__setattr__(self, "_holder", holder)
        object.__setattr__(self, "_ops", list(ops))
        object.__setattr__(self, "_is_clone", is_clone)
        object.__setattr__(self, "_real", None)
        holder.proxies.add(self)

    def _ensure(self):
        if self._real is None:
            base = self._holder.get()
            real = base.clone() if (self._is_clone or self._ops) else base
            for name, args, kwargs in self._ops:
                if name == "__setattr__":
                    setattr(real, *args)
                else:
                    getattr(real, name)(*args, **kwargs)
            object.__setattr__(self, "_real", real)
        return self._real

    def clone(self, *args, **kwargs):
        return DroppableCLIP(self._holder, self._ops, is_clone=True)

    def _record(self, name, args, kwargs):
        result = getattr(self._ensure(), name)(*args, **kwargs)
        self._ops.append((name, args, kwargs))
        return result

    def clip_layer(self, *args, **kwargs):
        return self._record("clip_layer", args, kwargs)

    def add_patches(self, *args, **kwargs):
        return self._record("add_patches", args, kwargs)

    def set_tokenizer_option(self, *args, **kwargs):
        return self._record("set_tokenizer_option", args, kwargs)

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._ensure(), name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        setattr(self._ensure(), name, value)
        self._ops.append(("__setattr__", (name, value), {}))

    def __repr__(self):
        return f"<DroppableCLIP {self._holder.clip_name} ({'loaded' if self._real is not None else 'dropped'})>"


_core_load_models_gpu = mm.load_models_gpu


def _load_models_gpu(models, *args, **kwargs):
    if any(getattr(m.model, "dropped_by_model_drop", False) for m in models):
        raise RuntimeError("Drop Model freed this diffusion model earlier. Run ComfyUI with --cache-none, or change its loader so it loads again.")
    if any(isinstance(m.model, comfy.model_base.BaseModel) for m in models):
        drop_all("before sampling")
    return _core_load_models_gpu(models, *args, **kwargs)


mm.load_models_gpu = _load_models_gpu


def _patched_core_load_clip(self, clip_name, type="stable_diffusion", device="default"):
    if type in CONFIG["core_clip_loader_types"]:
        return (DroppableCLIP(_Holder(clip_name, type, device)),)
    return _core_load_clip(self, clip_name, type, device)


if CONFIG["core_clip_loader_types"]:
    comfy_nodes.CLIPLoader.load_clip = _patched_core_load_clip
    log.info("CLIP Drop: CLIP Loader returns droppable encoders for types %s", CONFIG["core_clip_loader_types"])


class DroppableCLIPLoader:
    @classmethod
    def INPUT_TYPES(cls):
        base = comfy_nodes.CLIPLoader.INPUT_TYPES()
        return {"required": dict(base["required"]), "optional": dict(base.get("optional", {}))}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = "loaders/memory"
    DESCRIPTION = "CLIP Loader whose encoder is freed automatically before sampling, or by Drop CLIP, and reloaded on next use."

    def load(self, clip_name, type="stable_diffusion", device="default"):
        return (DroppableCLIP(_Holder(clip_name, type, device)),)


class DropCLIP:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": (ANY, {"tooltip": "Wire the conditioning through here so the drop runs after encoding."}),
                             "clip": ("CLIP", {"tooltip": "A droppable CLIP."})}}

    RETURN_TYPES = (ANY, "STRING")
    RETURN_NAMES = ("value", "report")
    FUNCTION = "drop"
    CATEGORY = "loaders/memory"
    DESCRIPTION = "Frees a droppable CLIP's weights now and returns Metal's cached memory to macOS."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def drop(self, value, clip):
        if not isinstance(clip, DroppableCLIP):
            rep = "CLIP Drop: not a droppable CLIP, nothing freed."
            log.warning(rep)
            return (value, rep)
        if not clip._holder.loaded():
            return (value, "CLIP Drop: encoder already dropped.")
        t0 = time.time()
        before = _mem()
        clip._holder.drop()
        gc.collect()
        mm.soft_empty_cache(force=True)
        rep = f"CLIP Drop: freed {clip._holder.clip_name} in {time.time() - t0:.1f}s. {_fmt(before, _mem())}"
        log.info(rep)
        return (value, rep)


def _strip_model(patcher):
    """Free a diffusion model's weights in place. ComfyUI's own unload moves the weights to its offload
    device, which on a Mac is the same RAM (and copies them first); this drops them instead."""
    uuid = patcher.clone_base_uuid
    for lm in list(mm.current_loaded_models):
        if lm.model is not None and lm.model.clone_base_uuid == uuid:
            if lm.model_finalizer is not None:
                lm.model_finalizer.detach()
            mm.current_loaded_models.remove(lm)
    patcher.unpin_all_weights()
    for d in (patcher.patches, patcher.backup, patcher.backup_buffers, patcher.object_patches_backup):
        d.clear()
    meta = torch.empty(0, device="meta")
    for module in patcher.model.modules():
        for name, p in module._parameters.items():
            if p is not None:
                module._parameters[name] = torch.nn.Parameter(meta, requires_grad=False)
        for name, b in module._buffers.items():
            if b is not None:
                module._buffers[name] = meta
        for name, v in list(vars(module).items()):
            if isinstance(v, torch.Tensor):
                object.__setattr__(module, name, meta)
    patcher.model.dropped_by_model_drop = True


class DropModel:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"value": (ANY, {"tooltip": "Wire the sampler's output through here so the drop runs after the model's last use."}),
                             "model": ("MODEL", {"tooltip": "The diffusion model to free. Nothing may use it after this node."})}}

    RETURN_TYPES = (ANY, "STRING")
    RETURN_NAMES = ("value", "report")
    FUNCTION = "drop"
    CATEGORY = "loaders/memory"
    DESCRIPTION = "Frees a diffusion model's weights now, without copying them to the CPU first, and returns Metal's cached memory to macOS."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def drop(self, value, model):
        t0 = time.time()
        before = _mem()
        _strip_model(model)
        gc.collect()
        mm.soft_empty_cache(force=True)
        rep = f"Model Drop: freed the diffusion model in {time.time() - t0:.1f}s. {_fmt(before, _mem())}"
        log.info(rep)
        return (value, rep)


class LoadDiffusionModelAfter:
    @classmethod
    def INPUT_TYPES(cls):
        base = comfy_nodes.UNETLoader.INPUT_TYPES()
        return {"required": dict(base["required"]),
                "optional": {"after": (ANY, {"tooltip": "Anything: the model loads only once this is ready, e.g. the output of Drop Model."})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "loaders/memory"
    DESCRIPTION = "Load Diffusion Model that waits for its 'after' input, so a second model is not read into memory while the first one is still sampling."

    def load(self, unet_name, weight_dtype, after=None):
        gc.collect()
        mm.soft_empty_cache(force=True)
        return comfy_nodes.UNETLoader().load_unet(unet_name, weight_dtype)


NODE_CLASS_MAPPINGS = {"DroppableCLIPLoader": DroppableCLIPLoader, "DropCLIP": DropCLIP,
                       "DropModel": DropModel, "LoadDiffusionModelAfter": LoadDiffusionModelAfter}
NODE_DISPLAY_NAME_MAPPINGS = {"DroppableCLIPLoader": "CLIP Loader (droppable)", "DropCLIP": "Drop CLIP (free memory)",
                              "DropModel": "Drop Model (free memory)", "LoadDiffusionModelAfter": "Load Diffusion Model (after)"}
