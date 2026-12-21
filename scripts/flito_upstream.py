"""Helpers for working with Apple's ml-flito code and checkpoints from a light Python env.

Two things live here:

1. ``install()`` makes the inference modules of https://github.com/apple-aiml-research/ml-flito
   importable without its heavy optional dependencies (pytorch3d, open3d, lightning, ...), which the
   web export never touches. They are replaced by inert stub modules.
2. ``Checkpoint`` reads tensors straight out of a FLiTo ``.ckpt`` (a zip) without unpickling any code.
   It also works on a "sparse" copy of the checkpoint that only holds the entries the export needs
   (see ``fetch_flito_weights.py``).
"""

from __future__ import annotations

import collections
import importlib.abc
import importlib.machinery
import io
import os
import pickle
import sys
import types
import zipfile

import numpy as np
import torch

# Top-level packages ml-flito imports at module load that the export does not need.
STUBS = (
    "pytorch3d", "open3d", "matplotlib", "mpl_toolkits", "skimage", "pygltflib", "kaolin", "lpips", "cv2",
    "imageio", "trimesh", "lightning", "pytorch_lightning", "torchdiffeq", "scipy", "rich", "psutil",
    "requests", "xatlas", "OpenEXR", "Imath", "qoi", "spconv", "torchsparse", "utils3d", "rembg",
    "transformers", "diffusers", "nvdiffrast", "diff_gaussian_rasterization", "gsplat", "plyfile", "igraph",
    "pymeshfix", "pyvista", "open_clip", "xvfbwrapper", "webdataset", "IPython", "mlx",
)  # fmt: skip


class _Meta(type):
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Meta(name, (_Dummy,), {})

    def __or__(cls, other):
        return cls

    def __ror__(cls, other):
        return cls

    def __getitem__(cls, key):
        return cls

    def __iter__(cls):
        return iter(())


class _Dummy(metaclass=_Meta):
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Dummy()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Dummy()

    def __iter__(self):
        return iter(())


class _StubModule(types.ModuleType):
    __path__: list = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Meta(name, (_Dummy,), {})


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name.split(".")[0] in STUBS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


def install(flito_repo: str, trellis_repo: str | None = None) -> None:
    """Put ml-flito (and optionally microsoft/TRELLIS) on sys.path behind the stub importer."""
    flito_repo = os.path.abspath(flito_repo)
    if not os.path.isdir(os.path.join(flito_repo, "src", "lito")):
        raise FileNotFoundError(f"{flito_repo} does not look like a ml-flito checkout (no src/lito)")
    if trellis_repo is None:
        trellis_repo = os.path.join(flito_repo, "third_party", "TRELLIS")
    trellis_repo = os.path.abspath(trellis_repo)
    os.environ["TRELLIS_REPO_DIR"] = trellis_repo
    if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _StubFinder())
    for path in (os.path.join(flito_repo, "src"), os.path.join(flito_repo, "libraries", "plibs", "src"), trellis_repo):
        if path not in sys.path:
            sys.path.insert(0, path)


def import_trellis_ss_vae(trellis_repo: str):
    """Import TRELLIS's dense sparse-structure VAE without running the package's heavy __init__."""
    trellis_repo = os.path.abspath(trellis_repo)
    if not os.path.isfile(os.path.join(trellis_repo, "trellis", "models", "sparse_structure_vae.py")):
        raise FileNotFoundError(
            f"{trellis_repo} has no trellis/models/sparse_structure_vae.py. Clone https://github.com/microsoft/TRELLIS "
            "(or init ml-flito's third_party/TRELLIS submodule) and pass --trellis-repo."
        )
    for name in ("trellis", "trellis.models", "trellis.modules"):
        module = types.ModuleType(name)
        module.__path__ = [os.path.join(trellis_repo, *name.split("."))]
        sys.modules[name] = module
    import trellis.models.sparse_structure_vae as ss_vae  # noqa: PLC0415

    return ss_vae


class TensorRef:
    def __init__(self, storage, offset, size):
        self.dtype, self.key, self.offset, self.size = storage[1], storage[2], offset, tuple(size)


_STORAGE_DTYPES = {
    "FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64,
    "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_,
}  # fmt: skip


class _StructuralUnpickler(pickle.Unpickler):
    """Rebuilds the checkpoint's dict/tensor layout; every other pickled class becomes an inert dict."""

    def find_class(self, module, name):
        full = f"{module}.{name}"
        if full == "torch._utils._rebuild_tensor_v2":
            return lambda storage, offset, size, *rest: TensorRef(storage, offset, size)
        if full == "torch._utils._rebuild_parameter":
            return lambda data, *rest: data
        if full == "collections.OrderedDict":
            return collections.OrderedDict
        if module == "torch" and name.endswith("Storage"):
            return name

        class Inert(dict):
            def __init__(self, *args, **kwargs):
                dict.__init__(self)

            def __setstate__(self, state):
                if isinstance(state, dict):
                    self.update(state)

        return Inert

    def persistent_load(self, pid):
        return pid


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)


class Checkpoint:
    def __init__(self, path: str):
        self.path = path
        self.zip = zipfile.ZipFile(path)
        pkl = next(n for n in self.zip.namelist() if n.endswith("data.pkl"))
        self.root = pkl[: -len("data.pkl")]
        ck = _StructuralUnpickler(io.BytesIO(self.zip.read(pkl))).load()
        self.refs = {k: v for k, v in ck["state_dict"].items() if isinstance(v, TensorRef)}
        self.hparams = _plain(ck.get("hyper_parameters", {}))
        self.release = _plain(ck.get("release", {}))

    def keys(self, prefix: str) -> list[str]:
        return [k for k in self.refs if k.startswith(prefix)]

    def numpy(self, key: str) -> np.ndarray:
        ref = self.refs[key]
        count = int(np.prod(ref.size)) if ref.size else 1
        raw = self.zip.read(f"{self.root}data/{ref.key}")
        return np.frombuffer(raw, dtype=_STORAGE_DTYPES[ref.dtype])[ref.offset : ref.offset + count].reshape(ref.size).copy()

    def state(self, prefix: str) -> dict[str, torch.Tensor]:
        """State dict of everything under ``prefix`` (prefix stripped)."""
        keys = self.keys(prefix)
        if not keys:
            raise KeyError(f"checkpoint has no tensors under '{prefix}'")
        return {k[len(prefix) :]: torch.from_numpy(self.numpy(k)) for k in keys}


# ---------------------------------------------------------------------------------------------------
# Building Apple's inference modules with the released weights
# ---------------------------------------------------------------------------------------------------

DIT_PREFIX = "velocity_estimator_ema.module."  # the demo samples with the EMA copy
GS_DECODER_PREFIX = "pretrained_tokenizer.gs_decoder."
VOXEL_DECODER_PREFIX = "pretrained_tokenizer.voxel_decoder."
PATCH_ENCODER_PREFIX = "patch_encoder."
NEEDED_PREFIXES = (DIT_PREFIX, GS_DECODER_PREFIX, VOXEL_DECODER_PREFIX, PATCH_ENCODER_PREFIX)
PATCH_ENCODER_NAME = "dinov2_vitl14_reg_rgba_4_11_17_23"
SS_DECODER_REPO = "microsoft/TRELLIS-image-large"
SS_DECODER_FILE = "ckpts/ss_dec_conv3d_16l8_fp16"


def tokenizer_config(flito_repo: str):
    from omegaconf import OmegaConf  # noqa: PLC0415

    return OmegaConf.load(os.path.join(flito_repo, "src", "lito", "configs", "lito.yaml"))


def build_dit(ck: Checkpoint, flito_repo: str, blocks: tuple[int, int] | None = None) -> torch.nn.Module:
    """The mean-flow DiT with the released (EMA) weights. ``blocks=(start, end)`` builds only that slice
    of its transformer blocks (as ``shared_blocks[0:end-start]``) plus the embeddings and the output
    layer: the full model is 3 GB in float32, a slice of 5 blocks 0.5 GB."""
    from lito.script_utils import config_utils  # noqa: PLC0415

    hp = ck.hparams
    config = {"target": hp["velocity_estimator_config"]["target"], "params": dict(hp["velocity_estimator_config"]["params"])}
    dim_latent = int(tokenizer_config(flito_repo).fpoint_encoder_config.params.dim_output)
    config["params"].update(num_latent=int(hp["num_latent"]), dim_latent=dim_latent)
    total_blocks = int(config["params"]["num_shared_blocks"])
    start, end = blocks if blocks is not None else (0, total_blocks)
    config["params"]["num_shared_blocks"] = end - start
    model = config_utils.instantiate_from_config(config)
    block_prefix = f"{DIT_PREFIX}shared_blocks."
    state = {}
    for key in ck.keys(DIT_PREFIX):
        name = key[len(DIT_PREFIX) :]
        if key.startswith(block_prefix):
            index, rest = name[len("shared_blocks.") :].split(".", 1)
            if not start <= int(index) < end:
                continue
            name = f"shared_blocks.{int(index) - start}.{rest}"
        state[name] = torch.from_numpy(ck.numpy(key))
    model.load_state_dict(state, strict=True)
    model.total_blocks = total_blocks
    return model.eval().requires_grad_(False)


def build_gs_decoder(ck: Checkpoint, flito_repo: str) -> torch.nn.Module:
    from lito.script_utils import config_utils  # noqa: PLC0415

    model = config_utils.instantiate_from_config(tokenizer_config(flito_repo).gs_decoder_config)
    model.load_state_dict(ck.state(GS_DECODER_PREFIX), strict=True)
    return model.eval().requires_grad_(False)


def build_voxel_decoder(ck: Checkpoint, flito_repo: str) -> torch.nn.Module:
    from lito.script_utils import config_utils  # noqa: PLC0415

    model = config_utils.instantiate_from_config(tokenizer_config(flito_repo).voxel_decoder_config)
    model.load_state_dict(ck.state(VOXEL_DECODER_PREFIX), strict=True)
    return model.eval().requires_grad_(False)


def build_ss_decoder(trellis_repo: str, weights_stem: str | None = None) -> torch.nn.Module:
    """TRELLIS's dense sparse-structure decoder (MIT), as float32. ``weights_stem`` is the path without
    extension of a local ``.json`` + ``.safetensors`` pair; by default it is fetched from the HF Hub."""
    import json  # noqa: PLC0415

    from safetensors.torch import load_file  # noqa: PLC0415

    ss_vae = import_trellis_ss_vae(trellis_repo)
    if weights_stem is None:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        config_path = hf_hub_download(SS_DECODER_REPO, f"{SS_DECODER_FILE}.json")
        weights_path = hf_hub_download(SS_DECODER_REPO, f"{SS_DECODER_FILE}.safetensors")
    else:
        config_path, weights_path = f"{weights_stem}.json", f"{weights_stem}.safetensors"
    with open(config_path) as f:
        config = json.load(f)
    args = dict(config["args"], use_fp16=False)
    model = getattr(ss_vae, config["name"])(**args)
    model.load_state_dict({k: v.float() for k, v in load_file(weights_path).items()}, strict=True)
    return model.eval().requires_grad_(False)


class Conv3dAs2d(torch.nn.Module):
    """A 3x3x3 (stride 1, padding 1) Conv3d computed as one Conv2d over depth slices.

    The three depth neighbours of every slice are stacked into the channel axis, so the same weights
    become a (out, 3 * in, 3, 3) Conv2d batched over depth. ONNX Runtime's WebGPU backend only has a
    naive Conv3d kernel (slow enough on a 16^3 x 512-channel grid to make the GPU device get lost),
    while its Conv2d is a tiled matrix multiply."""

    def __init__(self, conv: torch.nn.Conv3d):
        super().__init__()
        assert conv.kernel_size == (3, 3, 3) and conv.stride == (1, 1, 1) and conv.padding == (1, 1, 1)
        assert conv.dilation == (1, 1, 1) and conv.groups == 1 and conv.padding_mode == "zeros"
        out_channels, in_channels = conv.weight.shape[:2]
        # (out, in, kd, kh, kw) -> (out, kd * in, kh, kw): stacked channel index = kd * in + i
        weight = conv.weight.detach().permute(0, 2, 1, 3, 4).reshape(out_channels, 3 * in_channels, 3, 3)
        self.weight = torch.nn.Parameter(weight.contiguous(), requires_grad=False)
        self.bias = None if conv.bias is None else torch.nn.Parameter(conv.bias.detach().clone(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, d, h, w = x.shape
        padded = torch.nn.functional.pad(x, (0, 0, 0, 0, 1, 1))  # zero slice before and after in depth
        stacked = torch.cat([padded[:, :, k : k + d] for k in range(3)], dim=1)  # (n, 3c, d, h, w)
        slices = stacked.permute(0, 2, 1, 3, 4).reshape(n * d, 3 * c, h, w)
        out = torch.nn.functional.conv2d(slices, self.weight, self.bias, padding=1)  # (n*d, o, h, w)
        return out.reshape(n, d, -1, h, w).permute(0, 2, 1, 3, 4)


def replace_conv3d(module: torch.nn.Module) -> int:
    """Swap every 3x3x3 Conv3d inside ``module`` for :class:`Conv3dAs2d`; returns how many."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Conv3d) and child.kernel_size == (3, 3, 3):
            setattr(module, name, Conv3dAs2d(child))
            count += 1
        else:
            count += replace_conv3d(child)
    return count


def build_patch_encoder(ck: Checkpoint) -> torch.nn.Module:
    """SpatialDinov2 as LiToDiTTrainer builds it for ``dinov2_vitl14_reg_rgba_4_11_17_23``.
    DINOv2 itself (Apache-2.0) comes from torch.hub; the checkpoint adds the RGBA patch projection."""
    from lito.models.dino import SpatialDinov2  # noqa: PLC0415

    hp = ck.hparams
    if hp.get("patch_encoder_name") != PATCH_ENCODER_NAME:
        raise NotImplementedError(f"unsupported patch encoder {hp.get('patch_encoder_name')!r}")
    model = SpatialDinov2(
        model_type="dinov2_vitl14_reg",
        dino_layer_idxs=[4, 11, 17, 23],
        dino_normalize_tokens=False,
        dino_normalize_concat_tokens=True,
        dino_use_cls=True,
        dino_use_registers=True,
        learnable_model_type="linear",
        learnable_model_params=dict(out_channels=1024, input_types=("rgb", "alpha"), add_layer_norm=False),
        learnable_model_first_transforms_rgb=True,
        learnable_add_joint_layernorm=False,
        width_px=int(hp["cond_width_px"]),
        height_px=int(hp["cond_height_px"]),
    )
    missing, unexpected = model.load_state_dict(ck.state(PATCH_ENCODER_PREFIX), strict=False)
    if unexpected or any(not k.startswith("dinov2_model.") for k in missing):
        raise RuntimeError(f"patch encoder weights do not match: missing={missing[:5]} unexpected={unexpected[:5]}")
    return model.eval().requires_grad_(False)


def grouped_head_attention(
    query: torch.Tensor,  # (b, n, h, d)
    key: torch.Tensor,  # (b, m, h, d)
    value: torch.Tensor,  # (b, m, h, dv)
    p: float = 0.0,
    scale: float | None = None,
    structural_attn_dict=None,
    attn_backend=None,
    heads_per_group: int = 1,
) -> torch.Tensor:
    """Drop-in for ``lito.models.struct_attn.structural_memory_efficient_attention`` that attends a few
    heads at a time, so the (n x m) attention matrix never exists for all heads at once. With FLiTo's
    9.6k-token sequences the all-heads matrix is ~9 GB; per head it is ~370 MB, which fits a WebGPU
    buffer. Same math, and it exports to plain MatMul/Softmax."""
    assert structural_attn_dict is None, "structural attention is not supported here"
    num_heads, dim_head = query.shape[2], query.shape[3]
    scale = dim_head**-0.5 if scale is None else scale
    outs = []
    for start in range(0, num_heads, heads_per_group):
        q = query[:, :, start : start + heads_per_group].transpose(1, 2)  # (b, g, n, d)
        k = key[:, :, start : start + heads_per_group].permute(0, 2, 3, 1)  # (b, g, d, m)
        v = value[:, :, start : start + heads_per_group].transpose(1, 2)  # (b, g, m, dv)
        attn = torch.softmax(torch.matmul(q * scale, k), dim=-1)  # (b, g, n, m)
        outs.append(torch.matmul(attn, v).transpose(1, 2))  # (b, n, g, dv)
    return torch.cat(outs, dim=2) if len(outs) > 1 else outs[0]


def patch_attention(heads_per_group: int = 1) -> None:
    """Route every dense attention in ``lito.models.layers`` through ``grouped_head_attention``."""
    import functools  # noqa: PLC0415

    import lito.models.layers as layers  # noqa: PLC0415

    layers.structural_memory_efficient_attention = functools.partial(
        grouped_head_attention, heads_per_group=heads_per_group
    )
