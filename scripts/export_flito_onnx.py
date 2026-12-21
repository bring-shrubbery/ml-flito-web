#!/usr/bin/env python3
"""Export Apple's FLiTo 1-step image-to-3D model to a set of ONNX files a browser can run.

FLiTo is not one network but a pipeline, and its tensors are too big to run as a single WebGPU
graph, so the export is split into small parts that the web worker runs one after another:

  dino_*.onnx    RGBA image (518x518)            -> conditioning tokens     DINOv2 ViT-L/14 + RGBA patch projection
  dit_*.onnx     noise + conditioning tokens     -> LiTo latent tokens      30-block mean-flow DiT, one Euler step
  voxel.onnx     latent tokens                   -> sparse-structure latent LiTo voxel decoder
  occ.onnx       sparse-structure latent         -> 64^3 occupancy logits   TRELLIS sparse-structure decoder
  gs_*.onnx      latent tokens + occupied voxels -> 3D Gaussians            LiTo Gaussian decoder, in pieces

Design notes:
  * Weights are stored as float16 and cast to float32 when a session loads, so the download is half
    the size while all math stays float32 (no dependence on WebGPU's shader-f16).
  * Dense attention is exported a few heads at a time: with FLiTo's 9662-token sequence the full
    attention tensor is ~9 GB, a single head is ~370 MB.
  * The Gaussian decoder attends inside 8^3-voxel windows that depend on the occupancy, so it is
    exported as per-layer pieces and the worker does the windowing (see run_flito_onnx.py for a
    reference implementation of the orchestration).

Usage:
  python scripts/export_flito_onnx.py --flito-repo /path/to/ml-flito --checkpoint flito_1step.ckpt \
      --output-dir public/models

The released weights are under Apple's research-only model license (LICENSE_MODEL in ml-flito); the
exported files are a format conversion of those weights and stay under that license.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import flito_upstream as fu  # noqa: E402

CHECKPOINT_URL = "https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt"
OPSET = 17
GAUSSIAN_DIMS = 3 + 3 + 45 + 1 + 3 + 4  # xyz, f_dc, f_rest, opacity logit, log scale, rotation


def log(*args):
    print(*args, flush=True)


# ---------------------------------------------------------------------------------------------------
# Export wrappers
# ---------------------------------------------------------------------------------------------------


class DinoPart(nn.Module):
    """A slice of DINOv2's blocks. The first part embeds the image; the last assembles the tokens."""

    def __init__(self, pe, start: int, end: int, take: list[int], all_takes: list[int], first: bool, last: bool):
        super().__init__()
        self.pe, self.start, self.end = pe, start, end
        self.take, self.all_takes, self.first, self.last = take, all_takes, first, last

    def forward(self, *inputs):
        pe = self.pe
        vit = pe.dinov2_model.model
        inputs = list(inputs)
        outputs = []
        if self.first:
            rgba = inputs.pop(0)  # (1, 4, h, w) straight rgb in [0, 1] + alpha
            alpha = rgba[:, 3:4]
            premultiplied = rgba[:, :3] * alpha
            ph, pw = rgba.shape[-2] // vit.patch_size, rgba.shape[-1] // vit.patch_size
            x = vit.prepare_tokens_with_masks(pe.dinov2_model.img_transform(premultiplied))
            extra = pe._forward_learnable_model(b=1, ph=ph, pw=pw, premultiplied_rgb=premultiplied, alpha=alpha)
            extra = torch.cat([pe.learnable_paddings.expand(1, pe.num_extra_tokens, -1), extra], dim=1)
        else:
            x = inputs.pop(0)
        feats = {}
        for index in range(self.start, self.end):
            x = vit.blocks[index](x)
            if index in self.take:
                feats[index] = x
        if not self.last:
            outputs.append(x)
            outputs.extend(feats[i] for i in self.take)
            if self.first:
                outputs.append(extra)
            return tuple(outputs)
        # last part: earlier features and the RGBA projection arrive as inputs
        earlier = [i for i in self.all_takes if i not in self.take]
        for i in earlier:
            feats[i] = inputs.pop(0)
        if not self.first:
            extra = inputs.pop(0)
        tokens = torch.cat([feats[i] for i in self.all_takes], dim=-1)  # (1, n, 4 * 1024)
        tokens = torch.nn.functional.layer_norm(tokens, tokens.shape[-1:])
        return torch.cat([tokens, extra], dim=-1)  # (1, n, 5120)


class DitPart(nn.Module):
    """A slice of the DiT's blocks; the first part embeds the inputs, the last takes the Euler step."""

    def __init__(self, dit, start, end, first, last, time_tokens, latent_mean, latent_std):
        super().__init__()
        self.dit, self.start, self.end, self.first, self.last = dit, start, end, first, last
        self.register_buffer("time_tokens", time_tokens, persistent=False)
        self.latent_mean, self.latent_std = latent_mean, latent_std

    def embed(self, noise, cond):
        dit = self.dit
        latents = dit.z_proj(dit.patchify(noise)) + dit.pos_mtx
        return torch.cat([latents, dit.cond_embedder(cond, train=False), self.time_tokens], dim=1)

    def forward(self, *inputs):
        dit = self.dit
        if self.first:
            noise, cond = inputs[0], inputs[1]
            x = self.embed(noise, cond)
        else:
            x = inputs[0]
            noise = inputs[1] if self.last else None
        for index in range(self.start, self.end):
            x = dit.shared_blocks[index](x=x, t=None)
        if not self.last:
            return x
        velocity = dit.unpatchify(dit.modality_final_layers[0](x[:, : dit.num_latent_patch]))
        # one mean-flow Euler step from t=0 (noise) to t=1 (data), then undo the latent normalization
        return (noise + velocity) * self.latent_std + self.latent_mean


class VoxelLatent(nn.Module):
    def __init__(self, voxel_decoder):
        super().__init__()
        self.voxel_decoder = voxel_decoder

    def forward(self, latent):
        return self.voxel_decoder(latent)["ss_latent"]


class GsEmbed(nn.Module):
    def __init__(self, gs):
        super().__init__()
        self.gs = gs

    def forward(self, coord):  # (n, 3) voxel centers in [-1, 1]
        gs = self.gs
        parts = []
        for name in gs.given_point_inputs:
            parts.append(coord if name == "xyz" else gs.xyz_encoding(coord))
        query = gs.point_linear(torch.cat(parts, dim=-1))
        return gs.point_mlp(query) if gs.point_mlp is not None else query


class GsCross(nn.Module):
    """Cross-attention of a chunk of voxel queries to all latent tokens, plus its MLP."""

    def __init__(self, block, heads_per_group: int):
        super().__init__()
        self.block, self.heads_per_group = block, heads_per_group

    def forward(self, query, latent):  # (n, d), (m, dim_latent)
        block, ca = self.block, self.block.ca_layer
        key_value = block.kv_linear(latent) if block.kv_linear is not None else latent
        q = ca.linear_q(ca.layernorm_q(query))
        k, v = torch.chunk(ca.linear_kv(ca.layernorm_kv(key_value)), 2, dim=-1)
        if ca.use_rmsnorm:
            q, k = ca.rmsnorm_q(q), ca.rmsnorm_k(k)
        n, m, h = q.shape[0], k.shape[0], ca.num_heads
        out = fu.grouped_head_attention(
            q.reshape(1, n, h, -1), k.reshape(1, m, h, -1), v.reshape(1, m, h, -1), heads_per_group=self.heads_per_group
        )
        query = query + ca.linear_out(out.reshape(n, -1))
        return query + block.ca_mlp(block.ca_ln(query))


class GsSelf(nn.Module):
    """Self-attention inside voxel windows (one window per row, padded), plus its MLP."""

    def __init__(self, block, index: int):
        super().__init__()
        self.block, self.index = block, index

    def forward(self, x, mask):  # (c, l, d), (c, l) 1 for real tokens / 0 for padding
        block, sa = self.block, self.block.sa_layers[self.index]
        q, k, v = torch.chunk(sa.linear_qkv(block.ln1_layers[self.index](x)), 3, dim=-1)
        if sa.use_rmsnorm:
            q, k = sa.rmsnorm_q(q), sa.rmsnorm_k(k)
        c, l, h = x.shape[0], x.shape[1], sa.num_heads
        q = q.reshape(c, l, h, -1).transpose(1, 2)  # (c, h, l, dh)
        k = k.reshape(c, l, h, -1).permute(0, 2, 3, 1)  # (c, h, dh, l)
        v = v.reshape(c, l, h, -1).transpose(1, 2)  # (c, h, l, dh)
        bias = (mask[:, None, None, :] - 1.0) * 1e4  # padded keys get -1e4
        attn = torch.softmax(torch.matmul(q * (sa.dim_head**-0.5), k) + bias, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(c, l, -1)
        x = x + sa.linear_out(out)
        return x + block.mlp_layers[self.index](block.ln2_layers[self.index](x))


class GsHead(nn.Module):
    """Voxel queries -> Gaussians, already in the column layout of a 3DGS .ply
    (x y z, f_dc[3], f_rest[45], opacity logit, log scale[3], rotation[4])."""

    def __init__(self, gs):
        super().__init__()
        self.gs = gs

    def forward(self, query, coord):  # (n, d), (n, 3)
        gs = self.gs
        n, k = query.shape[0], gs.gs_expansion_ratio
        kwargs = dict(
            scaling_logit_bias=gs.scaling_logit_bias,
            scaling_scalar=gs.scaling_scalar,
            min_scaling=gs.min_scaling,
            max_scaling=gs.max_scaling,
        )
        shape = gs.decode_gs(gs.gs_output_shape_mlp(query).reshape(n, k, -1), info=gs.gs_shape_info, **kwargs)
        color = gs.decode_gs(gs.gs_output_color_mlp(query).reshape(n, k, -1), info=gs.gs_color_info, **kwargs)
        xyz = (shape["xyz_w"].sigmoid() * 2 - 1) * gs.region_scaling + coord[:, None, :]
        sh = color["rgb_sh"]  # (n, k, 16, 3)
        f_dc = sh[:, :, 0, :]
        f_rest = sh[:, :, 1:, :].transpose(-1, -2).reshape(n, k, -1)  # channel-major, as 3DGS stores it
        opacity = color["opacity"].clamp(1e-6, 1 - 1e-6)
        opacity_logit = torch.log(opacity / (1 - opacity))
        out = torch.cat([xyz, f_dc, f_rest, opacity_logit, shape["scaling"].log(), shape["quaternion"]], dim=-1)
        return out.reshape(n * k, -1)


# ---------------------------------------------------------------------------------------------------
# ONNX plumbing
# ---------------------------------------------------------------------------------------------------


def store_weights_as_float16(path: str, min_elements: int = 1024) -> None:
    """Rewrite large float32 initializers as float16 + a Cast back to float32 (math stays float32)."""
    model = onnx.load(path)
    graph = model.graph
    casts, kept = [], []
    for init in graph.initializer:
        count = int(np.prod(init.dims)) if len(init.dims) else 1
        if init.data_type != TensorProto.FLOAT or count < min_elements:
            kept.append(init)
            continue
        array = numpy_helper.to_array(init)
        if not np.isfinite(array).all() or np.abs(array).max() > 6.0e4:
            kept.append(init)
            continue
        half_name = f"{init.name}__f16"
        kept.append(numpy_helper.from_array(array.astype(np.float16), half_name))
        casts.append(helper.make_node("Cast", [half_name], [init.name], to=TensorProto.FLOAT, name=f"{init.name}__cast"))
    del graph.initializer[:]
    graph.initializer.extend(kept)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    onnx.save(model, path)


class Settings:
    device = "cpu"  # where torch runs the example through each part ("mps"/"cuda" is much faster for the DiT)
    verify = True  # re-run every exported part with onnxruntime (CPU) and compare against torch


def export_part(module, example_inputs, path, input_names, output_names, dynamic_axes=None):
    """Trace ``module`` to ``path`` with float16-stored weights and (optionally) check it against torch.
    Returns the manifest entry and the module's outputs for the example, on the CPU."""
    started = time.time()
    module = module.eval().to(Settings.device)
    device_inputs = tuple(tensor.to(Settings.device) for tensor in example_inputs)
    with torch.no_grad():
        expected = module(*device_inputs)
        expected = (expected,) if torch.is_tensor(expected) else tuple(expected)
        expected = tuple(tensor.float().cpu() for tensor in expected)
        torch.onnx.export(
            module,
            device_inputs,
            path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    module.to("cpu")
    store_weights_as_float16(path)
    size = os.path.getsize(path)
    note = "not verified"
    if Settings.verify:
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        got = session.run(output_names, {name: tensor.cpu().numpy() for name, tensor in zip(input_names, example_inputs)})
        del session
        error = max(
            float(np.abs(g - e.numpy()).max() / max(float(e.abs().max()), 1e-6)) for g, e in zip(got, expected)
        )
        note = f"onnx-vs-torch rel err {error:.1e}"
        if not error < 2e-2:
            raise RuntimeError(f"{path}: ONNX output deviates from torch (relative error {error:.3g})")
    log(f"  wrote {os.path.basename(path)}  {size / 1e6:.1f} MB  {note}  ({time.time() - started:.0f}s)")
    entry = {"file": os.path.basename(path), "bytes": size, "inputs": input_names, "outputs": output_names}
    return entry, expected


def split_ranges(count: int, parts: int) -> list[tuple[int, int]]:
    base, extra = divmod(count, parts)
    ranges, start = [], 0
    for i in range(parts):
        end = start + base + (1 if i < extra else 0)
        ranges.append((start, end))
        start = end
    return ranges


# ---------------------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------------------


def export_dino(ck, out_dir, parts, example):
    log("DINOv2 conditioning encoder")
    pe = fu.build_patch_encoder(ck)
    size = int(ck.hparams["cond_width_px"])
    takes = list(pe.dinov2_model.layer_idxs)
    num_blocks = len(pe.dinov2_model.model.blocks)
    rgba = example["rgba"] if "rgba" in example else torch.rand(1, 4, size, size)
    assert rgba.shape == (1, 4, size, size), rgba.shape
    values = {"rgba": rgba}
    entries = []
    ranges = split_ranges(num_blocks, parts)
    for index, (start, end) in enumerate(ranges):
        first, last = index == 0, index == len(ranges) - 1
        take = [i for i in takes if start <= i < end]
        module = DinoPart(pe, start, end, take, takes, first, last)
        # A tensor name may appear only once per graph, so the running tokens are numbered per part.
        input_names = ["rgba"] if first else [f"dino_x{index - 1}"]
        if last:
            input_names += [f"dino_feat{i}" for i in takes if i not in take]
            if not first:
                input_names.append("dino_extra")
            output_names = ["cond"]
        else:
            output_names = [f"dino_x{index}"] + [f"dino_feat{i}" for i in take] + (["dino_extra"] if first else [])
        inputs = [values[name] for name in input_names]
        path = os.path.join(out_dir, f"dino_{index}.onnx")
        entry, outputs = export_part(module, inputs, path, input_names, output_names)
        values.update(dict(zip(output_names, outputs)))
        entries.append(entry)
    with torch.no_grad():
        alpha = rgba[:, 3:4]
        expected = pe(premultiplied_rgb=rgba[:, :3] * alpha, alpha=alpha)["out_tokens"]
    error = (values["cond"] - expected).abs().max().item()
    log(f"  split-vs-upstream max abs diff: {error:.2e}")
    assert error < 1e-3, "DINO split does not reproduce SpatialDinov2"
    example.update(rgba=rgba, cond=values["cond"])
    return entries, {"image_size": size, "num_cond_tokens": int(expected.shape[1]), "dim_cond_token": int(expected.shape[2])}


class _Captured(Exception):
    pass


def export_dit(ck, flito_repo, out_dir, parts, heads_per_group, num_cond_tokens, dim_cond_token, example):
    log("FLiTo 1-step DiT")
    fu.patch_attention(heads_per_group)
    hp = ck.hparams
    num_latent = int(hp["num_latent"])
    assert float(hp.get("t_eps", 0)) == 0, "export assumes t runs 0 -> 1"
    latent_mean, latent_std = float(hp["latent_mean"]), float(hp["latent_std"])

    entries = []
    x, noise, time_tokens, ranges, index = None, None, None, [(0, 1)], 0
    while index < len(ranges):
        dit = fu.build_dit(ck, flito_repo, blocks=ranges[index] if index else (0, 1))
        if index == 0:
            ranges = split_ranges(dit.total_blocks, parts)
            dim_latent = int(dit.z_proj.in_features)
            assert len(dit.modality_blocks[0]) == 0 and dit.num_modalities == 1 and not dit.use_adaln
            noise = example.get("noise", torch.randn(1, num_latent, dim_latent, generator=torch.Generator().manual_seed(0)))
            cond = example.get("cond", torch.randn(1, num_cond_tokens, dim_cond_token))
            # Take the sequence Apple's forward feeds its first block, for one step from t=0 to t=1. Its
            # tail is the (input-independent) time tokens; the rest checks our embedding against theirs.
            captured = {}

            def grab(_module, args, kwargs):
                captured["x"] = kwargs["x"] if "x" in kwargs else args[0]
                raise _Captured

            handle = dit.shared_blocks[0].register_forward_pre_hook(grab, with_kwargs=True)
            one = torch.ones(1)
            try:
                with torch.no_grad():
                    dit(tokens=noise, t_start=0 * one, t_end=one, cfg_scale=one, cfg_start_time=0 * one,
                        cfg_end_time=one, cond=cond, modality_idxs=[0])  # fmt: skip
            except _Captured:
                pass
            handle.remove()
            x0 = captured["x"]
            seq_len = int(x0.shape[1])
            time_tokens = x0[:, num_latent + num_cond_tokens :].clone()
            del dit
            dit = fu.build_dit(ck, flito_repo, blocks=ranges[0])
        start, end = ranges[index]
        first, last = index == 0, index == len(ranges) - 1
        module = DitPart(dit, 0, end - start, first, last, time_tokens, latent_mean, latent_std)
        if first:
            with torch.no_grad():
                error = (module.embed(noise, cond) - x0).abs().max().item()
            log(f"  embedding-vs-upstream max abs diff: {error:.2e}")
            assert error < 1e-4, "DiT input embedding does not reproduce Apple's forward"
            input_names, inputs = ["noise", "cond"], [noise, cond]
        else:
            input_names, inputs = [f"dit_x{index - 1}"], [x]
        if last and not first:
            input_names, inputs = input_names + ["noise"], inputs + [noise]
        output_names = ["latent"] if last else [f"dit_x{index}"]
        path = os.path.join(out_dir, f"dit_{index}.onnx")
        entry, (x,) = export_part(module, inputs, path, input_names, output_names)
        entries.append(entry)
        del module, dit
        index += 1
    example.update(noise=noise, latent=x)
    return entries, {"num_latent": num_latent, "dim_latent": dim_latent, "seq_len": seq_len}


def export_voxel(ck, flito_repo, trellis_repo, ss_weights, out_dir, heads_per_group, num_latent, dim_latent, example):
    log("Voxel decoder + TRELLIS sparse-structure decoder")
    fu.patch_attention(heads_per_group)
    voxel = VoxelLatent(fu.build_voxel_decoder(ck, flito_repo))
    latent = example.get("latent", torch.randn(1, num_latent, dim_latent))
    entry, (ss_latent,) = export_part(voxel, [latent], os.path.join(out_dir, "voxel.onnx"), ["latent"], ["ss_latent"])
    entries = [entry]
    del voxel
    ss = fu.build_ss_decoder(trellis_repo, ss_weights)
    with torch.no_grad():
        reference = ss(ss_latent[:1])
    replaced = fu.replace_conv3d(ss)
    with torch.no_grad():
        diff = (ss(ss_latent[:1]) - reference).abs().max().item()
    log(f"  {replaced} Conv3d layers rewritten as Conv2d (max abs diff vs Conv3d {diff:.2e})")
    entry, (grid,) = export_part(ss, [ss_latent], os.path.join(out_dir, "occ.onnx"), ["ss_latent"], ["occ_logit"])
    entries.append(entry)
    log(f"  example occupancy: {int((grid >= 0).sum())} voxels")
    example.update(ss_latent=ss_latent, occ_logit=grid)
    return entries, {"grid_size": int(grid.shape[-1])}


def export_gs(ck, flito_repo, out_dir, heads_per_group, num_latent, dim_latent, grid_size, example):
    log("Gaussian decoder")
    gs = fu.build_gs_decoder(ck, flito_repo)
    perceiver = gs.perceiver
    assert perceiver.cross_attn_type == "global" and perceiver.self_attn_type == "localized_voxel"
    assert gs.region_coord_src == "input" and not gs.extra_latent_inputs and gs.latent_mlp is None
    dim = gs.point_linear.out_features
    n = 96
    coord = torch.rand(n, 3) * 2 - 1
    latent = example["latent"][0] if "latent" in example else torch.randn(num_latent, dim_latent)
    query = torch.randn(n, dim)
    cells = torch.randn(3, 40, dim)
    mask = torch.ones(3, 40)
    mask[1, 17:] = 0
    stage = {}
    stage["embed"], _ = export_part(
        GsEmbed(gs), [coord], os.path.join(out_dir, "gs_embed.onnx"), ["coord"], ["query"],
        dynamic_axes={"coord": {0: "n"}, "query": {0: "n"}},
    )  # fmt: skip
    stage["cross"], stage["self"] = [], []
    for b, block in enumerate(perceiver.blocks):
        stage["cross"].append(
            export_part(
                GsCross(block, heads_per_group), [query, latent], os.path.join(out_dir, f"gs_cross_{b}.onnx"),
                ["query", "latent"], ["query_out"], dynamic_axes={"query": {0: "n"}, "query_out": {0: "n"}},
            )[0]  # fmt: skip
        )
        layers = []
        for j in range(len(block.sa_layers)):
            layers.append(
                export_part(
                    GsSelf(block, j), [cells, mask], os.path.join(out_dir, f"gs_self_{b}_{j}.onnx"),
                    ["cells", "mask"], ["cells_out"],
                    dynamic_axes={"cells": {0: "c", 1: "l"}, "mask": {0: "c", 1: "l"}, "cells_out": {0: "c", 1: "l"}},
                )[0]  # fmt: skip
            )
        stage["self"].append(layers)
    stage["head"], _ = export_part(
        GsHead(gs), [query, coord], os.path.join(out_dir, "gs_head.onnx"), ["query", "coord"], ["gaussians"],
        dynamic_axes={"query": {0: "n"}, "coord": {0: "n"}, "gaussians": {0: "g"}},
    )  # fmt: skip
    cell_width = perceiver.self_cell_widths[0]
    assert all(w == cell_width for w in perceiver.self_cell_widths)
    voxel_width = 2.0 / grid_size
    cell_voxels = cell_width / voxel_width
    assert cell_voxels == int(cell_voxels) and (cell_voxels / 2) == int(cell_voxels / 2)
    sh_coeffs = (gs.rgb_sh_degree + 1) ** 2
    assert GAUSSIAN_DIMS == 3 + 3 * sh_coeffs + 1 + 3 + 4
    meta = {
        "dim_query": dim,
        "gaussians_per_voxel": int(gs.gs_expansion_ratio),
        "gaussian_dims": GAUSSIAN_DIMS,
        "sh_degree": int(gs.rgb_sh_degree),
        # self-attention windows, in voxels: layer j of a block uses windows shifted by (j % 2) * half a window
        "window_voxels": int(cell_voxels),
        "window_shift_voxels": int(cell_voxels // 2),
    }
    return stage, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flito-repo", required=True, help="checkout of apple-aiml-research/ml-flito")
    parser.add_argument("--trellis-repo", default=None, help="checkout of microsoft/TRELLIS (default: <flito-repo>/third_party/TRELLIS)")
    parser.add_argument("--checkpoint", required=True, help=f"flito_1step.ckpt ({CHECKPOINT_URL}), or a sparse copy from fetch_flito_weights.py")
    parser.add_argument("--ss-decoder", default=None, help="local path (no extension) of TRELLIS's ss_dec_conv3d_16l8_fp16 .json/.safetensors; default: download from the HF Hub")
    parser.add_argument("--output-dir", default="public/models")
    parser.add_argument("--stages", default="dino,dit,voxel,gs", help="comma-separated subset to (re)export")
    parser.add_argument("--dino-parts", type=int, default=3)
    parser.add_argument("--dit-parts", type=int, default=6)
    parser.add_argument("--heads-per-group", type=int, default=1, help="attention heads evaluated together in the DiT")
    parser.add_argument("--device", default="cpu", help="torch device for running the example through each part (cpu, mps, cuda)")
    parser.add_argument("--skip-verify", action="store_true", help="do not re-run exported parts with onnxruntime on the CPU (slow for the DiT)")
    parser.add_argument("--example-image", default=None, help="RGBA object image to trace with (default: random input)")
    parser.add_argument("--example", default=None, help=".npz cache of the example's tensors, carried between runs that export different --stages and usable as a reference for run_flito_onnx.py --dump")
    args = parser.parse_args()

    Settings.device, Settings.verify = args.device, not args.skip_verify
    trellis_repo = args.trellis_repo or os.path.join(args.flito_repo, "third_party", "TRELLIS")
    fu.install(args.flito_repo, trellis_repo)
    os.makedirs(args.output_dir, exist_ok=True)
    ck = fu.Checkpoint(args.checkpoint)
    stages = {name for name in args.stages.split(",") if name}

    manifest_path = os.path.join(args.output_dir, "flito_web.json")
    manifest = {"format": 1, "stages": {}}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
    manifest.update(
        model=ck.release.get("name", "flito_1step"),
        source=CHECKPOINT_URL,
        release=ck.release,
        license="Apple Machine Learning Research Model License (research use only): "
        "https://github.com/apple-aiml-research/ml-flito/blob/main/LICENSE_MODEL",
        notice="Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model "
        "License Agreement. These files are a format conversion (ONNX, float16 weights, graph split into parts) of "
        "FLiTo 1-step; DINOv2 (Apache-2.0, Meta) and the TRELLIS sparse-structure decoder (MIT, Microsoft) are "
        "included unmodified in converted form.",
    )
    meta = manifest.setdefault("meta", {})
    tokenizer = fu.tokenizer_config(args.flito_repo)
    meta.setdefault("num_latent", int(ck.hparams["num_latent"]))
    meta.setdefault("dim_latent", int(tokenizer.fpoint_encoder_config.params.dim_output))
    meta.setdefault("grid_size", 4 * int(tokenizer.voxel_decoder_config.params.res_ss_latent))  # TRELLIS upsamples 4x

    # Tensors of one example, handed from stage to stage so every part is traced and checked on realistic data.
    example: dict[str, torch.Tensor] = {}
    if args.example and os.path.exists(args.example):
        example = {key: torch.from_numpy(value) for key, value in np.load(args.example).items()}
    if args.example_image:
        import run_flito_onnx as runner  # noqa: PLC0415
        from PIL import Image  # noqa: PLC0415

        image = np.asarray(Image.open(args.example_image).convert("RGBA"))
        size = int(ck.hparams["cond_width_px"])
        example["rgba"] = torch.from_numpy(runner.to_model_input(runner.crop_and_pad(image), size))

    if "cond" in example:
        meta.setdefault("num_cond_tokens", int(example["cond"].shape[1]))
        meta.setdefault("dim_cond_token", int(example["cond"].shape[2]))

    def save_example():
        """Checkpoint progress after a stage: the example tensors and the manifest so far."""
        if args.example:
            np.savez(args.example, **{key: value.numpy() for key, value in example.items()})
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

    if "dino" in stages:
        manifest["stages"]["dino"], dino_meta = export_dino(ck, args.output_dir, args.dino_parts, example)
        meta.update(dino_meta)
        save_example()
    if "dit" in stages:
        manifest["stages"]["dit"], dit_meta = export_dit(
            ck, args.flito_repo, args.output_dir, args.dit_parts, args.heads_per_group,
            meta["num_cond_tokens"], meta["dim_cond_token"], example,
        )  # fmt: skip
        meta.update(dit_meta)
        save_example()
    if "voxel" in stages:
        manifest["stages"]["voxel"], voxel_meta = export_voxel(
            ck, args.flito_repo, trellis_repo, args.ss_decoder, args.output_dir, 2,
            meta["num_latent"], meta["dim_latent"], example,
        )  # fmt: skip
        meta.update(voxel_meta)
        save_example()
    if "gs" in stages:
        manifest["stages"]["gs"], gs_meta = export_gs(
            ck, args.flito_repo, args.output_dir, 2, meta["num_latent"], meta["dim_latent"], meta["grid_size"], example
        )
        meta.update(gs_meta)
        save_example()

    def entries(node):
        if isinstance(node, dict):
            if "file" in node:
                yield node
            else:
                for value in node.values():
                    yield from entries(value)
        else:
            for value in node:
                yield from entries(value)

    for entry in entries(manifest["stages"]):
        digest = hashlib.sha256()
        with open(os.path.join(args.output_dir, entry["file"]), "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                digest.update(block)
        entry["sha256"] = digest.hexdigest()[:16]  # the browser keys its cache on this

    def total(node):
        if isinstance(node, dict):
            return node["bytes"] if "file" in node else sum(total(v) for v in node.values())
        return sum(total(v) for v in node)

    manifest["total_bytes"] = total(manifest["stages"])
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    log(f"manifest: {manifest_path}  total {manifest['total_bytes'] / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
