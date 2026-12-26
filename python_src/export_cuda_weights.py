"""Export a CapablancaNet checkpoint (.pth[:ema|:model]) to CBW1 binary format
for the native C++/CUDA inference engine (cuda_engine/).

Weights are pre-packed for zero-transpose NHWC Tensor Core execution:
  - Conv3x3 weights (Out, In, 3, 3) -> (Out, 3, 3, In) FP16
  - Ray block val/gate/kn projections fused into one (296, C) FP16 matrix
  - Per-block RPB tables pre-expanded to (H, 80, 80) FP16
  - Norm weights/biases stored in FP32; Linear biases stored in FP16
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from typing import List, Tuple

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python_src"))

from model import build_net_from_state_dict, describe_arch, pick_state_dict, split_weights  # noqa: E402
from ray_scan_triton import build_ray_and_knight_tables  # noqa: E402

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_I32 = 2


def _as_np(t: torch.Tensor, dtype_code: int) -> np.ndarray:
    arr = t.detach().cpu()
    if dtype_code == DTYPE_F32:
        return np.ascontiguousarray(arr.float().numpy(), dtype=np.float32)
    if dtype_code == DTYPE_F16:
        return np.ascontiguousarray(arr.float().numpy(), dtype=np.float16)
    if dtype_code == DTYPE_I32:
        return np.ascontiguousarray(arr.numpy(), dtype=np.int32)
    raise ValueError(f"Unsupported dtype_code={dtype_code}")


def export_cbw1_from_net(net, dst: str, log=None) -> str:
    """Export an in-memory CapablancaNet to CBW1 binary format."""
    net = net._orig_mod if hasattr(net, "_orig_mod") else net
    was_training = net.training
    if was_training:
        net.eval()

    try:
        if log is not None:
            log(f"Exporting CBW1: {describe_arch(net)}")

        # Validate supported architecture features for the current CUDA engine kernels.
        if not net.attn_policy:
            raise ValueError("cuda_engine currently requires attn_policy=True")
        if net.num_registers > 0 or net.dca_k > 0 or net.hyper_streams > 0 or net.interleave_conv:
            raise ValueError("cuda_engine does not yet support registers/dca/hyper/interleave")
        if net.smolgen_dim > 0 and net.smolgen_mode != "dense":
            raise ValueError("cuda_engine currently supports smolgen_mode='dense' only")
        if not net.use_rmsnorm or not net.qk_norm or not net.swiglu or net.qkv_bias:
            raise ValueError("cuda_engine expects rmsnorm + qk_norm + swiglu + no-qkv-bias (8.x family)")

        C = int(net.num_channels)
        n_res = int(net.num_res_blocks)
        n_tb = int(net.num_transformer_blocks)
        heads = int(net.transformer_heads)
        ffn_hidden = int(net.transformer_blocks[0].ffn.w_out.in_features) if n_tb > 0 else 0
        smolgen_dim = int(net.smolgen_dim)
        has_ray = int(bool(net.ray_scan))
        has_mlh = int(bool(net.enable_mlh))
        has_verr = int(bool(net.enable_value_error_head))
        # Encode wide_value in reserved field (0 = narrow, 1 = wide)
        v_ch = 32 if net.wide_value else 8
        v_hid = 512 if net.wide_value else 256
        reserved = (v_ch << 16) | v_hid

        tensors: List[Tuple[str, int, np.ndarray]] = []

        def add(name: str, t: torch.Tensor, dt: int):
            tensors.append((name, dt, _as_np(t, dt)))

        def add_conv3x3(name: str, w: torch.Tensor):
            # (Out, In, 3, 3) -> (Out, 3, 3, In) FP16 for NHWC im2col GEMM
            packed = w.permute(0, 2, 3, 1).contiguous().view(w.shape[0], -1)
            add(name, packed, DTYPE_F16)

        def add_conv1x1(name: str, w: torch.Tensor):
            add(name, w.squeeze(-1).squeeze(-1).contiguous(), DTYPE_F16)

        # input_conv
        add_conv3x3("input_conv.weight", net.input_conv.net[0].weight)
        add("input_conv.gn_weight", net.input_conv.net[1].weight, DTYPE_F32)
        add("input_conv.gn_bias", net.input_conv.net[1].bias, DTYPE_F32)

        # res_blocks
        for i, blk in enumerate(net.res_blocks):
            p = f"res.{i}"
            add_conv3x3(f"{p}.conv1.weight", blk.conv1.weight)
            add(f"{p}.bn1.weight", blk.bn1.weight, DTYPE_F32)
            add(f"{p}.bn1.bias", blk.bn1.bias, DTYPE_F32)
            add_conv3x3(f"{p}.conv2.weight", blk.conv2.weight)
            add(f"{p}.bn2.weight", blk.bn2.weight, DTYPE_F32)
            add(f"{p}.bn2.bias", blk.bn2.bias, DTYPE_F32)
            add(f"{p}.se1.weight", blk.se[2].weight, DTYPE_F16)
            add(f"{p}.se1.bias", blk.se[2].bias, DTYPE_F16)
            add(f"{p}.se2.weight", blk.se[4].weight, DTYPE_F16)
            add(f"{p}.se2.bias", blk.se[4].bias, DTYPE_F16)

        # ray_blocks + geometry tables
        if has_ray:
            tbls = build_ray_and_knight_tables(net.BOARD_H, net.BOARD_W)
            for k in ("ray_dir", "ray_sq_rev", "ray_block_lens", "kn_nbrs"):
                add(f"geom.{k}", tbls[k], DTYPE_I32)
            add("geom.kn_inv_deg", tbls["kn_inv_deg"], DTYPE_F32)
            for i, rb in enumerate(net.ray_blocks):
                p = f"ray.{i}"
                w_cat = torch.cat((rb.val_proj.weight, rb.gate_proj.weight, rb.kn_proj.weight), dim=0)
                add(f"{p}.norm.weight", rb.norm.weight, DTYPE_F32)
                add(f"{p}.proj.weight", w_cat, DTYPE_F16)
                add(f"{p}.gate.bias", rb.gate_proj.bias, DTYPE_F32)
                add(f"{p}.out.weight", rb.out_proj.weight, DTYPE_F16)
                add(f"{p}.out.bias", rb.out_proj.bias, DTYPE_F16)

        if net.abs_pos_embed:
            add("pos_embed", net.pos_embed.squeeze(0), DTYPE_F16)
        else:
            add("pos_embed", torch.zeros(net.BOARD_H * net.BOARD_W, C), DTYPE_F16)

        if smolgen_dim > 0:
            add("smolgen_shared.weight", net.smolgen_shared.weight, DTYPE_F16)

        # transformer_blocks
        for i, tb in enumerate(net.transformer_blocks):
            p = f"tb.{i}"
            add(f"{p}.ln1.weight", tb.ln1.weight, DTYPE_F32)
            add(f"{p}.qkv.weight", tb.attn.qkv.weight, DTYPE_F16)
            add(f"{p}.q_norm.weight", tb.attn.q_norm.weight, DTYPE_F32)
            add(f"{p}.k_norm.weight", tb.attn.k_norm.weight, DTYPE_F32)
            with torch.no_grad():
                rpb_mat = tb.attn.rpb()  # (H, 80, 80)
            add(f"{p}.rpb", rpb_mat, DTYPE_F16)
            if smolgen_dim > 0:
                sg = tb.attn.smolgen
                add(f"{p}.sg.compress.weight", sg.compress.weight, DTYPE_F16)
                add(f"{p}.sg.dense1.weight", sg.dense1.weight, DTYPE_F16)
                add(f"{p}.sg.ln1.weight", sg.ln1.weight, DTYPE_F32)
                add(f"{p}.sg.dense2.weight", sg.dense2.weight, DTYPE_F16)
                add(f"{p}.sg.ln2.weight", sg.ln2.weight, DTYPE_F32)
            add(f"{p}.out.weight", tb.attn.out_proj.weight, DTYPE_F16)
            add(f"{p}.out.bias", tb.attn.out_proj.bias, DTYPE_F16)
            add(f"{p}.ln2.weight", tb.ln2.weight, DTYPE_F32)
            add(f"{p}.ffn.w_in.weight", tb.ffn.w_in.weight, DTYPE_F16)
            add(f"{p}.ffn.w_in.bias", tb.ffn.w_in.bias, DTYPE_F16)
            add(f"{p}.ffn.w_out.weight", tb.ffn.w_out.weight, DTYPE_F16)
            add(f"{p}.ffn.w_out.bias", tb.ffn.w_out.bias, DTYPE_F16)

        # policy_head (base + optional optimistic delta merged at policy_optimism if needed)
        ph = net.policy_head
        add("policy.q.weight", ph.q_proj.weight, DTYPE_F16)
        add("policy.q.bias", ph.q_proj.bias, DTYPE_F16)
        add("policy.k.weight", ph.k_proj.weight, DTYPE_F16)
        add("policy.k.bias", ph.k_proj.bias, DTYPE_F16)
        add("policy.pq.weight", ph.promo_q.weight, DTYPE_F16)
        add("policy.pq.bias", ph.promo_q.bias, DTYPE_F16)
        add("policy.pk.weight", ph.promo_k.weight, DTYPE_F16)
        add("policy.pk.bias", ph.promo_k.bias, DTYPE_F16)

        opt_alpha = float(getattr(net, "policy_optimism", 0.0))
        if getattr(net, "enable_optimistic_policy", False) and opt_alpha != 0.0:
            oph = net.opt_policy_head
            add("opt_policy.q.weight", oph.q_proj.weight, DTYPE_F16)
            add("opt_policy.q.bias", oph.q_proj.bias, DTYPE_F16)
            add("opt_policy.k.weight", oph.k_proj.weight * opt_alpha, DTYPE_F16)
            add("opt_policy.k.bias", oph.k_proj.bias * opt_alpha, DTYPE_F16)
            add("opt_policy.pq.weight", oph.promo_q.weight, DTYPE_F16)
            add("opt_policy.pq.bias", oph.promo_q.bias, DTYPE_F16)
            add("opt_policy.pk.weight", oph.promo_k.weight * opt_alpha, DTYPE_F16)
            add("opt_policy.pk.bias", oph.promo_k.bias * opt_alpha, DTYPE_F16)

        if getattr(net, "enable_q_head", False) and hasattr(net, "q_head"):
            qh = net.q_head
            add("q_head.q.weight", qh.q_proj.weight, DTYPE_F16)
            add("q_head.q.bias", qh.q_proj.bias, DTYPE_F16)
            add("q_head.k.weight", qh.k_proj.weight, DTYPE_F16)
            add("q_head.k.bias", qh.k_proj.bias, DTYPE_F16)
            add("q_head.pq.weight", qh.promo_q.weight, DTYPE_F16)
            add("q_head.pq.bias", qh.promo_q.bias, DTYPE_F16)
            add("q_head.pk.weight", qh.promo_k.weight, DTYPE_F16)
            add("q_head.pk.bias", qh.promo_k.bias, DTYPE_F16)

        # value_head (Conv1x1 -> GroupNorm -> Mish -> Flatten(NCHW) -> Linear -> Mish -> Linear)
        vh = net.value_head
        add_conv1x1("value.conv.weight", vh[0].weight)
        add("value.gn.weight", vh[1].weight, DTYPE_F32)
        add("value.gn.bias", vh[1].bias, DTYPE_F32)
        add("value.fc1.weight", vh[4].weight, DTYPE_F16)
        add("value.fc1.bias", vh[4].bias, DTYPE_F16)
        add("value.fc2.weight", vh[6].weight, DTYPE_F16)
        add("value.fc2.bias", vh[6].bias, DTYPE_F16)

        # mlh_head
        if has_mlh:
            mh = net.mlh_head
            add_conv1x1("mlh.conv.weight", mh[0].weight)
            add("mlh.gn.weight", mh[1].weight, DTYPE_F32)
            add("mlh.gn.bias", mh[1].bias, DTYPE_F32)
            add("mlh.fc1.weight", mh[4].weight, DTYPE_F16)
            add("mlh.fc1.bias", mh[4].bias, DTYPE_F16)
            add("mlh.fc2.weight", mh[6].weight, DTYPE_F16)
            add("mlh.fc2.bias", mh[6].bias, DTYPE_F16)

        # value_error_head
        if has_verr:
            eh = net.value_error_head
            add("verr.fc1.weight", eh[0].weight, DTYPE_F16)
            add("verr.fc1.bias", eh[0].bias, DTYPE_F16)
            add("verr.fc2.weight", eh[2].weight, DTYPE_F16)
            add("verr.fc2.bias", eh[2].bias, DTYPE_F16)

        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(b"CBW1")
            f.write(struct.pack(
                "<12I",
                1, C, n_res, n_tb, heads, ffn_hidden, smolgen_dim,
                has_ray, has_mlh, has_verr, len(tensors), reserved,
            ))
            for name, dt, arr in tensors:
                nb = name.encode("utf-8")
                raw = arr.tobytes()
                f.write(struct.pack("<III", len(nb), dt, arr.ndim))
                f.write(nb)
                f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
                f.write(struct.pack("<Q", len(raw)))
                f.write(raw)

        size_mb = os.path.getsize(dst) / (1024 * 1024)
        if log is not None:
            log(f"CBW1 saved: {dst} ({len(tensors)} tensors, {size_mb:.2f} MiB)")
        return dst
    finally:
        if was_training:
            net.train()


def export_cbw1(src: str, dst: str, log=print) -> str:
    src_path, which = split_weights(src)
    ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
    raw_sd = pick_state_dict(ckpt, which)
    net, sd = build_net_from_state_dict(raw_sd)
    res = net.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise RuntimeError(f"Weight mismatch: missing={res.missing_keys[:5]}, unexpected={res.unexpected_keys[:5]}")
    net.eval()
    if log is not None:
        log(f"Exporting CBW1 ({which}): {describe_arch(net)}")
    return export_cbw1_from_net(net, dst, log=log)


def main():
    ap = argparse.ArgumentParser(description="Export CapablancaNet checkpoint to CBW1 for cuda_engine")
    ap.add_argument("checkpoint", help="Path to .pth[:ema|:model]")
    ap.add_argument("output", help="Output .cbw1 path")
    args = ap.parse_args()
    export_cbw1(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
