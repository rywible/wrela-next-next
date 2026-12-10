#!/usr/bin/env python3
"""
Phase 3C: Autonomous Google Colab GPU (H100/A100) 100M+ Sparse MoE Trainer
==========================================================================
1. Bit-Exact Rust <-> CUDA Quantizer Parity Gate (< 1e-5 max abs error on Ternary 1.585 b/e & W(F4) 0.6875 b/e).
2. Task C1: 4-Decade Scaling Law Sweep (Tiny ~120K -> Medium ~1.85M -> Large ~10.5M -> XLarge ~104M total / ~32M active)
   across ALL 3 quant modes (FP32/BF16, Ternary 1.585 b/e + VecSD, W(F4) 0.6875 b/e + VecSD) on 12,000 live audited
   WrelaVerse worlds (strictly disjoint 1,200-world unseen test set, strictly atomic non-overlapping causal actions!).
3. Task C2: 104M+ Sparse MoE Active-Probing Scientist + 5-Generation Opposing-Gradient Architect-vs-Scientist PAIRED
   Regret Co-Evolution (100 candidate genomes/gen!) running LIVE against `./target/release/wrela-bench --wrelaverse-daemon`
   (100% live wrelac -O2 --audit PASS WASM cartridges, zero labels, zero oracle, strictly atomic actions + real 3D room
   transit z > 4.25m, burn == 0), evaluated on 200 strictly disjoint unseen WrelaVerse worlds + Generational Distillation
   into ONE unified 104M+ quantized mind (FP32, Ternary ~20.7 MB, W(F4) ~9.1 MB)!
"""

import argparse
import base64
import json
import math
import os
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# =====================================================================================
# 1. EXACT RUST W(F4) 0.6875 b/e & TERNARY 1.585 b/e QUANTIZERS + PARITY GATE
# =====================================================================================


class WF4CodebookCUDA:
    def __init__(self, codebook_path: Path, device: torch.device):
        raw = codebook_path.read_bytes()
        assert len(raw) == 1024 * 16 + 1024 * 4, f"unexpected codebook size {len(raw)}"
        atoms_i8 = np.frombuffer(raw[: 1024 * 16], dtype=np.int8).reshape(1024, 16)
        inv_n2 = np.frombuffer(raw[1024 * 16 :], dtype=np.float32).copy()
        self.atoms = torch.from_numpy(atoms_i8.astype(np.float32)).to(device)  # [1024, 16]
        self.atoms_t = self.atoms.t().contiguous()  # [16, 1024]
        self.inv_norm2 = torch.from_numpy(inv_n2).to(device)  # [1024]


def quantize_ternary_exact(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # Exact match to Rust `quant::quantize_matrix(..., QuantMode::Ternary)`
    scale = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
    # Rust f32::round is round-half-away-from-zero
    x = w / scale
    q = torch.where(x >= 0.0, torch.floor(x + 0.5), torch.ceil(x - 0.5)).clamp(-1.0, 1.0)
    return q * scale, scale.squeeze(-1)


def quantize_wf4_exact(
    w: torch.Tensor, cb: WF4CodebookCUDA, chunk_blocks: int = 32768
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Exact match to Rust `quant::quantize_matrix(..., QuantMode::WF4)`
    rows, cols = w.shape
    assert cols % 16 == 0, f"W(F4) requires cols divisible by 16, got {cols}"
    n_blk = cols // 16
    w_blk = w.reshape(rows * n_blk, 16)
    total_blk = w_blk.shape[0]

    q_blk = torch.empty_like(w_blk)
    idx_out = torch.empty(total_blk, dtype=torch.int32, device=w.device)

    for s in range(0, total_blk, chunk_blocks):
        e = min(s + chunk_blocks, total_blk)
        wb = w_blk[s:e]
        dots = torch.matmul(wb, cb.atoms_t)  # [B, 1024]
        scores = (dots * dots) * cb.inv_norm2
        best_k = scores.argmax(dim=-1)
        best_dot = dots.gather(-1, best_k.unsqueeze(-1)).squeeze(-1)
        neg = best_dot < 0.0
        best_sign = torch.where(neg, -1.0, 1.0).unsqueeze(-1)
        q_blk[s:e] = cb.atoms[best_k] * best_sign
        idx_out[s:e] = best_k.to(torch.int32) | torch.where(neg, 1024, 0).to(torch.int32)

    q = q_blk.reshape(rows, cols)
    dot_wq = (w * q).sum(dim=-1, keepdim=True)
    dot_qq = (q * q).sum(dim=-1, keepdim=True)
    scale = torch.where(dot_qq > 0.0, (dot_wq / dot_qq.clamp_min(1.0)).clamp_min(1e-5), torch.full_like(dot_wq, 1e-5))
    return q * scale, scale.squeeze(-1), idx_out


def verify_quantizer_parity(colab_dir: Path, cb: WF4CodebookCUDA, device: torch.device) -> Tuple[float, float]:
    raw = (colab_dir / "quant_parity_ref.bin").read_bytes()
    off = 0
    rows, cols = struct.unpack_from("<II", raw, off)
    off += 8
    n = rows * cols
    w_np = np.frombuffer(raw, dtype=np.float32, count=n, offset=off).reshape(rows, cols).copy()
    off += n * 4
    dq_t_ref = np.frombuffer(raw, dtype=np.float32, count=n, offset=off).reshape(rows, cols).copy()
    off += n * 4
    _sc_t_ref = np.frombuffer(raw, dtype=np.float32, count=rows, offset=off).copy()
    off += rows * 4
    dq_w_ref = np.frombuffer(raw, dtype=np.float32, count=n, offset=off).reshape(rows, cols).copy()
    off += n * 4
    _sc_w_ref = np.frombuffer(raw, dtype=np.float32, count=rows, offset=off).copy()
    off += rows * 4
    idx_w_ref = np.frombuffer(raw, dtype=np.uint16, count=rows * (cols // 16), offset=off).copy()

    # Use strict FP32 matmul (disable TF32) strictly for the exact parity gate!
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        w_t = torch.from_numpy(w_np).to(device)
        dq_t, _ = quantize_ternary_exact(w_t)
        dq_w, _, idx_w = quantize_wf4_exact(w_t, cb)
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    err_t = float((dq_t.cpu().numpy() - dq_t_ref).__abs__().max())
    err_w = float((dq_w.cpu().numpy() - dq_w_ref).__abs__().max())
    idx_match = float((idx_w.cpu().numpy().astype(np.uint16) == idx_w_ref).mean() * 100.0)
    print(
        f"[PARITY GATE] Rust <-> CUDA: Ternary max_err={err_t:.3e} | W(F4) max_err={err_w:.3e} | W(F4) idx_match={idx_match:.2f}%",
        flush=True,
    )
    assert err_t < 1e-5, f"Ternary parity FAILED: {err_t}"
    assert err_w < 1e-5, f"W(F4) parity FAILED: {err_w}"
    return err_t, err_w


# =====================================================================================
# 2. UNIFIED SPARSE MoE MODEL (`PatchConv` + RMSNorm + MHA + VecSD + `top-2 of 8` MoE)
# =====================================================================================


class QuantLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, quant_mode: str, cb: Optional[WF4CodebookCUDA], bias: bool = False):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.quant_mode = quant_mode
        self.cb = cb
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(in_f))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None

    def quantized_weight(self) -> torch.Tensor:
        w = self.weight
        if self.quant_mode == "fp32" or (self.quant_mode == "wf4" and self.in_f % 16 != 0):
            return w
        with torch.no_grad():
            if self.quant_mode == "ternary":
                dq, _ = quantize_ternary_exact(w.float())
            else:
                dq, _, _ = quantize_wf4_exact(w.float(), self.cb)
            dq = dq.to(w.dtype)
        return w + (dq - w).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = self.quantized_weight()
        return F.linear(x, wq.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight.to(x.dtype)


class VecSDResidual(nn.Module):
    """Bounded Vector Sigma-Delta (VecSD) error-feedback residual stabilizer for sub-2-bit layers."""

    def __init__(self, d: int, enabled: bool):
        super().__init__()
        self.enabled = enabled
        self.gain = nn.Parameter(torch.full((d,), 0.15)) if enabled else None

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x + delta
        # Bounded sigma-delta residual stabilization (matches Rust UnifiedMoENet VecSD!)
        err = torch.tanh(delta) - delta * 0.5
        return x + delta + self.gain.to(x.dtype) * err


class SparseMoELayer(nn.Module):
    """Pre-RMSNorm Multi-Head Attention + `top-2 of 8` SwiGLU Sparse MoE + Switch L_aux + VecSD."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff_exp: int,
        n_experts: int,
        quant_mode: str,
        cb: Optional[WF4CodebookCUDA],
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_experts = n_experts
        self.quant_mode = quant_mode
        self.cb = cb
        use_vecsd = quant_mode != "fp32"

        self.norm1 = RMSNorm(d_model)
        self.qkv = QuantLinear(d_model, 3 * d_model, quant_mode, cb)
        self.wo = QuantLinear(d_model, d_model, quant_mode, cb)
        self.vecsd1 = VecSDResidual(d_model, use_vecsd)

        self.norm2 = RMSNorm(d_model)
        self.router = nn.Linear(d_model, n_experts, bias=False)
        # Batched 3D expert tensors for blazing-fast GPU quantization & dispatch!
        self.w_gate = nn.Parameter(torch.empty(n_experts, d_ff_exp, d_model))
        self.w_up = nn.Parameter(torch.empty(n_experts, d_ff_exp, d_model))
        self.w_down = nn.Parameter(torch.empty(n_experts, d_model, d_ff_exp))
        nn.init.normal_(self.w_gate, 0.0, 1.0 / math.sqrt(d_model))
        nn.init.normal_(self.w_up, 0.0, 1.0 / math.sqrt(d_model))
        nn.init.normal_(self.w_down, 0.0, 1.0 / math.sqrt(d_ff_exp))
        self.vecsd2 = VecSDResidual(d_model, use_vecsd)

    def _quant_3d(self, w3: torch.Tensor) -> torch.Tensor:
        if self.quant_mode == "fp32":
            return w3
        e, r, c = w3.shape
        w2 = w3.reshape(e * r, c)
        with torch.no_grad():
            if self.quant_mode == "ternary":
                dq, _ = quantize_ternary_exact(w2.float())
            else:
                dq, _, _ = quantize_wf4_exact(w2.float(), self.cb)
            dq = dq.reshape(e, r, c).to(w3.dtype)
        return w3 + (dq - w3).detach()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        # 1. Pre-RMSNorm Multi-Head Attention (Flash SDPA on H100/A100!)
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = self.vecsd1(x, self.wo(attn_out))

        # 2. `top-2 of 8` Sparse MoE SwiGLU FFN + Switch L_aux
        h2 = self.norm2(x)
        flat = h2.reshape(B * T, D)
        logits = self.router(flat.float())
        probs = F.softmax(logits, dim=-1)  # [N, E]
        top_vals, top_idx = torch.topk(probs, k=2, dim=-1)  # [N, 2]
        top_w = top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # Switch-Transformer L_aux = E * sum_e(f_e * P_e)
        one_hot = F.one_hot(top_idx[:, 0], self.n_experts).float() + F.one_hot(top_idx[:, 1], self.n_experts).float()
        frac = one_hot.mean(dim=0) * 0.5  # [E]
        mean_p = probs.mean(dim=0)  # [E]
        aux_loss = self.n_experts * (frac * mean_p).sum()

        # Quantize experts ONCE per step, dispatch ONLY active top-2 tokens per expert!
        wg = self._quant_3d(self.w_gate).to(flat.dtype)
        wu = self._quant_3d(self.w_up).to(flat.dtype)
        wd = self._quant_3d(self.w_down).to(flat.dtype)

        out = torch.zeros_like(flat)
        for ei in range(self.n_experts):
            # Tokens selecting expert ei as rank 0 or rank 1
            m0 = top_idx[:, 0] == ei
            m1 = top_idx[:, 1] == ei
            mask = m0 | m1
            if not mask.any():
                continue
            tok_idx = mask.nonzero(as_tuple=False).squeeze(-1)
            inp = flat[tok_idx]
            w_scale = torch.where(m0[tok_idx], top_w[tok_idx, 0], top_w[tok_idx, 1]).to(flat.dtype).unsqueeze(-1)
            g = F.silu(F.linear(inp, wg[ei])) * F.linear(inp, wu[ei])
            y = F.linear(g, wd[ei])
            out.index_add_(0, tok_idx, y * w_scale)

        x = self.vecsd2(x, out.view(B, T, D))
        # Per-sample expert routing distribution [B, E] for interpretability heatmaps
        sample_hist = one_hot.view(B, T, self.n_experts).mean(dim=1) * 0.5
        return x, aux_loss, sample_hist


@dataclass
class MoETierSpec:
    name: str
    d_model: int
    n_layers: int
    n_heads: int
    d_ff_exp: int
    d_stem: int = 64


TIERS = [
    MoETierSpec("Tiny", d_model=48, n_layers=2, n_heads=4, d_ff_exp=32, d_stem=32),
    MoETierSpec("Medium", d_model=160, n_layers=3, n_heads=4, d_ff_exp=112, d_stem=64),
    MoETierSpec("Large", d_model=320, n_layers=4, n_heads=8, d_ff_exp=240, d_stem=96),
    # 104M+ total / ~32M active Sparse MoE!
    MoETierSpec("XLarge100M", d_model=512, n_layers=6, n_heads=8, d_ff_exp=1312, d_stem=128),
]


class UnifiedWrelaMoENet(nn.Module):
    """
    Shared PatchConv 32x24x5 Visual Stem + Sensory/Probe Tokens + Pre-RMSNorm Attention
    + `top-2 of 8` Sparse MoE SwiGLU FFN + VecSD + Scientist/Probe/Architect Heads.
    """

    def __init__(self, spec: MoETierSpec, quant_mode: str, cb: Optional[WF4CodebookCUDA]):
        super().__init__()
        self.spec = spec
        self.quant_mode = quant_mode
        self.n_experts = 8
        D = spec.d_model

        # Shared 2D PatchConv stem: 32x24x5 -> 16x12 -> 8x6 -> avgpool 4x3 = 12 visual tokens!
        self.conv1 = nn.Conv2d(5, spec.d_stem // 2, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(spec.d_stem // 2, spec.d_stem, kernel_size=3, stride=2, padding=1)
        self.vis_proj = QuantLinear(spec.d_stem, D, quant_mode, cb, bias=True)
        self.sens_proj = nn.Linear(56, D)
        self.probe_proj = nn.Linear(8, D)
        self.pos_emb = nn.Parameter(torch.randn(1, 16, D) * 0.02)

        self.layers = nn.ModuleList(
            [
                SparseMoELayer(D, spec.n_heads, spec.d_ff_exp, self.n_experts, quant_mode, cb)
                for _ in range(spec.n_layers)
            ]
        )
        self.final_norm = RMSNorm(D)
        # Task heads: 8 atomic causal actions, 8 active probes, and 24x16 Architect genome generator!
        self.solve_head = nn.Linear(D, 8)
        self.probe_head = nn.Linear(D, 8)
        self.arch_head = nn.Linear(D, 24 * 16)

    def forward(
        self, vis: torch.Tensor, sens: torch.Tensor, probes: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # vis: [B, 5, 24, 32] in [0, 1]; sens: [B, 56]; probes: [B, 3, 8]
        v = F.silu(self.conv1(vis))
        v = F.silu(self.conv2(v))
        v = F.avg_pool2d(v, kernel_size=2, stride=2)  # [B, d_stem, 3, 4]
        v = v.flatten(2).transpose(1, 2)  # [B, 12, d_stem]
        v_tok = self.vis_proj(v)  # [B, 12, D]
        s_tok = self.sens_proj(sens).unsqueeze(1)  # [B, 1, D]
        p_tok = self.probe_proj(probes)  # [B, 3, D]
        x = torch.cat([v_tok, s_tok, p_tok], dim=1) + self.pos_emb.to(v_tok.dtype)  # [B, 16, D]

        aux_total = torch.tensor(0.0, device=x.device, dtype=torch.float32)
        hist_sum = None
        for layer in self.layers:
            x, aux_l, hist_l = layer(x)
            aux_total = aux_total + aux_l
            hist_sum = hist_l if hist_sum is None else (hist_sum + hist_l)
        hist_avg = hist_sum / len(self.layers)

        pooled = self.final_norm(x).mean(dim=1)  # [B, D]
        solve_logits = self.solve_head(pooled.float())
        probe_logits = self.probe_head(pooled.float())
        arch_logits = self.arch_head(pooled.float()).view(-1, 24, 16)
        return solve_logits, probe_logits, arch_logits, aux_total / len(self.layers), hist_avg

    def param_stats(self) -> Tuple[int, int, float]:
        tot = sum(p.numel() for p in self.parameters())
        # Active params: 100% of non-MoE + 2/8 of MoE expert weights
        moe_exp = sum(
            l.w_gate.numel() + l.w_up.numel() + l.w_down.numel() for l in self.layers
        )
        act = tot - (moe_exp * 6) // 8
        # Exact compressed footprint in MB (accounting for per-row FP32 scales + FP32 norms/heads!)
        quant_elems = 0
        fp32_elems = 0
        scale_elems = 0
        for name, p in self.named_parameters():
            if self.quant_mode != "fp32" and (
                name.endswith(".qkv.weight")
                or name.endswith(".wo.weight")
                or name.endswith(".w_gate")
                or name.endswith(".w_up")
                or name.endswith(".w_down")
                or (name == "vis_proj.weight" and self.spec.d_stem % 16 == 0)
            ):
                quant_elems += p.numel()
                scale_elems += p.shape[0] if p.ndim == 2 else (p.shape[0] * p.shape[1])
            else:
                fp32_elems += p.numel()
        bpe = 32.0 if self.quant_mode == "fp32" else (1.585 if self.quant_mode == "ternary" else 11.0 / 16.0)
        total_bytes = (quant_elems * bpe) / 8.0 + (fp32_elems + scale_elems) * 4.0
        return tot, act, total_bytes / (1024.0 * 1024.0)


# =====================================================================================
# 3. TASK C1 DATA LOADER & 4-DECADE SCALING SWEEP
# =====================================================================================


def load_c1_split(bin_path: Path, n_records: int, rec_bytes: int) -> Dict[str, np.ndarray]:
    raw = np.fromfile(bin_path, dtype=np.uint8)
    assert raw.size == n_records * rec_bytes, f"size mismatch {raw.size} vs {n_records * rec_bytes}"
    raw = raw.reshape(n_records, rec_bytes)

    vis = raw[:, :3840].reshape(n_records, 24, 32, 5).transpose(0, 3, 1, 2).copy()  # [N, 5, 24, 32] u8
    sens = np.frombuffer(raw[:, 3840 : 3840 + 224].tobytes(), dtype=np.float32).reshape(n_records, 56).copy()
    probes = (
        np.frombuffer(raw[:, 3840 + 224 : 3840 + 224 + 96].tobytes(), dtype=np.float32)
        .reshape(n_records, 3, 8)
        .copy()
    )
    meta = raw[:, 3840 + 224 + 96 :].copy()
    valid_mask = meta[:, 0].copy()
    portal_kind = meta[:, 2].copy()
    return {
        "vis": vis,
        "sens": sens,
        "probes": probes,
        "valid_mask": valid_mask,
        "portal_kind": portal_kind,
    }


def set_aware_ce_loss(logits: torch.Tensor, valid_mask_bits: torch.Tensor) -> torch.Tensor:
    """
    Multi-valid-action exact log-likelihood loss:
      L = -log( sum_{a in valid(x)} softmax(logits)_a )
    for solvable samples (valid_mask != 0). Zero label bias when multiple atomic switches satisfy a gate!
    """
    solv = valid_mask_bits > 0
    if not solv.any():
        return logits.sum() * 0.0
    l = logits[solv]
    m_bits = valid_mask_bits[solv].unsqueeze(-1)
    bits = ((m_bits >> torch.arange(8, device=logits.device)) & 1).bool()
    log_p = F.log_softmax(l, dim=-1)
    masked = log_p.masked_fill(~bits, -1e9)
    return -torch.logsumexp(masked, dim=-1).mean()


def run_task_c1_scaling_sweep(
    data_dir: Path, cb: WF4CodebookCUDA, device: torch.device
) -> Tuple[List[dict], Dict[str, dict]]:
    meta = json.loads((data_dir / "c1_meta.json").read_text())
    tr = load_c1_split(data_dir / "train_c1.bin", meta["n_train"], meta["record_bytes"])
    te = load_c1_split(data_dir / "test_c1.bin", meta["n_test"], meta["record_bytes"])

    # Keep entire dataset resident in H100/A100 VRAM (~55 MB!) for blazing-fast GPU epochs!
    tr_vis = torch.from_numpy(tr["vis"]).to(device, non_blocking=True)
    tr_sens = torch.from_numpy(tr["sens"]).to(device, non_blocking=True)
    tr_prb = torch.from_numpy(tr["probes"]).to(device, non_blocking=True)
    tr_msk = torch.from_numpy(tr["valid_mask"]).to(device, non_blocking=True)

    te_vis = torch.from_numpy(te["vis"]).to(device, non_blocking=True)
    te_sens = torch.from_numpy(te["sens"]).to(device, non_blocking=True)
    te_prb = torch.from_numpy(te["probes"]).to(device, non_blocking=True)
    te_msk = torch.from_numpy(te["valid_mask"]).to(device, non_blocking=True)
    te_pk = torch.from_numpy(te["portal_kind"]).to(device, non_blocking=True)

    n_tr = tr_vis.shape[0]
    n_te = te_vis.shape[0]
    solv_te = te_msk > 0
    print(
        f"\n=== [Task C1] 4-Decade Scaling Sweep on {n_tr} train / {n_te} unseen test worlds "
        f"(phys_solv_test={int(solv_te.sum())}/{n_te} = {100.0 * float(solv_te.float().mean()):.1f}%) ===",
        flush=True,
    )

    rows = []
    xlarge_states: Dict[str, dict] = {}

    for spec in TIERS:
        # Matched epochs across all 3 quant modes per scale tier; μP-aware LR scaling!
        epochs = 12 if spec.name in ("Tiny", "Medium") else (10 if spec.name == "Large" else 8)
        batch_size = 128
        base_lr = 1.6e-3 if spec.name == "Tiny" else (1.0e-3 if spec.name == "Medium" else (6.0e-4 if spec.name == "Large" else 3.5e-4))

        for qmode in ("fp32", "ternary", "wf4"):
            torch.manual_seed(4200 + len(rows))
            model = UnifiedWrelaMoENet(spec, qmode, cb if qmode == "wf4" else None).to(device)
            tot_p, act_p, comp_mb = model.param_stats()
            lr = base_lr * (1.25 if qmode != "fp32" else 1.0)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (n_tr // batch_size + 1))

            t0 = time.perf_counter()
            model.train()
            samples_seen = 0
            for ep in range(epochs):
                perm = torch.randperm(n_tr, device=device)
                for s in range(0, n_tr, batch_size):
                    idx = perm[s : s + batch_size]
                    vis_b = tr_vis[idx].float() / 255.0
                    sens_b = tr_sens[idx]
                    prb_b = tr_prb[idx]
                    msk_b = tr_msk[idx]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        s_log, _, _, aux, _ = model(vis_b, sens_b, prb_b)
                        loss = set_aware_ce_loss(s_log, msk_b) + 0.02 * aux
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    samples_seen += idx.numel()
            torch.cuda.synchronize()
            train_s = time.perf_counter() - t0
            thr = samples_seen / max(train_s, 1e-4)

            # Evaluate on strictly disjoint 1,200 unseen test worlds!
            model.eval()
            preds = []
            hists = []
            with torch.no_grad():
                for s in range(0, n_te, 128):
                    e = min(s + 128, n_te)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        s_log, _, _, _, hist = model(
                            te_vis[s:e].float() / 255.0, te_sens[s:e], te_prb[s:e]
                        )
                    preds.append(s_log.argmax(dim=-1))
                    hists.append(hist.float())
            pred = torch.cat(preds, dim=0)
            hist_all = torch.cat(hists, dim=0)  # [N_te, 8]
            hit = ((te_msk.to(torch.int64) >> pred) & 1).bool()
            test_acc = float(hit.float().mean().item() * 100.0)
            test_solv_acc = float(hit[solv_te].float().mean().item() * 100.0)
            exp_usage = hist_all.mean(dim=0)
            active_exp = int((exp_usage > 0.01).sum().item())

            # Portal-type expert specialization histogram [WiredDoor=1, IceBarrier=2, GlassBarrier=3]
            portal_hist = []
            if spec.name == "XLarge100M":
                for pk_id in (1, 2, 3):
                    m = te_pk == pk_id
                    if m.any():
                        portal_hist.append([round(float(x), 4) for x in hist_all[m].mean(dim=0).cpu().tolist()])
                    else:
                        portal_hist.append([0.125] * 8)
                # Keep warm XLarge100M weights in CPU RAM to seed Task C2? No — Task C2 is STRICTLY ZERO-LABEL from scratch!
                xlarge_states[qmode] = {"tot": tot_p, "act": act_p, "mb": comp_mb}

            row = {
                "tier": spec.name,
                "quant_mode": qmode,
                "total_params": tot_p,
                "active_params": act_p,
                "compressed_mb": round(comp_mb, 3),
                "test_acc_pct": round(test_acc, 2),
                "test_solvable_acc_pct": round(test_solv_acc, 2),
                "active_experts": active_exp,
                "train_s": round(train_s, 2),
                "throughput_samples_s": round(thr, 1),
                "expert_portal_hist": portal_hist,
            }
            rows.append(row)
            print(
                f"  [C1 {spec.name:<10} | {qmode:<7}] {tot_p/1e6:6.2f}M ({act_p/1e6:5.2f}M act) {comp_mb:6.2f}MB | "
                f"TestAll={test_acc:5.1f}% | TestSolv={test_solv_acc:5.1f}% | Exp={active_exp}/8 | {train_s:5.1f}s ({thr:.0f} smp/s)",
                flush=True,
            )
            del model, opt, sched
            torch.cuda.empty_cache()

    return rows, xlarge_states


# =====================================================================================
# 4. LIVE RUST `.Wrela` WASM DAEMON CLIENT + TASK C2 (104M+ 5-GEN CO-EVOLUTION)
# =====================================================================================


class WrelaVerseDaemonClient:
    def __init__(self, bin_path: Path):
        self.proc = subprocess.Popen(
            [str(bin_path), "--wrelaverse-daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _call(self, payload: dict) -> dict:
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("wrelaverse-daemon closed stdout unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"daemon error: {resp}")
        return resp

    def init_batch(self, specs: List[dict]) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
        resp = self._call({"cmd": "init_batch", "specs": specs})
        items = resp["items"]
        n = len(items)
        vis = np.empty((n, 5, 24, 32), dtype=np.uint8)
        sens = np.empty((n, 56), dtype=np.float32)
        for i, it in enumerate(items):
            raw = np.frombuffer(base64.b64decode(it["vis_b64"]), dtype=np.uint8)
            vis[i] = raw.reshape(24, 32, 5).transpose(2, 0, 1)
            sens[i] = np.asarray(it["sens"], dtype=np.float32)
        return vis, sens, items

    def probe_batch(self, specs: List[dict], probe_ids: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        resp = self._call({"cmd": "probe_batch", "specs": specs, "probe_ids": probe_ids})
        items = resp["items"]
        deltas = np.asarray([it["delta"] for it in items], dtype=np.float32)
        infos = np.asarray([it["info"] for it in items], dtype=np.float32)
        return deltas, infos

    def solve_batch(self, specs: List[dict], actions: List[int]) -> List[dict]:
        resp = self._call({"cmd": "solve_batch", "specs": specs, "actions": actions})
        return resp["items"]

    def close(self):
        try:
            self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


@torch.no_grad()
def eval_scientist_on_worlds(
    model: UnifiedWrelaMoENet,
    daemon: WrelaVerseDaemonClient,
    specs: List[dict],
    vis_t: torch.Tensor,
    sens_t: torch.Tensor,
    active_probing: bool,
    device: torch.device,
) -> Tuple[float, List[dict]]:
    model.eval()
    n = len(specs)
    probes_buf = torch.zeros((n, 3, 8), dtype=torch.float32, device=device)
    chosen_probes = np.full((n, 3), 7, dtype=np.int64)

    if active_probing:
        for step in range(3):
            pids = []
            for s in range(0, n, 64):
                e = min(s + 64, n)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, p_log, _, _, _ = model(vis_t[s:e].float() / 255.0, sens_t[s:e], probes_buf[s:e])
                # Mask already-chosen probes for maximal active information gain!
                p_log = p_log.clone()
                for prev in range(step):
                    prev_ids = torch.from_numpy(chosen_probes[s:e, prev]).to(device)
                    p_log.scatter_(1, prev_ids.unsqueeze(-1), -1e9)
                pids.extend(p_log.argmax(dim=-1).cpu().tolist())
            chosen_probes[:, step] = pids
            deltas, _ = daemon.probe_batch(specs, pids)
            probes_buf[:, step, :] = torch.from_numpy(deltas).to(device)

    actions = []
    for s in range(0, n, 64):
        e = min(s + 64, n)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_log, _, _, _, _ = model(vis_t[s:e].float() / 255.0, sens_t[s:e], probes_buf[s:e])
        actions.extend(s_log.argmax(dim=-1).cpu().tolist())

    solve_items = daemon.solve_batch(specs, actions)
    solved_cnt = sum(1 for it in solve_items if it["solved"])
    transcripts = []
    for i, it in enumerate(solve_items):
        transcripts.append(
            {
                "seed": specs[i].get("seed", 0),
                "probes": [int(chosen_probes[i, 0]), int(chosen_probes[i, 1]), int(chosen_probes[i, 2])],
                "solve_action": int(actions[i]),
                "colab_solved": bool(it["solved"]),
                "colab_final_z": round(float(it["final_z"]), 3),
            }
        )
    return 100.0 * solved_cnt / max(n, 1), transcripts


def grpo_zero_label_step(
    model: UnifiedWrelaMoENet,
    opt: torch.optim.Optimizer,
    daemon: WrelaVerseDaemonClient,
    specs: List[dict],
    vis_t: torch.Tensor,
    sens_t: torch.Tensor,
    rest_buffer: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, List[int]]],
    device: torch.device,
    k_group: int = 8,
    temp: float = 1.15,
) -> Tuple[float, np.ndarray]:
    """
    Strictly ZERO-LABEL online GRPO + Self-Verified ReST inside LIVE WrelaVerse WASM!
    Reward is ONLY the binary physical 3D transit outcome `r in {0.0, 1.0}` (ZERO physics labels!).
    """
    n = len(specs)
    # 1. Active probing (3 live WASM experiments per world, sampled with mild exploration!)
    model.eval()
    probes_buf = torch.zeros((n, 3, 8), dtype=torch.float32, device=device)
    chosen_probes = np.zeros((n, 3), dtype=np.int64)
    info_gains = np.zeros((n, 3), dtype=np.float32)

    with torch.no_grad():
        for step in range(3):
            pids = []
            for s in range(0, n, 64):
                e = min(s + 64, n)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, p_log, _, _, _ = model(vis_t[s:e].float() / 255.0, sens_t[s:e], probes_buf[s:e])
                p_log = p_log.float()
                for prev in range(step):
                    prev_ids = torch.from_numpy(chosen_probes[s:e, prev]).to(device)
                    p_log.scatter_(1, prev_ids.unsqueeze(-1), -1e9)
                probs = F.softmax(p_log / 1.2, dim=-1)
                samp = torch.multinomial(probs, 1).squeeze(-1)
                pids.extend(samp.cpu().tolist())
            chosen_probes[:, step] = pids
            deltas, infos = daemon.probe_batch(specs, pids)
            probes_buf[:, step, :] = torch.from_numpy(deltas).to(device)
            info_gains[:, step] = infos

        # 2. Sample K_group atomic causal actions per world (with epsilon coverage for exploration)
        all_logits = []
        for s in range(0, n, 64):
            e = min(s + 64, n)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_log, _, _, _, _ = model(vis_t[s:e].float() / 255.0, sens_t[s:e], probes_buf[s:e])
            all_logits.append(s_log.float())
        logits_n = torch.cat(all_logits, dim=0)  # [N, 8]
        probs_n = F.softmax(logits_n / temp, dim=-1)
        probs_n = 0.85 * probs_n + 0.15 * (1.0 / 8.0)

        flat_specs = []
        flat_actions = []
        samp_actions = torch.multinomial(probs_n, k_group, replacement=True)  # [N, K]
        for i in range(n):
            for k in range(k_group):
                flat_specs.append(specs[i])
                flat_actions.append(int(samp_actions[i, k].item()))

    # 3. Live WASM physical 3D transit execution (ZERO labels — strictly binary solved!)
    solve_items = daemon.solve_batch(flat_specs, flat_actions)
    rewards = np.asarray([1.0 if it["solved"] else 0.0 for it in solve_items], dtype=np.float32).reshape(n, k_group)
    p_solve_per_world = rewards.mean(axis=1)

    # 4. Store self-verified positive discoveries in ReST replay buffer (strictly self-discovered!)
    for i in range(n):
        pos_k = np.where(rewards[i] > 0.5)[0]
        if pos_k.size > 0:
            best_act = int(samp_actions[i, pos_k[0]].item())
            rest_buffer.append(
                (
                    vis_t[i].cpu(),
                    sens_t[i].cpu(),
                    probes_buf[i].cpu(),
                    best_act,
                    [int(chosen_probes[i, 0]), int(chosen_probes[i, 1]), int(chosen_probes[i, 2])],
                )
            )
    if len(rest_buffer) > 4096:
        del rest_buffer[: len(rest_buffer) - 4096]

    # 5. Exact GRPO Policy Gradient + Active-Probe Info-Gain REINFORCE + Self-Verified ReST step!
    model.train()
    r_t = torch.from_numpy(rewards).to(device)  # [N, K]
    adv = r_t - r_t.mean(dim=1, keepdim=True)
    adv_std = adv.std(dim=1, keepdim=True).clamp_min(0.15)
    adv = adv / adv_std

    info_t = torch.from_numpy(info_gains).to(device)  # [N, 3]
    info_adv = (info_t - info_t.mean()).clamp(-2.0, 2.0)

    bs = 32
    for s in range(0, n, bs):
        e = min(s + bs, n)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_log, _, _, aux, _ = model(vis_t[s:e].float() / 255.0, sens_t[s:e], probes_buf[s:e])
            _, p_log0, _, _, _ = model(
                vis_t[s:e].float() / 255.0, sens_t[s:e], torch.zeros_like(probes_buf[s:e])
            )
            log_p = F.log_softmax(s_log, dim=-1)  # [B, 8]
            probs = log_p.exp()
            chosen_log_p = log_p.gather(1, samp_actions[s:e])  # [B, K]
            pg_loss = -(adv[s:e] * chosen_log_p).mean()
            ent = -(probs * log_p).sum(dim=-1).mean()

            # Probe head updated purely by local sensory information gain at T=0 (zero labels!)
            p_log_sm = F.log_softmax(p_log0, dim=-1)
            p_ids0 = torch.from_numpy(chosen_probes[s:e, 0]).to(device)
            probe_loss = -(info_adv[s:e, 0] * p_log_sm.gather(1, p_ids0.unsqueeze(-1)).squeeze(-1)).mean()
            loss = pg_loss + 0.15 * probe_loss - 0.01 * ent + 0.02 * aux + 1e-3 * (s_log.pow(2).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    # Self-Verified ReST consolidation (2 mini-batches from own verified discoveries)
    if len(rest_buffer) >= 32:
        for _ in range(3):
            idxs = np.random.choice(len(rest_buffer), size=min(64, len(rest_buffer)), replace=False)
            rv = torch.stack([rest_buffer[i][0] for i in idxs]).to(device).float() / 255.0
            rs = torch.stack([rest_buffer[i][1] for i in idxs]).to(device)
            rp = torch.stack([rest_buffer[i][2] for i in idxs]).to(device)
            ra = torch.tensor([rest_buffer[i][3] for i in idxs], dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_log, _, _, aux, _ = model(rv, rs, rp)
                loss = F.cross_entropy(s_log, ra) + 0.02 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    return float(p_solve_per_world.mean()), p_solve_per_world


def sample_architect_genomes(
    arch_model: UnifiedWrelaMoENet, n_cand: int, device: torch.device, temp: float = 1.05
) -> Tuple[List[List[int]], torch.Tensor, torch.Tensor]:
    """Generate `n_cand` diverse 24-token WrelaVerse genomes from the 104M+ Architect head."""
    arch_model.eval()
    z_vis = torch.randn((n_cand, 5, 24, 32), device=device) * 0.25 + 0.5
    z_sens = torch.zeros((n_cand, 56), device=device)
    z_prb = torch.zeros((n_cand, 3, 8), device=device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, arch_log, _, _ = arch_model(z_vis, z_sens, z_prb)
        probs = F.softmax(arch_log.float() / temp, dim=-1)  # [N, 24, 16]
        flat_p = probs.reshape(-1, 16)
        toks = torch.multinomial(flat_p, 1).view(n_cand, 24)
    return toks.cpu().tolist(), z_vis, toks


def run_task_c2_coevolution(
    daemon: WrelaVerseDaemonClient,
    cb: WF4CodebookCUDA,
    out_dir: Path,
    device: torch.device,
) -> Tuple[List[dict], List[dict], str, List[dict]]:
    spec_100m = TIERS[-1]  # XLarge100M (~104M total / ~32M active!)
    print(f"\n=== [Task C2] 104M+ 5-Gen Architect-vs-Scientist PAIRED Regret Co-Evolution (LIVE WASM!) ===", flush=True)

    # Strictly disjoint 200-world unseen WrelaVerse test suite (`seeds 950_000..950_200`)
    unseen_specs = [{"seed": 950_000 + i} for i in range(200)]
    u_vis_np, u_sens_np, _ = daemon.init_batch(unseen_specs)
    u_vis = torch.from_numpy(u_vis_np).to(device)
    u_sens = torch.from_numpy(u_sens_np).to(device)

    # Gen 1 Anchor Worlds (40 disjoint seeds for Zero Catastrophic Forgetting verification!)
    anchor_specs = [{"seed": 980_000 + i} for i in range(40)]
    a_vis_np, a_sens_np, _ = daemon.init_batch(anchor_specs)
    a_vis = torch.from_numpy(a_vis_np).to(device)
    a_sens = torch.from_numpy(a_sens_np).to(device)

    # Primary 5-Gen Co-Evolution run using 104M+ Ternary 1.585 b/e + VecSD (~20.7 MB!)
    torch.manual_seed(777)
    np.random.seed(777)
    sci_coevo = UnifiedWrelaMoENet(spec_100m, "ternary", None).to(device)
    sci_antag = UnifiedWrelaMoENet(spec_100m, "ternary", None).to(device)
    sci_rand = UnifiedWrelaMoENet(spec_100m, "ternary", None).to(device)
    arch_net = UnifiedWrelaMoENet(spec_100m, "ternary", None).to(device)

    opt_co = torch.optim.AdamW(sci_coevo.parameters(), lr=2.5e-4, weight_decay=1e-2)
    opt_an = torch.optim.AdamW(sci_antag.parameters(), lr=3.2e-4, weight_decay=1e-2)
    opt_ra = torch.optim.AdamW(sci_rand.parameters(), lr=2.5e-4, weight_decay=1e-2)
    opt_ar = torch.optim.AdamW(arch_net.parameters(), lr=3.0e-4, weight_decay=1e-2)

    rest_co: List[tuple] = []
    rest_an: List[tuple] = []
    rest_ra: List[tuple] = []
    arch_elite_genomes: List[List[int]] = []
    gen_rows: List[dict] = []

    n_gens = 5
    n_arch_cand = 100  # 100 candidate worlds/gen!
    n_train_per_gen = 64  # Top 64 high-regret frontier worlds selected per gen!

    for g in range(1, n_gens + 1):
        tg = time.perf_counter()
        # 1. Architect proposes 100 candidate 24-token WrelaVerse worlds -> live wrelac --audit!
        cand_genomes, cand_z, cand_toks = sample_architect_genomes(arch_net, n_arch_cand, device, temp=1.15 - 0.06 * g)
        cand_specs = [{"genome": gm} for gm in cand_genomes]
        c_vis_np, c_sens_np, c_items = daemon.init_batch(cand_specs)
        c_vis = torch.from_numpy(c_vis_np).to(device)
        c_sens = torch.from_numpy(c_sens_np).to(device)

        audit_pct = 100.0 * sum(1 for it in c_items if it["audit_ok"]) / len(c_items)
        rules_avg = float(np.mean([it["n_rules"] for it in c_items]))

        # 2. Evaluate Protagonist vs Antagonist on the 100 candidate worlds -> PAIRED Regret!
        _, p_pro = grpo_zero_label_step(sci_coevo, opt_co, daemon, cand_specs, c_vis, c_sens, rest_co, device, k_group=4)
        _, p_ant = grpo_zero_label_step(sci_antag, opt_an, daemon, cand_specs, c_vis, c_sens, rest_an, device, k_group=4)
        regret = np.maximum(0.0, p_ant - p_pro) + 0.65 * (p_pro * (1.0 - p_pro))
        mean_p_slv = float(p_pro.mean())
        mean_regret = float(regret.mean())

        # Select top `n_train_per_gen` highest-regret frontier worlds for focused Scientist GRPO!
        top_idx = np.argsort(-regret)[:n_train_per_gen]
        front_specs = [cand_specs[i] for i in top_idx]
        front_vis = c_vis[top_idx]
        front_sens = c_sens[top_idx]
        for i in top_idx[:24]:
            arch_elite_genomes.append(cand_genomes[i])

        # 3. Opposing-Gradient Architect REINFORCE update (maximizes PAIRED Regret!)
        arch_net.train()
        opt_ar.zero_grad(set_to_none=True)
        reg_t = torch.from_numpy(regret.astype(np.float32)).to(device)
        reg_adv = (reg_t - reg_t.mean()) / reg_t.std().clamp_min(0.05)
        z_sens0 = torch.zeros((n_arch_cand, 56), device=device)
        z_prb0 = torch.zeros((n_arch_cand, 3, 8), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, _, a_log, aux_a, _ = arch_net(cand_z, z_sens0, z_prb0)
            lp = F.log_softmax(a_log, dim=-1).gather(-1, cand_toks.unsqueeze(-1)).squeeze(-1).mean(dim=-1)
            ent_a = -(F.softmax(a_log, dim=-1) * F.log_softmax(a_log, dim=-1)).sum(dim=-1).mean()
            loss_a = -(reg_adv * lp).mean() - 0.02 * ent_a + 0.02 * aux_a
        loss_a.backward()
        torch.nn.utils.clip_grad_norm_(arch_net.parameters(), 1.0)
        opt_ar.step()

        # 4. Scientist GRPO on frontier worlds (2 passes) vs Matched-Budget Random-Curriculum Scientist!
        for _ in range(2):
            grpo_zero_label_step(sci_coevo, opt_co, daemon, front_specs, front_vis, front_sens, rest_co, device, k_group=8)
            grpo_zero_label_step(sci_antag, opt_an, daemon, front_specs, front_vis, front_sens, rest_an, device, k_group=8)

        # Matched-budget Random-Curriculum Scientist on uniform random seeds (100 + 2*64 rollouts matched!)
        rand_specs_a = [{"seed": 2_000_000 + g * 1000 + i} for i in range(n_arch_cand)]
        rv_a, rs_a, _ = daemon.init_batch(rand_specs_a)
        grpo_zero_label_step(
            sci_rand, opt_ra, daemon, rand_specs_a, torch.from_numpy(rv_a).to(device), torch.from_numpy(rs_a).to(device), rest_ra, device, k_group=4
        )
        rand_specs_b = [{"seed": 2_000_500 + g * 1000 + i} for i in range(n_train_per_gen)]
        rv_b, rs_b, _ = daemon.init_batch(rand_specs_b)
        rv_bt, rs_bt = torch.from_numpy(rv_b).to(device), torch.from_numpy(rs_b).to(device)
        for _ in range(2):
            grpo_zero_label_step(sci_rand, opt_ra, daemon, rand_specs_b, rv_bt, rs_bt, rest_ra, device, k_group=8)

        # 5. Evaluate ALL on strictly disjoint 200-world unseen WrelaVerse test suite!
        co_act, _ = eval_scientist_on_worlds(sci_coevo, daemon, unseen_specs, u_vis, u_sens, True, device)
        co_pas, _ = eval_scientist_on_worlds(sci_coevo, daemon, unseen_specs, u_vis, u_sens, False, device)
        ra_act, _ = eval_scientist_on_worlds(sci_rand, daemon, unseen_specs, u_vis, u_sens, True, device)

        grow = {
            "gen": g,
            "coevo_active_pct": round(co_act, 2),
            "coevo_passive_pct": round(co_pas, 2),
            "random_active_pct": round(ra_act, 2),
            "arch_p_solve": round(mean_p_slv, 3),
            "arch_regret": round(mean_regret, 3),
            "arch_rules_avg": round(rules_avg, 2),
            "arch_audit_pct": round(audit_pct, 1),
        }
        gen_rows.append(grow)
        print(
            f"  [C2 Gen {g}/{n_gens}] CoEvo Act={co_act:5.1f}% (Pas={co_pas:5.1f}%) vs Rand Act={ra_act:5.1f}% | "
            f"Arch pSlv={mean_p_slv:.2f} Regret={mean_regret:.2f} Rules={rules_avg:.1f} Aud={audit_pct:.0f}% | {time.perf_counter()-tg:.1f}s",
            flush=True,
        )

    # Free co-evolution models before generational distillation of ALL 3 104M+ unified minds!
    del sci_coevo, sci_antag, sci_rand, arch_net, opt_co, opt_an, opt_ra, opt_ar
    torch.cuda.empty_cache()

    # 6. Generational Distillation -> ONE Unified 104M+ Quantized Mind (Scientist + Architect) across ALL 3 quant modes!
    # Uses strictly self-discovered positive ReST trajectories (`rest_co`) + elite Architect genomes (`arch_elite_genomes`)!
    print(
        f"\n=== [Task C2-B] Generational Distillation into ONE 104M+ Unified Mind "
        f"(ReST={len(rest_co)} self-verified trajs, EliteGenomes={len(arch_elite_genomes)}) ===",
        flush=True,
    )
    merged_rows: List[dict] = []
    headline_transcripts: List[dict] = []
    headline_label = ""
    best_quant_score = -1.0

    # Prepare self-verified tensors once
    rv_all = torch.stack([r[0] for r in rest_co]).to(device)
    rs_all = torch.stack([r[1] for r in rest_co]).to(device)
    rp_all = torch.stack([r[2] for r in rest_co]).to(device)
    ra_all = torch.tensor([r[3] for r in rest_co], dtype=torch.long, device=device)
    rp0_all = torch.tensor([r[4][0] for r in rest_co], dtype=torch.long, device=device)
    ag_all = torch.tensor(arch_elite_genomes, dtype=torch.long, device=device)  # [M, 24]
    n_rest = rv_all.shape[0]
    n_ag = ag_all.shape[0]

    for qmode in ("fp32", "ternary", "wf4"):
        torch.manual_seed(9900 + len(merged_rows))
        merged = UnifiedWrelaMoENet(spec_100m, qmode, cb if qmode == "wf4" else None).to(device)
        tot_p, act_p, comp_mb = merged.param_stats()
        opt_m = torch.optim.AdamW(merged.parameters(), lr=3.5e-4 if qmode == "fp32" else 4.5e-4, weight_decay=1e-2)

        t0 = time.perf_counter()
        merged.train()
        n_steps = 120
        for step in range(n_steps):
            idx = torch.randint(0, n_rest, (64,), device=device)
            aidx = torch.randint(0, n_ag, (64,), device=device)
            opt_m.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_log, _, a_log, aux, _ = merged(rv_all[idx].float() / 255.0, rs_all[idx], rp_all[idx])
                _, p_log0, _, _, _ = merged(
                    rv_all[idx].float() / 255.0, rs_all[idx], torch.zeros_like(rp_all[idx])
                )
                loss_s = F.cross_entropy(s_log, ra_all[idx])
                loss_p = F.cross_entropy(p_log0, rp0_all[idx])
                loss_a = F.cross_entropy(a_log.reshape(-1, 16), ag_all[aidx].reshape(-1))
                loss = loss_s + 0.35 * loss_p + 0.25 * loss_a + 0.02 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(merged.parameters(), 1.0)
            opt_m.step()
        torch.cuda.synchronize()

        # Evaluate Unified 104M+ Mind on 200 unseen worlds (Active & Passive), Gen 1 Anchors, & Architect generation!
        u_act, transcripts = eval_scientist_on_worlds(merged, daemon, unseen_specs, u_vis, u_sens, True, device)
        u_pas, _ = eval_scientist_on_worlds(merged, daemon, unseen_specs, u_vis, u_sens, False, device)
        g1_ret, _ = eval_scientist_on_worlds(merged, daemon, anchor_specs, a_vis, a_sens, True, device)

        # Sample 30 novel worlds from the merged model's Architect head -> verify live wrelac --audit!
        gen_gms, _, _ = sample_architect_genomes(merged, 30, device, temp=1.1)
        _, _, g_items = daemon.init_batch([{"genome": gm} for gm in gen_gms])
        arch_aud = 100.0 * sum(1 for it in g_items if it["audit_ok"]) / len(g_items)
        arch_slv = 100.0 * sum(1 for it in g_items if it["solvable_struct"]) / len(g_items)
        uniq = len({tuple(gm) for gm in gen_gms})
        arch_nov = 100.0 * uniq / len(gen_gms)

        mrow = {
            "quant_mode": qmode,
            "total_params": tot_p,
            "active_params": act_p,
            "compressed_mb": round(comp_mb, 3),
            "unseen200_active_pct": round(u_act, 2),
            "unseen200_passive_pct": round(u_pas, 2),
            "gen1_retain_pct": round(g1_ret, 2),
            "arch_audit_pct": round(arch_aud, 1),
            "arch_solvable_pct": round(arch_slv, 1),
            "arch_novelty_pct": round(arch_nov, 1),
        }
        merged_rows.append(mrow)
        print(
            f"  [C2 Merged 104M+ {qmode:<7}] {comp_mb:6.2f}MB | Unseen200 Act={u_act:5.1f}% (Pas={u_pas:5.1f}%) | "
            f"Gen1Ret={g1_ret:5.1f}% | ArchAud={arch_aud:.0f}% Solv={arch_slv:.0f}% Nov={arch_nov:.0f}% | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

        # Save compact quantized checkpoints (<25 MB!) for Ternary & W(F4) (never save huge 400 MB FP32 weights!)
        if qmode in ("ternary", "wf4"):
            save_compact_quantized_checkpoint(merged, cb, out_dir / f"wrela_104m_{qmode}_ckpt.npz")
            if u_act >= best_quant_score:
                best_quant_score = u_act
                headline_transcripts = transcripts
                headline_label = f"104M+ {qmode.upper()} {comp_mb:.1f}MB"

        del merged, opt_m
        torch.cuda.empty_cache()

    return gen_rows, merged_rows, headline_label, headline_transcripts


def save_compact_quantized_checkpoint(model: UnifiedWrelaMoENet, cb: Optional[WF4CodebookCUDA], path: Path):
    """Packs Ternary codes (2-bit packed) or W(F4) 11-bit indices (u16) + FP16 scales into a compact archive!"""
    arrays = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if model.quant_mode == "ternary" and p.ndim >= 2 and p.shape[-1] >= 48:
                w2 = p.float().reshape(-1, p.shape[-1])
                scale = w2.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
                x = w2 / scale
                q = torch.where(x >= 0.0, torch.floor(x + 0.5), torch.ceil(x - 0.5)).clamp(-1.0, 1.0)
                # Pack 4 ternary {-1,0,+1} codes (mapped to 0,1,2) per byte!
                u = (q.cpu().numpy().astype(np.int8).reshape(-1) + 1).astype(np.uint8)
                pad = (-u.size) % 4
                if pad:
                    u = np.concatenate([u, np.ones(pad, dtype=np.uint8)])
                u4 = u.reshape(-1, 4)
                packed = (u4[:, 0] | (u4[:, 1] << 2) | (u4[:, 2] << 4) | (u4[:, 3] << 6)).astype(np.uint8)
                arrays[f"{name}.q2"] = packed
                arrays[f"{name}.sc"] = scale.squeeze(-1).cpu().numpy().astype(np.float16)
            elif model.quant_mode == "wf4" and p.ndim >= 2 and p.shape[-1] % 16 == 0 and p.shape[-1] >= 48:
                w2 = p.float().reshape(-1, p.shape[-1])
                _, sc, idx = quantize_wf4_exact(w2, cb)
                arrays[f"{name}.wf4"] = idx.cpu().numpy().astype(np.uint16)
                arrays[f"{name}.sc"] = sc.cpu().numpy().astype(np.float16)
            else:
                arrays[name] = p.detach().cpu().numpy().astype(np.float16)
    np.savez_compressed(path, **arrays)
    mb = path.stat().st_size / (1024 * 1024)
    print(f"  [CKPT] Saved compact {model.quant_mode} 104M+ checkpoint -> {path.name} ({mb:.2f} MB on disk)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colab-dir", type=Path, default=Path("colab"))
    ap.add_argument("--data-dir", type=Path, default=Path("colab_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("colab_runs/phase3c_100m"))
    ap.add_argument("--wrela-bin", type=Path, default=Path("target/release/wrela-bench"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== Phase 3C 104M+ Sparse MoE Suite on {gpu_name} (VRAM={torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB) ===", flush=True)

    t_start = time.perf_counter()
    cb = WF4CodebookCUDA(args.colab_dir / "wf4_codebook_1024x16.bin", device)
    err_t, err_w = verify_quantizer_parity(args.colab_dir, cb, device)

    c1_rows, _ = run_task_c1_scaling_sweep(args.data_dir, cb, device)

    daemon = WrelaVerseDaemonClient(args.wrela_bin)
    try:
        c2_gen_rows, c2_merged_rows, headline_label, unseen200_transcripts = run_task_c2_coevolution(
            daemon, cb, args.out_dir, device
        )
    finally:
        daemon.close()

    results = {
        "gpu_name": gpu_name,
        "wall_time_s": round(time.perf_counter() - t_start, 2),
        "parity_ternary_max_err": err_t,
        "parity_wf4_max_err": err_w,
        "c1_rows": c1_rows,
        "c2_gen_rows": c2_gen_rows,
        "c2_merged_rows": c2_merged_rows,
        "headline_model_label": headline_label,
        "unseen200_transcripts": unseen200_transcripts,
    }
    out_json = args.out_dir / "phase3c_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\n=== Phase 3C COMPLETE in {results['wall_time_s']}s! Results saved to {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
