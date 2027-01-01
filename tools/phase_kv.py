"""PhaseAttn-style KV codec for a NoPE attention cache.

After PhaseAttn (https://github.com/jacksonjp0311-gif/phase-attn), Copyright (c) 2026 James Jackson
(PhaseAttn Contributors), MIT License (tools/phase_kv_LICENSE-MIT.txt): the KV rows of an attention
layer are stored as

    (x - mu) * w  ->  randomized Hadamard  ->  per-token RMS  ->  4-D Gaussian lattice codebook
    ->  packed indices + one fp16 scale per token

`mu` is the stationary per-channel carrier (the mean over tokens); for NoPE keys subtracting it is
softmax-invariant, since it shifts every key's score by the same q.mu. `w` is the spectral
water-filling weight sigma^-0.25 for keys (channels that vary less are given more resolution) and
the static output-projection column norms ||W_O[:, c]|| for values (channels that matter more to
the output are given more resolution). The gauge (mu, w) is fitted once, causally, on the first
block of tokens written; nothing is calibrated offline.

The reference's RoPE-unwinding step has no counterpart here: this engine's full-attention layers
are NoPE, so every key dimension is already in the frame the paper calls the gauge frame.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np
import torch

#: format name -> (codebook name, block dim, centroids, bits per block)
PHASE_FORMATS = {
    "phase2": ("vq4d_256", 4, 256, 8),      # 2.00 bits/element
    "phase15": ("vq4d_64", 4, 64, 6),       # 1.50 bits/element
    "phase3": ("vq4d_4096", 4, 4096, 12),   # 3.00 bits/element
}

#: where the fitted Gaussian codebooks are cached on disk (plain float32 arrays, no pickle)
CODEBOOK_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase_codebooks")

#: how much a packed row shrinks the dot product with an independent vector, per codebook:
#: E[q . x_hat] = s (q . x) with s = 1 - NMSE of the 4-D Gaussian codebook (Monte Carlo, 400k samples).
#: Attention logits computed on packed keys are s times too small; the gain that restores the scale
#: is 1 / s.
KEY_SHRINKAGE = {"vq4d_64": 0.8136, "vq4d_256": 0.9010, "vq4d_4096": 0.9633}


def row_bytes(fmt: str, head_dim: int) -> int:
    """Packed bytes per token for one tensor (K or V) in this format."""
    _, block_dim, _, bits = PHASE_FORMATS[fmt]
    n = head_dim // block_dim
    return (n * bits + 7) // 8


@lru_cache(maxsize=4)
def randomized_hadamard(dim: int, seed: int = 20260401) -> torch.Tensor:
    """Orthogonal randomized Sylvester Hadamard matrix [dim, dim] (RH @ RH.T = I), CPU fp32."""
    if dim <= 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"head_dim must be a power of two, got {dim}")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = h / math.sqrt(float(dim))
    gen = torch.Generator().manual_seed(seed)
    signs = torch.where(torch.rand(dim, generator=gen) > 0.5, 1.0, -1.0)
    return signs[:, None] * h


@lru_cache(maxsize=4)
def randomized_hadamard_signs(dim: int, seed: int = 20260401) -> torch.Tensor:
    """The row signs of `randomized_hadamard(dim, seed)`: `RH = diag(signs) H / sqrt(dim)`."""
    gen = torch.Generator().manual_seed(seed)
    return torch.where(torch.rand(dim, generator=gen) > 0.5, 1.0, -1.0)


@lru_cache(maxsize=4)
def sylvester(dim: int) -> torch.Tensor:
    """The unnormalised Sylvester Hadamard matrix [dim, dim] of +-1, CPU fp32."""
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < dim:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h


def sqrt_pow2(d: int) -> int:
    """sqrt(d) when d is the square of a power of two, else 0 (a helper for callers' own layouts)."""
    r = int(math.isqrt(d))
    return r if r * r == d and (r & (r - 1)) == 0 else 0


@lru_cache(maxsize=4)
def gaussian_codebook(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The optimal 4-D Gaussian vector quantizer of this size ([C, 4], [C]), CPU fp32.

    Lloyd's algorithm on N(0, I_4) samples with a fixed seed: no model data is involved. The
    result is cached in `tools/phase_codebooks/<name>.npy` (a plain float32 array) so that the
    4096-centroid codebook is not refitted at every engine start.
    """
    _, block_dim, centroids, _ = PHASE_FORMATS_BY_CODEBOOK[name]
    path = os.path.join(CODEBOOK_DIR, f"{name}.npy")
    if os.path.exists(path):
        cb = torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32).copy())
        if cb.shape == (centroids, block_dim):
            return cb, cb.pow(2).sum(-1)
    gen = torch.Generator().manual_seed(45 + int(math.log2(centroids)) - 8)
    x = torch.randn(65536, block_dim, generator=gen)
    cb = x[:centroids].clone()
    ones = torch.ones(x.shape[0], 1)
    for _ in range(25):
        idx = torch.empty(x.shape[0], dtype=torch.long)
        for lo in range(0, x.shape[0], 16384):           # bound the [N, C] distance block
            sl = slice(lo, lo + 16384)
            idx[sl] = (2.0 * (x[sl] @ cb.T) - cb.pow(2).sum(-1)[None, :]).argmax(dim=-1)
        sums = torch.zeros_like(cb)
        cnts = torch.zeros(centroids, 1)
        sums.index_add_(0, idx, x)
        cnts.index_add_(0, idx, ones)
        cb = torch.where(cnts > 0, sums / cnts.clamp(min=1.0), cb)
    try:
        os.makedirs(CODEBOOK_DIR, exist_ok=True)
        tmp = path + f".{os.getpid()}.tmp"
        np.save(tmp, cb.numpy())
        os.replace(tmp + ".npy" if not tmp.endswith(".npy") else tmp, path)
    except OSError:
        pass                                                # a read-only install: keep it in memory
    return cb, cb.pow(2).sum(-1)


PHASE_FORMATS_BY_CODEBOOK = {v[0]: (k, v[1], v[2], v[3]) for k, v in PHASE_FORMATS.items()}


def pack6(idx: torch.Tensor) -> torch.Tensor:
    """Pack 6-bit codes [..., N] (N % 4 == 0) into [..., N * 3 // 4] uint8."""
    n_groups = idx.shape[-1] // 4
    x = idx.to(torch.int32).reshape(*idx.shape[:-1], n_groups, 4)
    a, b, c, d = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    b0 = (a | ((b & 0x03) << 6)) & 0xFF
    b1 = ((b >> 2) | ((c & 0x0F) << 4)) & 0xFF
    b2 = ((c >> 4) | (d << 2)) & 0xFF
    return torch.stack([b0, b1, b2], dim=-1).reshape(*idx.shape[:-1], n_groups * 3).to(torch.uint8).contiguous()


def unpack6(packed: torch.Tensor, count: int) -> torch.Tensor:
    """Unpack [..., count * 3 // 4] uint8 back to [..., count] int64 codes."""
    n_groups = packed.shape[-1] // 3
    p = packed.to(torch.int32).reshape(*packed.shape[:-1], n_groups, 3)
    b0, b1, b2 = p[..., 0], p[..., 1], p[..., 2]
    a = b0 & 0x3F
    b = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    c = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    d = (b2 >> 2) & 0x3F
    return torch.stack([a, b, c, d], dim=-1).reshape(*packed.shape[:-1], count).to(torch.int64)


def pack12(idx: torch.Tensor) -> torch.Tensor:
    """Pack 12-bit codes [..., N] (N % 2 == 0) into [..., N * 3 // 2] uint8, two codes per 3 bytes."""
    n_groups = idx.shape[-1] // 2
    x = idx.to(torch.int32).reshape(*idx.shape[:-1], n_groups, 2)
    c0, c1 = x[..., 0], x[..., 1]
    b0 = c0 & 0xFF
    b1 = ((c0 >> 8) | ((c1 & 0x0F) << 4)) & 0xFF
    b2 = (c1 >> 4) & 0xFF
    return torch.stack([b0, b1, b2], dim=-1).reshape(*idx.shape[:-1], n_groups * 3).to(torch.uint8).contiguous()


def unpack12(packed: torch.Tensor, count: int) -> torch.Tensor:
    """Unpack [..., count * 3 // 2] uint8 back to [..., count] int64 codes."""
    n_groups = packed.shape[-1] // 3
    p = packed.to(torch.int32).reshape(*packed.shape[:-1], n_groups, 3)
    b0, b1, b2 = p[..., 0], p[..., 1], p[..., 2]
    c0 = b0 | ((b1 & 0x0F) << 8)
    c1 = (b1 >> 4) | (b2 << 4)
    return torch.stack([c0, c1], dim=-1).reshape(*packed.shape[:-1], count).to(torch.int64)


class PhaseCodec:
    """Encode/decode the K or V rows of one (layer, slot) with the PhaseAttn transform."""

    def __init__(self, fmt: str, head_dim: int, device=None, shared: tuple | None = None):
        if fmt not in PHASE_FORMATS:
            raise ValueError(f"unknown phase format {fmt!r}")
        if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
            raise ValueError(f"a phase format needs a power-of-two head_dim, got {head_dim}")
        if PHASE_FORMATS[fmt][3] == 6 and head_dim % 16:
            raise ValueError("phase15 packs 6-bit codes four at a time: head_dim must be a multiple of 16")
        if PHASE_FORMATS[fmt][3] == 12 and head_dim % 8:
            raise ValueError("phase3 packs 12-bit codes two at a time: head_dim must be a multiple of 8")
        self.fmt = fmt
        self.D = int(head_dim)
        cb_name, self.block_dim, self.centroids, self.bits = PHASE_FORMATS[fmt]
        self.codebook_name = cb_name
        self.n_blocks = self.D // self.block_dim
        self.n_bytes = row_bytes(fmt, self.D)
        self.device = device
        if shared is not None:
            # the Hadamard and the codebook already on the device: no host-to-device copy, so a
            # codec made inside a captured decode step is safe
            self.rh, self.cb, self.cb_n2, self.hadamard, self.signs = shared
        else:
            self.rh = randomized_hadamard(self.D).to(device)
            cb, n2 = gaussian_codebook(cb_name)
            self.cb = cb.to(device)
            self.cb_n2 = n2.to(device)
            # the fused kernels apply the transform as y @ H with RH = diag(signs) H / sqrt(D)
            self.hadamard = sylvester(self.D).to(device)
            self.signs = randomized_hadamard_signs(self.D).to(device)
        dev = self.rh.device
        self._g_mu_k = torch.empty(self.D, dtype=torch.float32, device=dev)
        self._g_w_k = torch.empty(self.D, dtype=torch.float32, device=dev)
        self._g_mu_v = torch.empty(self.D, dtype=torch.float32, device=dev)
        self._g_wo_w = torch.empty(self.D, dtype=torch.float32, device=dev)
        self.mu_k: torch.Tensor | None = None
        self.w_k: torch.Tensor | None = None
        self.mu_v: torch.Tensor | None = None
        self.wo_w: torch.Tensor | None = None

    @property
    def fitted(self) -> bool:
        return self.mu_k is not None

    @property
    def key_gain(self) -> float:
        """The attention gain that undoes this format's key shrinkage (1 / KEY_SHRINKAGE)."""
        return 1.0 / KEY_SHRINKAGE[self.codebook_name]

    def reset(self) -> None:
        """Forget the gauge (a new sequence in the same state)."""
        self.mu_k = self.w_k = self.mu_v = self.wo_w = None

    def load_gauge(self, g: torch.Tensor) -> None:
        """Take the gauge from a state's gauge buffer ([4, D]: mu_k, w_k, mu_v, wo_w; a keys-only
        buffer [2, D] serves a consumer that packs keys alone, such as the sparse indexer).
        Copies into pre-allocated buffers so CUDA graph capture retains no graph-pool tensors,
        and zero weights in an unfitted buffer fall back to unit scale without a host sync."""
        self._g_mu_k.copy_(g[0])
        self._g_w_k.copy_(g[1])
        self._g_w_k.masked_fill_(self._g_w_k <= 0.0, 1.0)
        self.mu_k = self._g_mu_k
        self.w_k = self._g_w_k
        if g.shape[0] >= 4:
            self._g_mu_v.copy_(g[2])
            self._g_wo_w.copy_(g[3])
            self._g_wo_w.masked_fill_(self._g_wo_w <= 0.0, 1.0)
            self.mu_v = self._g_mu_v
            self.wo_w = self._g_wo_w
        else:
            self.mu_v = self.wo_w = None

    def store_gauge(self, g: torch.Tensor) -> None:
        """Write the gauge into a state's gauge buffer, so it travels with the packed rows."""
        g[0].copy_(self.mu_k)
        g[1].copy_(self.w_k)
        if g.shape[0] >= 4:
            g[2].copy_(self.mu_v)
            g[3].copy_(self.wo_w)

    @torch.no_grad()
    def fit(self, k: torch.Tensor, v: torch.Tensor | None = None, wo_w: torch.Tensor | None = None) -> None:
        """Fit the gauge on the first block of tokens: [T, D] keys and values (values optional).
        Single-token blocks stay neutral to avoid zero-variance collapse; short blocks (<64)
        shrink smoothly toward the neutral gauge."""
        k = k.float()
        n = int(k.shape[0])
        if n < 2:
            self.mu_k = torch.zeros(self.D, dtype=torch.float32, device=k.device)
            self.w_k = torch.ones(self.D, dtype=torch.float32, device=k.device)
        elif n < 64:
            alpha = n / (n + 8.0)
            mu = k.mean(dim=0)
            self.mu_k = alpha * mu
            sig = ((k - mu).pow(2).sum(dim=0) / (n - 1)).sqrt().clamp_min(1e-3)
            sig_s = alpha * sig + (1.0 - alpha) * sig.mean().clamp_min(1e-3)
            self.w_k = sig_s.pow(-0.25).clamp(0.25, 4.0)
        else:
            self.mu_k = k.mean(dim=0)
            sig = (k - self.mu_k).pow(2).mean(dim=0).sqrt().clamp_min(1e-4)
            self.w_k = sig.pow(-0.25)
        if v is None:
            self.mu_v = self.wo_w = None
            return
        v = v.float()
        if n < 2:
            self.mu_v = torch.zeros(self.D, dtype=torch.float32, device=k.device)
        elif n < 64:
            self.mu_v = (n / (n + 8.0)) * v.mean(dim=0)
        else:
            self.mu_v = v.mean(dim=0)
        self.wo_w = (torch.ones(self.D, device=k.device) if wo_w is None else wo_w.float().to(k.device)).clamp_min(1e-4)

    @torch.no_grad()
    def _quantize(self, x: torch.Tensor, check: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """[T, D] fp32 -> (packed uint8 [T, n_bytes], rms fp16 [T, 1]).

        `check` reads the rows on the host to refuse non-finite values; it is off on the decode
        path, which runs inside a CUDA graph capture where a host sync is not permitted.
        """
        if check and not bool(torch.isfinite(x).all()):
            raise ValueError("non-finite values in the rows to pack")
        rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8, max=65000.0)
        xn = (x / rms).reshape(-1, self.block_dim)
        idx = torch.empty(xn.shape[0], dtype=torch.long, device=xn.device)
        for lo in range(0, xn.shape[0], 32768):               # bound the [N, C] distance block
            sl = slice(lo, lo + 32768)
            idx[sl] = (2.0 * (xn[sl] @ self.cb.T) - self.cb_n2[None, :]).argmax(dim=-1)
        idx = idx.reshape(x.shape[0], self.n_blocks)
        if self.bits == 8:
            packed = idx.to(torch.uint8)
        elif self.bits == 6:
            packed = pack6(idx)
        else:
            packed = pack12(idx)
        return packed.contiguous(), rms.to(torch.float16)

    @torch.no_grad()
    def _dequantize(self, packed: torch.Tensor, rms: torch.Tensor) -> torch.Tensor:
        if self.bits == 8:
            idx = packed.to(torch.int64)
        elif self.bits == 6:
            idx = unpack6(packed, self.n_blocks)
        else:
            idx = unpack12(packed, self.n_blocks)
        vals = self.cb[idx].reshape(packed.shape[0], self.D)
        return vals * rms.float()

    @torch.no_grad()
    def encode_k(self, k: torch.Tensor, check: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mu_k is None or self.w_k is None:
            raise TypeError("PhaseCodec gauge is not fitted")
        if k.is_cuda:
            from tools.k_phase_mqa import phase_encode_rows
            got = phase_encode_rows(k, self, which="k", check=check)
            if got is not None:
                return got
        return self._quantize(((k.float() - self.mu_k) * self.w_k) @ self.rh, check)

    @torch.no_grad()
    def encode_v(self, v: torch.Tensor, check: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mu_v is None or self.wo_w is None:
            raise TypeError("PhaseCodec value gauge is not fitted")
        if v.is_cuda:
            from tools.k_phase_mqa import phase_encode_rows
            got = phase_encode_rows(v, self, which="v", check=check)
            if got is not None:
                return got
        return self._quantize(((v.float() - self.mu_v) * self.wo_w) @ self.rh, check)

    @torch.no_grad()
    def decode_k(self, packed: torch.Tensor, rms: torch.Tensor, out_dtype=torch.bfloat16) -> torch.Tensor:
        return ((self._dequantize(packed, rms) @ self.rh.T) / self.w_k.clamp_min(1e-6) + self.mu_k).to(out_dtype)

    @torch.no_grad()
    def decode_v(self, packed: torch.Tensor, rms: torch.Tensor, out_dtype=torch.bfloat16) -> torch.Tensor:
        return ((self._dequantize(packed, rms) @ self.rh.T) / self.wo_w.clamp_min(1e-6) + self.mu_v).to(out_dtype)

    @torch.no_grad()
    def decode_rows(self, which: str, packed: torch.Tensor, rms: torch.Tensor, rows: torch.Tensor,
                    out_dtype=torch.bfloat16, chunk: int = 32768) -> torch.Tensor:
        """Decode the given cache rows (a LongTensor of row ids) in chunks; [U, D]."""
        fn = self.decode_k if which == "k" else self.decode_v
        out = torch.empty((rows.numel(), self.D), dtype=out_dtype, device=packed.device)
        for lo in range(0, rows.numel(), chunk):
            r = rows[lo:lo + chunk]
            out[lo:lo + chunk] = fn(packed.index_select(0, r), rms.index_select(0, r), out_dtype)
        return out


if __name__ == "__main__":
    # Regenerate KEY_SHRINKAGE: how much each codebook shrinks the dot product with an independent
    # vector, by Monte Carlo on the codebook's own source (a unit Gaussian in 4-D).
    torch.manual_seed(20261231)
    measured = {}
    for fmt, (cb_name, block_dim, _, _) in PHASE_FORMATS.items():
        codec = PhaseCodec(fmt, 16)
        x = torch.randn(400000, block_dim)
        xh = codec.cb[torch.cdist(x, codec.cb).argmin(1)]
        measured[cb_name] = round(float((xh * x).sum(1).mean() / (x * x).sum(1).mean()), 4)
    print("KEY_SHRINKAGE =", measured)
