"""Hy4-flash opt-in SM121a FP8 E4M3 prefill (`HY4_PF_FP8=1`, default off).

Track B acceleration isolated strictly inside `engine/models/hy4_flash/`:
  - Dense EXL3 projections (`M >= MIN_ROWS`, `N >= 1536`): direct `mul1 -> E4M3` fixed-scale (`128.0`)
    slab reconstruction (halves slab bytes, zero weight amax), fused BF16->WHT128->FP8 input rotations
    (single, 2/3-way multi, mul_sigmoid, silu_mul, ascending-ID moe_combine), scalar-scaled
    `torch._scaled_mm` (~196-200 TFLOPS on SM121a), and BF16 WHT128+rescale output epilogue.
    Tiny latent/query bottleneck projections (`N < 1536`, e.g. `kv_a_proj_with_mqa` and `q_a_proj`)
    stay exact FP16 to preserve cached KV latent accuracy (`16/16` greedy match, median KL < 0.002).
  - Routed MoE (`M >= MIN_ROWS`, `gu_kb in {35, 4}`): warp-per-row paired gate+up FP8 rotation
    with zero-shuffle K-bijection fragment packing + 2x4-warp (`2 CTAs/SM`, `BM=64` or `BM=128`)
    native `m16n8k32.e4m3` Gate+Up+SwiGLU into exact FP16 `XD` + 2x4-warp (`2 CTAs/SM`) exact FP16
    Down projection (`dn_kb in {35, 4, 5}`).
  - Attention (`M >= MIN_ROWS`): L2-tiled unabsorbed sliding-window FlashAttention-2 on the 30 window
    layers (`H=64, nope=192, rope=64, v=256`, 4-head L2-hot K/V tiles, `BQ=64`, `BK=32`, SFU `exp2`).
    Sparse layers, decode, and DFly keep exact absorbed `exp`.

When `HY4_PF_FP8=0` (the default), nothing in this module is called and every prefill bit matches
the baseline fixed-order path identically.
"""

from __future__ import annotations

import functools
import threading

import torch
import torch.nn.functional as F

from engine import native_build as nb
from tools import exl3_linear as X
from tools import gpu as _gpu

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False

INV128_F = 1.0 / 128.0
LOG2E_F = 1.4426950408889634
SLAB_N_FP8 = 16384
MIN_ROWS = 512

_CUDA = nb.source(__file__, "hy4_prefill_fp8.cu")
_CPP = nb.source(__file__, "hy4_prefill_fp8.cpp")


def available(device) -> bool:
    """True on SM89+ CUDA devices with inline CUDA extension support (SM121a/SM120/SM90/SM89)."""
    try:
        dev = torch.device(device)
        if dev.type != "cuda" or not _gpu.profile(dev).inline("fn_kernels"):
            return False
        major, minor = torch.cuda.get_device_capability(dev)
        return (major, minor) >= (8, 9)
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=1)
def _module():
    tag = nb.tag(_CPP, _CUDA)
    return nb.load(
        f"hy4_prefill_fp8_{tag}",
        cpp_sources=[_CPP],
        cuda_sources=[_CUDA],
        functions=[
            "hy4_exl3_recon_fp8",
            "hy4_exl3_rot_in_fp8",
            "hy4_exl3_rot_in_multi_fp8",
            "hy4_exl3_mul_sigmoid_rot_in_fp8",
            "hy4_exl3_silu_mul_rot_in_fp8",
            "hy4_exl3_combine_rot_prefill_fp8",
            "hy4_exl3_rot_out_bf16",
            "hy4_pair_rot_fp8",
            "hy4_plan_iend128",
            "hy4_prefill_gud_fp8_kb",
            "hy4_prefill_down_fp16_kb",
        ],
        extra_cuda_cflags=["-O3", "-lineinfo", *_gpu.arch_flags("fn_kernels")],
        verbose=False,
    )


# ------------------------------------------------------------------ Ephemeral per-layer FP8 slab cache
_SLAB_LOCK = threading.Lock()
_SLAB_DEPTH = 0
_SLAB_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def slab_cache_on() -> None:
    global _SLAB_DEPTH
    with _SLAB_LOCK:
        _SLAB_DEPTH += 1


def slab_cache_clear() -> None:
    with _SLAB_LOCK:
        _SLAB_CACHE.clear()


def slab_cache_off() -> None:
    global _SLAB_DEPTH
    with _SLAB_LOCK:
        _SLAB_DEPTH = max(0, _SLAB_DEPTH - 1)
        if _SLAB_DEPTH == 0:
            _SLAB_CACHE.clear()


def recon_fp8_slab(w, n0: int, n1: int) -> torch.Tensor:
    """Reconstruct EXL3 columns `[n0, n1)` directly into `[n1-n0, K]` `float8_e4m3fn` (fixed scale=128)."""
    key = (id(w), int(n0), int(n1))
    with _SLAB_LOCK:
        if _SLAB_DEPTH > 0:
            hit = _SLAB_CACHE.get(key)
            if hit is not None:
                return hit
    wi8 = torch.empty((n1 - n0, w.K), dtype=torch.float8_e4m3fn, device=w.t.device)
    _module().hy4_exl3_recon_fp8(w.t, wi8, int(w.kb), int(n0))
    with _SLAB_LOCK:
        if _SLAB_DEPTH > 0:
            _SLAB_CACHE[key] = wi8
    return wi8


_SCALAR_CACHE: dict[tuple[str, float], torch.Tensor] = {}


def _scalar_f32(device: torch.device, val: float) -> torch.Tensor:
    key = (str(device), float(val))
    t = _SCALAR_CACHE.get(key)
    if t is None:
        t = torch.tensor([float(val)], dtype=torch.float32, device=device)
        _SCALAR_CACHE[key] = t
    return t


def _align_bf16(x: torch.Tensor) -> torch.Tensor:
    if x.stride(1) != 1 or x.stride(0) % 4 != 0 or x.data_ptr() % 8 != 0:
        x = x.contiguous()
        if x.data_ptr() % 8 != 0:
            x = x.clone()
    return x


def scaled_mm_rot_fp8(
    a_fp8: torch.Tensor,
    b_col_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    svh: torch.Tensor,
    out: torch.Tensor,
    *,
    strip_m: int = 4096,
) -> torch.Tensor:
    """Scalar-scaled `torch._scaled_mm` (~196-200 TF on SM121a) + exact per-row rescale inside `rot_out_bf16`."""
    M = int(a_fp8.shape[0])
    dev = a_fp8.device
    s_one = _scalar_f32(dev, 1.0)
    s_inv = _scalar_f32(dev, INV128_F)
    b_t = b_col_fp8.T
    mod = _module()
    if M <= strip_m:
        yp = torch._scaled_mm(a_fp8, b_t, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        mod.hy4_exl3_rot_out_bf16(yp, row_scale, svh, out)
        return out
    for m0 in range(0, M, strip_m):
        m1 = min(M, m0 + strip_m)
        yp = torch._scaled_mm(a_fp8[m0:m1], b_t, scale_a=s_one, scale_b=s_inv, out_dtype=torch.bfloat16)
        mod.hy4_exl3_rot_out_bf16(yp, row_scale[m0:m1].contiguous(), svh, out[m0:m1])
    return out


def _finish_dense_fp8(xh8: torch.Tensor, row_scale: torch.Tensor, w, out: torch.Tensor | None = None) -> torch.Tensor:
    M = int(xh8.shape[-2])
    if out is None:
        out = torch.empty((M, w.N), dtype=torch.bfloat16, device=xh8.device)
    if xh8.dim() == 2:
        for _, n0, n1 in X.segments(w, SLAB_N_FP8):
            wi8 = recon_fp8_slab(w, n0, n1)
            scaled_mm_rot_fp8(xh8, wi8, row_scale, w.svh[n0:n1], out[:, n0:n1])
    else:
        for g, n0, n1 in X.segments(w, SLAB_N_FP8):
            wi8 = recon_fp8_slab(w, n0, n1)
            scaled_mm_rot_fp8(xh8[g], wi8, row_scale[g], w.svh[n0:n1], out[:, n0:n1])
    return out


def can_dense_fp8(w, M: int, K: int) -> bool:
    """Whether dense projection `w` at `[M, K]` fits the opt-in FP8 prefill path.
    Tiny latent/query bottleneck projections (`N < 1536`, e.g. `kv_a_proj_with_mqa` and `q_a_proj`)
    stay exact FP16 so cached KV latents preserve full precision with negligible FLOP cost."""
    return (M >= MIN_ROWS and K % 128 == 0 and hasattr(w, "suh") and hasattr(w, "t")
            and w.t.is_cuda and not w.out_fp32 and w.K == K and w.N >= 1536 and w.N % 128 == 0
            and w.kb in (2, 3, 4, 5, 6, 7, 8, 15, 25, 35) and K <= 32768)


def linear_fp8(x: torch.Tensor, w, out: torch.Tensor | None = None) -> torch.Tensor:
    """End-to-end direct `mul1 -> FP8 E4M3` EXL3 prefill linear."""
    x2 = _align_bf16(x)
    M, K = int(x2.shape[0]), int(x2.shape[1])
    G = int(w.suh.shape[0])
    xh8 = torch.empty((G, M, K), dtype=torch.float8_e4m3fn, device=x2.device)
    rsc = torch.empty((G, M), dtype=torch.float32, device=x2.device)
    _module().hy4_exl3_rot_in_fp8(x2, w.suh, xh8, rsc)
    return _finish_dense_fp8(xh8, rsc, w, out=out)


def linear_multi_fp8(x: torch.Tensor, ws: tuple) -> list[torch.Tensor]:
    """Read `x [M, K]` bf16 once and run 2 or 3 shared-input EXL3 projections in FP8."""
    x2 = _align_bf16(x)
    M, K = int(x2.shape[0]), int(x2.shape[1])
    dev = x2.device
    n = len(ws)
    assert n in (2, 3)
    xh8s = [torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev) for _ in range(n)]
    rscs = [torch.empty((M,), dtype=torch.float32, device=dev) for _ in range(n)]
    _module().hy4_exl3_rot_in_multi_fp8(
        x2,
        ws[0].suh.reshape(-1), ws[1].suh.reshape(-1), ws[2].suh.reshape(-1) if n == 3 else None,
        xh8s[0], rscs[0],
        xh8s[1], rscs[1],
        xh8s[2] if n == 3 else None, rscs[2] if n == 3 else None,
    )
    return [_finish_dense_fp8(xh8, rsc, w) for xh8, rsc, w in zip(xh8s, rscs, ws)]


def mul_sigmoid_linear_fp8(x: torch.Tensor, g: torch.Tensor, w) -> torch.Tensor:
    """Fused `mul_sigmoid(x, g)` + WHT128 + FP8 quant + FP8 EXL3 GEMM."""
    x2, g2 = _align_bf16(x), _align_bf16(g)
    M, K = int(x2.shape[0]), int(x2.shape[1])
    xh8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x2.device)
    rsc = torch.empty((M,), dtype=torch.float32, device=x2.device)
    _module().hy4_exl3_mul_sigmoid_rot_in_fp8(x2, g2, w.suh.reshape(-1), xh8, rsc)
    return _finish_dense_fp8(xh8, rsc, w)


def silu_mul_linear_fp8(g: torch.Tensor, u: torch.Tensor, w) -> torch.Tensor:
    """Fused `F.silu(g) * u` + WHT128 + FP8 quant + FP8 EXL3 GEMM."""
    g2, u2 = _align_bf16(g), _align_bf16(u)
    M, K = int(g2.shape[0]), int(g2.shape[1])
    xh8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=g2.device)
    rsc = torch.empty((M,), dtype=torch.float32, device=g2.device)
    _module().hy4_exl3_silu_mul_rot_in_fp8(g2, u2, w.suh.reshape(-1), xh8, rsc)
    return _finish_dense_fp8(xh8, rsc, w)


def combine_linear_fp8(yd: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, w) -> torch.Tensor:
    """Fused ascending-ID `moe_combine` + WHT128 + FP8 quant + FP8 EXL3 GEMM."""
    M = int(ids.shape[0])
    K = int(yd.shape[1])
    xh8 = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=yd.device)
    rsc = torch.empty((M,), dtype=torch.float32, device=yd.device)
    _module().hy4_exl3_combine_rot_prefill_fp8(
        yd.contiguous(), ids.to(torch.int32).contiguous(), wts.contiguous(),
        w.suh.reshape(-1), xh8, rsc,
    )
    return _finish_dense_fp8(xh8, rsc, w)


# ------------------------------------------------------------------ Hybrid FP8 Routed MoE Prefill
def moe_grouped_hy4_fp8(x: torch.Tensor, ids: torch.Tensor, bank, clamp: float | None = None,
                        bm: int | None = None) -> torch.Tensor:
    """Hybrid FP8 routed MoE prefill: 2x4-warp (`2 CTAs/SM`) FP8 `m16n8k32.e4m3` Gate+Up+SwiGLU ->
    exact FP16 XD -> 2x4-warp (`2 CTAs/SM`) exact FP16 Down (`dn_kb in {35, 4, 5}`)."""
    from engine.models.hy4_flash import native as NV
    from tools import fn_prefill_kernels as PK
    M, S = int(ids.shape[0]), int(ids.shape[1])
    G = int(bank.n)
    pair = NV._bank_pair(bank)
    if pair is None or pair[0] not in (35, 4) or G > 1024 or bank.H > 3072 or M < MIN_ROWS:
        return NV.moe_grouped_hy4(x, ids, bank, clamp=clamp)
    gu_kb, dn_kb = pair
    P = M * S
    R = ((P + 15 * G + 15) // 16) * 16
    # Use BM=128 once average expert occupancy reaches >= 48 pairs (4k/8k chunks) to halve weight DRAM traffic
    use_bm = int(bm) if bm in (64, 128) else (128 if P >= 48 * G else 64)
    dev = x.device
    nv_mod = NV._module()
    fp8_mod = _module()
    lim = float(clamp) if (clamp is not None and clamp > 0) else 0.0

    cnt = NV._ws_get("cnt", (G,), torch.int32, dev)
    pstart = NV._ws_get("pstart", (G,), torch.int32, dev)
    raw_start = NV._ws_get("raw_start", (G,), torch.int32, dev)
    iend16 = NV._ws_get("iend16", (G,), torch.int32, dev)
    iend64 = NV._ws_get("iend64", (G,), torch.int32, dev)
    dst = NV._ws_get("dst", (R,), torch.int32, dev)
    sorted_e, order = torch.sort(ids.reshape(-1).to(torch.int32), stable=True)
    nv_mod.hy4_group_plan(sorted_e, order, G, cnt, pstart, raw_start, iend16, iend64, dst)

    if use_bm == 128:
        iend = NV._ws_get("iend128", (G,), torch.int32, dev)
        fp8_mod.hy4_plan_iend128(cnt, iend)
        items = P // 128 + G
    else:
        iend = iend64
        items = P // 64 + G

    # Alias xh8 and yd in the shared pf_workspace byte buffer (never live simultaneously)
    xh8 = NV._ws_get("xh_yd", (2, R, bank.H), torch.float8_e4m3fn, dev)
    rsc = NV._ws_get("fp8_rsc", (2, R), torch.float32, dev)
    fp8_mod.hy4_pair_rot_fp8(x, S, cnt, pstart, iend16, dst, bank.tr, bank.kb, bank.su, bank.sv, xh8, rsc)

    xd = NV._ws_get("xd", (1, R, bank.I), torch.float16, dev)
    fp8_mod.hy4_prefill_gud_fp8_kb(xh8, rsc, cnt, pstart, iend, bank.tr, bank.kb, bank.su, bank.sv, xd, items, gu_kb, use_bm, lim)
    del xh8

    yd = NV._ws_get("xh_yd", (P, bank.H), torch.float32, dev)
    if dn_kb in (35, 4, 5):
        fp8_mod.hy4_prefill_down_fp16_kb(xd, cnt, pstart, iend, dst, bank.tr, bank.kb, bank.su, bank.sv, yd, items, dn_kb, use_bm)
    else:
        pk_mod = PK._module()
        pk_mod.pre_group_gemm(xd, cnt, pstart, iend64, bank.tr, bank.kb, bank.su, bank.sv, 2, bank.H, yd, dst, P // 64 + G, 4, dn_kb)
    return yd


# ------------------------------------------------------------------ L2-Tiled Unabsorbed SWA FA2
if HAVE_TRITON:
    LOG2E = tl.constexpr(LOG2E_F)

    @triton.jit
    def _swa_unabs_fa2_kernel(
        QN, QR, KN, KR, V, SINK, OUT,
        T, L_BUF, L0, scale_log2,
        s_qn_t, s_qn_h, s_qr_t, s_qr_h,
        s_kn_h, s_kn_l, s_kr_l,
        s_v_h, s_v_l, s_o_t, s_o_h,
        WN: tl.constexpr, DN0: tl.constexpr, DN1: tl.constexpr,
        DR: tl.constexpr, DV: tl.constexpr,
        BQ: tl.constexpr, BK: tl.constexpr,
    ):
        """L2-tiled unabsorbed sliding-window FlashAttention-2 with learnable sink and SFU exp2.
        Supports exact `nope=192` (`DN0=128, DN1=64`) and `nope=128` (`DN0=128, DN1=0`) with zero padding.
        `buf[j]` holds sequence position `L0 - (WN - 1) + j`; query `t` holds `L0 + t` and attends
        to `j in [max(WN - 1 - L0, t) .. t + WN - 1]`."""
        q_blk = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        q0 = q_blk * BQ
        qt = q0 + tl.arange(0, BQ)
        qm = qt < T

        d0 = tl.arange(0, DN0)
        dr = tl.arange(0, DR)
        dv = tl.arange(0, DV)

        qn0 = tl.load(QN + qt[:, None] * s_qn_t + h * s_qn_h + d0[None, :], mask=qm[:, None], other=0.0)
        if DN1 > 0:
            d1 = DN0 + tl.arange(0, DN1)
            qn1 = tl.load(QN + qt[:, None] * s_qn_t + h * s_qn_h + d1[None, :], mask=qm[:, None], other=0.0)
        qr = tl.load(QR + qt[:, None] * s_qr_t + h * s_qr_h + dr[None, :], mask=qm[:, None], other=0.0)

        m_i = tl.full([BQ], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BQ], dtype=tl.float32)
        acc = tl.zeros([BQ, DV], dtype=tl.float32)

        j_zero = tl.maximum(WN - 1 - L0, 0)
        j_start = tl.maximum(q0, j_zero)
        j_lo = (j_start // BK) * BK
        q_end = tl.minimum(q0 + BQ - 1, T - 1)
        j_hi = tl.minimum(q_end + WN, L_BUF)

        kn_base = KN + h * s_kn_h
        v_base = V + h * s_v_h

        # Split [j_lo, j_hi) into masked left edge, unmasked interior, and masked right edge.
        # A tile [k0, k0 + BK) is completely valid for all queries in [q0, q0 + BQ - 1] iff:
        #   k0 >= max(q0 + BQ - 1, j_zero)  and  k0 + BK <= min(q0 + WN, L_BUF).
        int_lo = tl.maximum(q0 + BQ - 1, j_zero)
        int_lo = ((int_lo + BK - 1) // BK) * BK
        int_lo = tl.minimum(tl.maximum(int_lo, j_lo), j_hi)
        int_hi_raw = tl.minimum(q0 + WN, L_BUF)
        int_hi = (int_hi_raw // BK) * BK
        int_hi = tl.maximum(int_lo, tl.minimum(int_hi, j_hi))

        # 1. Masked left boundary
        for k0 in range(j_lo, int_lo, BK):
            kj = k0 + tl.arange(0, BK)
            km = kj < L_BUF
            kn0 = tl.load(kn_base + kj[:, None] * s_kn_l + d0[None, :], mask=km[:, None], other=0.0)
            s = tl.dot(qn0, tl.trans(kn0))
            if DN1 > 0:
                kn1 = tl.load(kn_base + kj[:, None] * s_kn_l + d1[None, :], mask=km[:, None], other=0.0)
                s += tl.dot(qn1, tl.trans(kn1))
            kr = tl.load(KR + kj[:, None] * s_kr_l + dr[None, :], mask=km[:, None], other=0.0)
            s = (s + tl.dot(qr, tl.trans(kr))) * scale_log2
            valid = (kj[None, :] >= qt[:, None]) & (kj[None, :] <= qt[:, None] + (WN - 1)) & (kj[None, :] >= j_zero) & km[None, :]
            s = tl.where(valid, s, -float("inf"))
            m_tile = tl.max(s, 1)
            m_new = tl.maximum(m_i, m_tile)
            has_any = m_new > -1e30
            m_safe = tl.where(has_any, m_new, 0.0)
            p = tl.where(valid, tl.math.exp2(s - m_safe[:, None]), 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + kj[:, None] * s_v_l + dv[None, :], mask=km[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        # 2. Unmasked full-window interior (~78% of tiles for WN=512, BQ=64, BK=64)
        for k0 in range(int_lo, int_hi, BK):
            kj = k0 + tl.arange(0, BK)
            kn0 = tl.load(kn_base + kj[:, None] * s_kn_l + d0[None, :])
            s = tl.dot(qn0, tl.trans(kn0))
            if DN1 > 0:
                kn1 = tl.load(kn_base + kj[:, None] * s_kn_l + d1[None, :])
                s += tl.dot(qn1, tl.trans(kn1))
            kr = tl.load(KR + kj[:, None] * s_kr_l + dr[None, :])
            s = (s + tl.dot(qr, tl.trans(kr))) * scale_log2
            m_new = tl.maximum(m_i, tl.max(s, 1))
            p = tl.math.exp2(s - m_new[:, None])
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + kj[:, None] * s_v_l + dv[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        # 3. Masked right boundary
        for k0 in range(int_hi, j_hi, BK):
            kj = k0 + tl.arange(0, BK)
            km = kj < L_BUF
            kn0 = tl.load(kn_base + kj[:, None] * s_kn_l + d0[None, :], mask=km[:, None], other=0.0)
            s = tl.dot(qn0, tl.trans(kn0))
            if DN1 > 0:
                kn1 = tl.load(kn_base + kj[:, None] * s_kn_l + d1[None, :], mask=km[:, None], other=0.0)
                s += tl.dot(qn1, tl.trans(kn1))
            kr = tl.load(KR + kj[:, None] * s_kr_l + dr[None, :], mask=km[:, None], other=0.0)
            s = (s + tl.dot(qr, tl.trans(kr))) * scale_log2
            valid = (kj[None, :] >= qt[:, None]) & (kj[None, :] <= qt[:, None] + (WN - 1)) & (kj[None, :] >= j_zero) & km[None, :]
            s = tl.where(valid, s, -float("inf"))
            m_tile = tl.max(s, 1)
            m_new = tl.maximum(m_i, m_tile)
            has_any = m_new > -1e30
            m_safe = tl.where(has_any, m_new, 0.0)
            p = tl.where(valid, tl.math.exp2(s - m_safe[:, None]), 0.0)
            alpha = tl.where(m_i > -1e30, tl.math.exp2(m_i - m_safe), 0.0)
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(v_base + kj[:, None] * s_v_l + dv[None, :], mask=km[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        sink_l2 = tl.load(SINK + h) * LOG2E
        mx = tl.maximum(m_i, sink_l2)
        a = tl.math.exp2(m_i - mx)
        o = acc * (a / (l_i * a + tl.math.exp2(sink_l2 - mx)))[:, None]
        tl.store(OUT + qt[:, None] * s_o_t + h * s_o_h + dv[None, :], o.to(tl.bfloat16), mask=qm[:, None])


def swa_unabs_prefill(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    buf: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    sink: torch.Tensor,
    L0: int,
    Wn: int,
    scale: float,
    head_tile: int = 16,
) -> torch.Tensor:
    """L2-tiled unabsorbed sliding-window FlashAttention-2 for Hy4 window layers
    (`H=64, nope in {128, 192}, rope=64, v in {128, 256}`).
    Expands `head_tile` heads at a time via zero-copy `torch.bmm` into a compact L2-friendly
    `[HB, L_buf, DN]` / `[HB, L_buf, DV]` buffer, then immediately runs the `BQ=64, BK=64` tiled
    SWA FA2 kernel from L2 cache."""
    T, H, DN = q_nope.shape
    DR = q_rope.shape[2]
    R = wk.shape[2]
    DV = wv.shape[2]
    L_buf = buf.shape[0]
    assert DN in (128, 192) and DR == 64 and DV in (128, 256) and H % head_tile == 0
    c_kv = buf[:, :R]
    k_rope = buf[:, R:].contiguous()
    sink_flat = sink.reshape(-1)
    out = torch.empty((T, H, DV), dtype=q_nope.dtype, device=q_nope.device)
    HB = int(head_tile)
    k_nope = torch.empty((HB, L_buf, DN), dtype=q_nope.dtype, device=q_nope.device)
    v_exp = torch.empty((HB, L_buf, DV), dtype=q_nope.dtype, device=q_nope.device)
    c_exp = c_kv.unsqueeze(0).expand(HB, L_buf, R)
    BQ, BK = 64, 64
    num_warps = 8 if DV >= 256 else 4
    num_stages = 1 if DV >= 256 else 2
    grid = ((T + BQ - 1) // BQ, HB)
    DN0, DN1 = 128, DN - 128
    scale_l2 = float(scale) * LOG2E_F
    for h0 in range(0, H, HB):
        h1 = h0 + HB
        torch.bmm(c_exp, wk[h0:h1].transpose(1, 2), out=k_nope)
        torch.bmm(c_exp, wv[h0:h1], out=v_exp)
        qn_s = q_nope[:, h0:h1]
        qr_s = q_rope[:, h0:h1]
        o_s = out[:, h0:h1]
        _swa_unabs_fa2_kernel[grid](
            qn_s, qr_s, k_nope, k_rope, v_exp, sink_flat[h0:h1], o_s,
            T, L_buf, int(L0), scale_l2,
            qn_s.stride(0), qn_s.stride(1), qr_s.stride(0), qr_s.stride(1),
            k_nope.stride(0), k_nope.stride(1), k_rope.stride(0),
            v_exp.stride(0), v_exp.stride(1), o_s.stride(0), o_s.stride(1),
            WN=int(Wn), DN0=DN0, DN1=DN1, DR=int(DR), DV=int(DV), BQ=BQ, BK=BK,
            num_warps=num_warps, num_stages=num_stages,
        )
    return out
