"""Fused Triton kernel for the PhaseAttn-style packed KV of the sparse MQA layers.

`phase_decode_rows` turns a tile of packed rows into the values the attention needs in one kernel:
gather, codebook lookup, per-row scale, the Walsh-Hadamard transform, the per-channel weight and
mean, written as bf16. The attention itself then runs in the ordinary BF16 sparse-MQA kernel, so
nothing about the attention changes and the packed rows are never unpacked in PyTorch.

The decode follows `tools/phase_kv.py`: `(y * rms) -> Walsh-Hadamard -> * signs / sqrt(D) -> / w + mu`.
The transform is `y @ H` with the unnormalised `H` [D, D] in memory, taken in 64-wide slices (16
codebook blocks a slice), so no large intermediate leaves the kernel. Everything not served here
falls back to the PyTorch path.
"""

from __future__ import annotations

import math

import torch

try:  # pragma: no cover - Triton is absent on a CPU-only box
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # noqa: BLE001
    HAVE_TRITON = False


def _geometry(d: int) -> bool:
    """The kernels read a row in 64-wide slices of 16 codebook blocks."""
    return d > 0 and d % 64 == 0 and (d & (d - 1)) == 0


LOG2E = 1.4426950408889634


def served(head_dim: int, bits: int) -> bool:
    """True when the fused kernels can serve this geometry on CUDA."""
    return HAVE_TRITON and _geometry(int(head_dim)) and bits in (8, 6, 12)


if HAVE_TRITON:

    @triton.jit
    def _lookup4(p_ptr, cb_ptr, ids, valid, stride_c, byte_offset, NBLOCKS: tl.constexpr, BITS: tl.constexpr):
        """[BN, NBLOCKS] packed codes -> the four component tiles [BN, NBLOCKS] of the codebook
        vectors (component c of block b sits at column 4b + c). Plain gathers: safe as dot operands
        in either position."""
        offs_b = tl.arange(0, NBLOCKS)
        if BITS == 8:
            codes = tl.load(p_ptr + ids[:, None] * stride_c + (byte_offset + offs_b)[None, :],
                            mask=valid[:, None], other=0)
            codes = codes.to(tl.int32)
        else:
            g = offs_b // (4 if BITS == 6 else 2)
            j = offs_b % (4 if BITS == 6 else 2)
            base = p_ptr + ids[:, None] * stride_c + (byte_offset + g * 3)[None, :]
            b0 = tl.load(base, mask=valid[:, None], other=0).to(tl.int32)
            b1 = tl.load(base + 1, mask=valid[:, None], other=0).to(tl.int32)
            b2 = tl.load(base + 2, mask=valid[:, None], other=0).to(tl.int32)
            if BITS == 6:
                a = b0 & 0x3F
                b = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
                c = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
                d = (b2 >> 2) & 0x3F
                codes = tl.where(j[None, :] == 0, a, tl.where(j[None, :] == 1, b, tl.where(j[None, :] == 2, c, d)))
            else:                                             # 12 bits: two codes per three bytes
                c0 = b0 | ((b1 & 0x0F) << 8)
                c1 = (b1 >> 4) | (b2 << 4)
                codes = tl.where(j[None, :] == 0, c0, c1)
        x0 = tl.load(cb_ptr + codes * 4 + 0, mask=valid[:, None], other=0.0)
        x1 = tl.load(cb_ptr + codes * 4 + 1, mask=valid[:, None], other=0.0)
        x2 = tl.load(cb_ptr + codes * 4 + 2, mask=valid[:, None], other=0.0)
        x3 = tl.load(cb_ptr + codes * 4 + 3, mask=valid[:, None], other=0.0)
        return x0, x1, x2, x3

    @triton.jit
    def _lookup(p_ptr, cb_ptr, ids, valid, stride_c, byte_offset, NBLOCKS: tl.constexpr, BITS: tl.constexpr):
        """[BN, NBLOCKS] packed codes -> [BN, NBLOCKS * 4] codebook values, interleaved.

        Only for the decode-rows kernel, where the tile is the left operand of the transform's dot
        (checked against PyTorch). A dot operand built this way is wrong in some other positions in
        this Triton version, so the attention kernels use `_lookup4`."""
        x0, x1, x2, x3 = _lookup4(p_ptr, cb_ptr, ids, valid, stride_c, byte_offset, NBLOCKS, BITS)
        return tl.interleave(tl.interleave(x0, x2), tl.interleave(x1, x3))

    @triton.jit
    def _codebook_tile(p_ptr, cb_ptr, ids, valid, stride_c, NBLOCKS: tl.constexpr, BITS: tl.constexpr):
        """[BN, NBLOCKS] packed codes -> [BN, NBLOCKS * 4] codebook values, no transform: the raw
        vector `y` a scorer multiplies with a query brought into the same frame."""
        return _lookup(p_ptr, cb_ptr, ids, valid, stride_c, 0, NBLOCKS, BITS)

    @triton.jit
    def _decode_tile(p_ptr, r_ptr, cb_ptr, h_ptr, s_ptr, w_ptr, m_ptr, ids, valid, stride_c,
                     D: tl.constexpr, BLOCK_N: tl.constexpr, NBLOCKS: tl.constexpr,
                     BITS: tl.constexpr, INV_SQRT_D: tl.constexpr):
        """The decoded tile [BLOCK_N, D] of the packed rows `ids`.

        The Walsh-Hadamard transform is `sum_c y_c @ H[c]` over four 64-wide slices of the row
        (a 64-wide slice is 16 codebook blocks), with the unnormalised `H` [D, D] in memory.
        """
        rms = tl.load(r_ptr + ids, mask=valid, other=0.0).to(tl.float32)
        offs_d = tl.arange(0, D)
        step = 16 if BITS == 8 else (12 if BITS == 6 else 24)        # bytes of one 64-wide slice (16 blocks)
        acc = tl.zeros([BLOCK_N, D], dtype=tl.float32)
        for c in tl.static_range(D // 64):
            yc = _lookup(p_ptr, cb_ptr, ids, valid, stride_c, c * step, 16, BITS)
            hc = tl.load(h_ptr + (c * 64 + tl.arange(0, 64))[:, None] * D + offs_d[None, :])
            acc += tl.dot(yc * rms[:, None], hc, out_dtype=tl.float32)
        signs = tl.load(s_ptr + offs_d)
        w = tl.maximum(tl.load(w_ptr + offs_d), 1e-6)
        mu = tl.load(m_ptr + offs_d)
        return (acc * signs[None, :]) * INV_SQRT_D / w[None, :] + mu[None, :]

    @triton.jit
    def _decode_rows_kernel(p_ptr, r_ptr, cb_ptr, h_ptr, s_ptr, w_ptr, m_ptr, rows_ptr, out_ptr,
                            stride_c, stride_o, n_rows, D: tl.constexpr, BLOCK_N: tl.constexpr,
                            NBLOCKS: tl.constexpr, BITS: tl.constexpr, INV_SQRT_D: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        valid = offs < n_rows
        ids = tl.load(rows_ptr + offs, mask=valid, other=0).to(tl.int64)
        t = _decode_tile(p_ptr, r_ptr, cb_ptr, h_ptr, s_ptr, w_ptr, m_ptr, ids, valid, stride_c,
                         D, BLOCK_N, NBLOCKS, BITS, INV_SQRT_D)
        tl.store(out_ptr + offs[:, None] * stride_o + tl.arange(0, D)[None, :], t.to(out_ptr.dtype.element_ty),
                 mask=valid[:, None])


    @triton.jit
    def _phase_mqa_split_kernel(qt_ptr, bias_ptr, kp_ptr, kr_ptr, vp_ptr, vr_ptr, cb_ptr, idx_ptr,
                                pm_ptr, pl_ptr, pacc_ptr,
                                stride_qm, stride_qh, stride_kc, stride_vc, stride_im,
                                stride_pm, stride_pacc_m, stride_pacc_h, sm_scale_log2,
                                H: tl.constexpr, BLOCK_H: tl.constexpr, D: tl.constexpr, TOPK: tl.constexpr,
                                ROWS: tl.constexpr, BLOCK_N: tl.constexpr, NBLOCKS: tl.constexpr,
                                BITS: tl.constexpr):
        """One query row, a slice of its selected rows, decode inside the attention.

        The keys are scored in their raw codebook frame (`qt`, `bias` carry the Hadamard, signs,
        weight and mean of the key gauge) and the values are accumulated raw; the caller applies
        the value gauge once to the accumulated vector. Writes this slice's running maximum, sum
        and raw accumulator for the log-sum-exp merge.

        The codebook vectors are kept as their four component tiles and never interleaved: in this
        Triton version a dot operand built with `tl.interleave` is wrong in some positions.
        """
        q_idx = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        row0 = s * ROWS
        row1 = tl.minimum(row0 + ROWS, TOPK)
        offs_h = tl.arange(0, BLOCK_H)
        h_mask = offs_h < H
        offs_b = tl.arange(0, NBLOCKS)
        qbase = qt_ptr + q_idx * stride_qm + offs_h[:, None] * stride_qh
        q0 = tl.load(qbase + (0 + 4 * offs_b)[None, :], mask=h_mask[:, None], other=0.0)
        q1 = tl.load(qbase + (1 + 4 * offs_b)[None, :], mask=h_mask[:, None], other=0.0)
        q2 = tl.load(qbase + (2 + 4 * offs_b)[None, :], mask=h_mask[:, None], other=0.0)
        q3 = tl.load(qbase + (3 + 4 * offs_b)[None, :], mask=h_mask[:, None], other=0.0)
        bias = tl.load(bias_ptr + q_idx * H + offs_h, mask=h_mask, other=0.0)
        e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        a0 = tl.zeros([BLOCK_H, NBLOCKS], dtype=tl.float32)
        a1 = tl.zeros([BLOCK_H, NBLOCKS], dtype=tl.float32)
        a2 = tl.zeros([BLOCK_H, NBLOCKS], dtype=tl.float32)
        a3 = tl.zeros([BLOCK_H, NBLOCKS], dtype=tl.float32)
        idx_base = idx_ptr + q_idx * stride_im
        n0 = row0
        while n0 < row1:
            offs_n = n0 + tl.arange(0, BLOCK_N)
            n_in = offs_n < row1
            kv_ids = tl.load(idx_base + offs_n, mask=n_in, other=-1).to(tl.int64)
            valid = n_in & (kv_ids >= 0)
            if tl.max(valid.to(tl.int32), axis=0) != 0:
                safe = tl.where(valid, kv_ids, 0)
                xk0, xk1, xk2, xk3 = _lookup4(kp_ptr, cb_ptr, safe, valid, stride_kc, 0, NBLOCKS, BITS)
                rk = tl.load(kr_ptr + safe, mask=valid, other=0.0).to(tl.float32)
                qk = (tl.dot(q0, tl.trans(xk0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(xk1), out_dtype=tl.float32)
                      + tl.dot(q2, tl.trans(xk2), out_dtype=tl.float32) + tl.dot(q3, tl.trans(xk3), out_dtype=tl.float32))
                qk = (qk * rk[None, :] + bias[:, None]) * sm_scale_log2
                qk = tl.where(h_mask[:, None] & valid[None, :], qk, -float("inf"))
                tile_max = tl.max(qk, axis=1)
                n_max = tl.maximum(tile_max, e_max)
                safe_max = tl.where(n_max == -float("inf"), 0.0, n_max)
                rescale = tl.exp2(e_max - safe_max)
                p = tl.where(h_mask[:, None] & valid[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
                e_sum = e_sum * rescale + tl.sum(p, axis=1)
                e_max = n_max
                xv0, xv1, xv2, xv3 = _lookup4(vp_ptr, cb_ptr, safe, valid, stride_vc, 0, NBLOCKS, BITS)
                rv = tl.load(vr_ptr + safe, mask=valid, other=0.0).to(tl.float32)
                pv = p * rv[None, :]
                a0 = a0 * rescale[:, None] + tl.dot(pv, xv0, out_dtype=tl.float32)
                a1 = a1 * rescale[:, None] + tl.dot(pv, xv1, out_dtype=tl.float32)
                a2 = a2 * rescale[:, None] + tl.dot(pv, xv2, out_dtype=tl.float32)
                a3 = a3 * rescale[:, None] + tl.dot(pv, xv3, out_dtype=tl.float32)
            n0 += BLOCK_N
        tl.store(pm_ptr + q_idx * stride_pm + s * H + offs_h, e_max, mask=h_mask)
        tl.store(pl_ptr + q_idx * stride_pm + s * H + offs_h, e_sum, mask=h_mask)
        pbase = pacc_ptr + q_idx * stride_pacc_m + s * stride_pacc_h + offs_h[:, None] * D
        tl.store(pbase + (0 + 4 * offs_b)[None, :], a0, mask=h_mask[:, None])
        tl.store(pbase + (1 + 4 * offs_b)[None, :], a1, mask=h_mask[:, None])
        tl.store(pbase + (2 + 4 * offs_b)[None, :], a2, mask=h_mask[:, None])
        tl.store(pbase + (3 + 4 * offs_b)[None, :], a3, mask=h_mask[:, None])


    @triton.jit
    def _phase_query_kernel(q_ptr, s_ptr, iw_ptr, mu_ptr, h_ptr, qt_ptr, bias_ptr,
                            stride_qm, stride_qh, stride_tm, stride_th, stride_bm,
                            D: tl.constexpr, NBLOCKS: tl.constexpr, INV_SQRT_D: tl.constexpr):
        """`qt[m, h] = H (q * signs * INV_SQRT_D / w_k)` and `bias[m, h] = q . mu_k`, one program
        per (query, head): a row's result does not depend on how many rows the batch holds."""
        m = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        base = q_ptr + m * stride_qm + h * stride_qh
        offs_b = tl.arange(0, NBLOCKS)
        t0 = tl.zeros([NBLOCKS], dtype=tl.float32)
        t1 = tl.zeros([NBLOCKS], dtype=tl.float32)
        t2 = tl.zeros([NBLOCKS], dtype=tl.float32)
        t3 = tl.zeros([NBLOCKS], dtype=tl.float32)
        bias = tl.zeros([1], dtype=tl.float32)
        for t in tl.static_range(D // 64):
            offs = t * 64 + tl.arange(0, 64)
            q = tl.load(base + offs).to(tl.float32)
            a = q * tl.load(s_ptr + offs) * tl.load(iw_ptr + offs) * INV_SQRT_D
            hb = h_ptr + offs[:, None] * D + (4 * offs_b)[None, :]
            t0 += tl.sum(a[:, None] * tl.load(hb + 0), axis=0)
            t1 += tl.sum(a[:, None] * tl.load(hb + 1), axis=0)
            t2 += tl.sum(a[:, None] * tl.load(hb + 2), axis=0)
            t3 += tl.sum(a[:, None] * tl.load(hb + 3), axis=0)
            bias += tl.sum(q * tl.load(mu_ptr + offs))
        ob = qt_ptr + m * stride_tm + h * stride_th + 4 * offs_b
        tl.store(ob + 0, t0)
        tl.store(ob + 1, t1)
        tl.store(ob + 2, t2)
        tl.store(ob + 3, t3)
        tl.store(bias_ptr + m * stride_bm + h, tl.sum(bias))

    @triton.jit
    def _phase_combine_kernel(pm_ptr, pl_ptr, pacc_ptr, h_ptr, s_ptr, iw_ptr, mu_ptr, out_ptr,
                              stride_pm, stride_ps, stride_pacc_m, stride_pacc_s, stride_om, stride_oh,
                              S: tl.constexpr, D: tl.constexpr, INV_SQRT_D: tl.constexpr):
        """Merge a query row's slices (log-sum-exp) and apply the value gauge, one program per
        (query, head), in a fixed operation order (so the result is the same for any batch size)."""
        m = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        offs_s = tl.arange(0, S)
        pm = tl.load(pm_ptr + m * stride_pm + offs_s * stride_ps + h)
        pl = tl.load(pl_ptr + m * stride_pm + offs_s * stride_ps + h)
        # a query row whose selected indices are all -1 has -inf in every slice: the merge must
        # answer 0 (as the reference does), not exp2(-inf - -inf)
        pmax = tl.max(pm, axis=0)
        w = tl.exp2(pm - tl.where(pmax == float("-inf"), 0.0, pmax))
        l = tl.sum(w * pl, axis=0)
        inv_l = tl.where(l > 0.0, 1.0 / l, 0.0)
        a0 = tl.zeros([64], dtype=tl.float32)
        a1 = tl.zeros([64], dtype=tl.float32)
        a2 = tl.zeros([64], dtype=tl.float32)
        a3 = tl.zeros([64], dtype=tl.float32)
        for t in tl.static_range(D // 64):
            cols = t * 64 + tl.arange(0, 64)
            tile = tl.load(pacc_ptr + m * stride_pacc_m + h * D + offs_s[:, None] * stride_pacc_s + cols[None, :])
            at = tl.sum(tile * w[:, None], axis=0) * inv_l
            if t == 0:
                a0 = at
            elif t == 1:
                a1 = at
            elif t == 2:
                a2 = at
            else:
                a3 = at
        for t in tl.static_range(D // 64):
            cols = t * 64 + tl.arange(0, 64)
            o = tl.zeros([64], dtype=tl.float32)
            for u in tl.static_range(D // 64):
                au = a0 if u == 0 else (a1 if u == 1 else (a2 if u == 2 else a3))
                o += tl.sum(au[:, None] * tl.load(h_ptr + (u * 64 + tl.arange(0, 64))[:, None] * D + cols[None, :]),
                            axis=0)
            o = o * tl.load(s_ptr + cols) * tl.load(iw_ptr + cols) * INV_SQRT_D + tl.load(mu_ptr + cols)
            # a row that selected nothing has l == 0: the reference kernel answers 0, and so does
            # this one (the value gauge would otherwise turn the empty sum into its mean)
            o = tl.where(l > 0.0, o, 0.0)
            tl.store(out_ptr + m * stride_om + h * stride_oh + cols, o.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _phase_encode_rows_kernel(x_ptr, mu_ptr, w_ptr, s_ptr, h_ptr, cb_ptr, cb_n2_ptr,
                                  out_ptr, rms_ptr, stride_x, stride_o,
                                  D: tl.constexpr, NBLOCKS: tl.constexpr, CENTROIDS: tl.constexpr,
                                  INV_SQRT_D: tl.constexpr, BITS: tl.constexpr):
        """Row-invariant fused packed KV encode + bit-pack: one program per row, fixed reduction
        order across any batch size M (reproduces decode rows bit-identically inside verify)."""
        m = tl.program_id(0).to(tl.int64)
        offs_b = tl.arange(0, NBLOCKS)
        z0 = tl.zeros([NBLOCKS], dtype=tl.float32)
        z1 = tl.zeros([NBLOCKS], dtype=tl.float32)
        z2 = tl.zeros([NBLOCKS], dtype=tl.float32)
        z3 = tl.zeros([NBLOCKS], dtype=tl.float32)
        for t in tl.static_range(D // 64):
            offs = t * 64 + tl.arange(0, 64)
            x = tl.load(x_ptr + m * stride_x + offs).to(tl.float32)
            u = (x - tl.load(mu_ptr + offs)) * tl.load(w_ptr + offs) * tl.load(s_ptr + offs) * INV_SQRT_D
            hb = h_ptr + offs[:, None] * D + (4 * offs_b)[None, :]
            z0 += tl.sum(u[:, None] * tl.load(hb + 0), axis=0)
            z1 += tl.sum(u[:, None] * tl.load(hb + 1), axis=0)
            z2 += tl.sum(u[:, None] * tl.load(hb + 2), axis=0)
            z3 += tl.sum(u[:, None] * tl.load(hb + 3), axis=0)
        sum_sq = tl.sum(z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3, axis=0)
        rms = tl.clamp(tl.sqrt(sum_sq * (1.0 / D)), 1e-8, 65000.0)
        inv_rms = 1.0 / rms
        z0 = z0 * inv_rms
        z1 = z1 * inv_rms
        z2 = z2 * inv_rms
        z3 = z3 * inv_rms
        best_sc = tl.full([NBLOCKS], -float("inf"), dtype=tl.float32)
        best_id = tl.zeros([NBLOCKS], dtype=tl.int32)
        for c0_idx in range(0, CENTROIDS, 64):
            offs_c = c0_idx + tl.arange(0, 64)
            cb_base = cb_ptr + offs_c * 4
            c0 = tl.load(cb_base + 0)
            c1 = tl.load(cb_base + 1)
            c2 = tl.load(cb_base + 2)
            c3 = tl.load(cb_base + 3)
            n2 = tl.load(cb_n2_ptr + offs_c)
            sc = (2.0 * (z0[:, None] * c0[None, :] + z1[:, None] * c1[None, :]
                         + z2[:, None] * c2[None, :] + z3[:, None] * c3[None, :]) - n2[None, :])
            tile_max, tile_arg = tl.max(sc, axis=1, return_indices=True)
            better = tile_max > best_sc
            best_sc = tl.where(better, tile_max, best_sc)
            best_id = tl.where(better, c0_idx + tile_arg.to(tl.int32), best_id)
        tl.store(rms_ptr + m, rms.to(tl.float16))
        if BITS == 8:
            tl.store(out_ptr + m * stride_o + offs_b, best_id.to(tl.uint8))
        elif BITS == 6:
            ac, bd = tl.split(tl.reshape(best_id, [NBLOCKS // 4, 2, 2]))
            a, c = tl.split(ac)
            b, d = tl.split(bd)
            g = tl.arange(0, NBLOCKS // 4)
            ob = out_ptr + m * stride_o + g * 3
            tl.store(ob + 0, ((a | ((b & 0x03) << 6)) & 0xFF).to(tl.uint8))
            tl.store(ob + 1, (((b >> 2) | ((c & 0x0F) << 4)) & 0xFF).to(tl.uint8))
            tl.store(ob + 2, (((c >> 4) | (d << 2)) & 0xFF).to(tl.uint8))
        else:
            c0, c1 = tl.split(tl.reshape(best_id, [NBLOCKS // 2, 2]))
            g = tl.arange(0, NBLOCKS // 2)
            ob = out_ptr + m * stride_o + g * 3
            tl.store(ob + 0, (c0 & 0xFF).to(tl.uint8))
            tl.store(ob + 1, (((c0 >> 8) | ((c1 & 0x0F) << 4)) & 0xFF).to(tl.uint8))
            tl.store(ob + 2, ((c1 >> 4) & 0xFF).to(tl.uint8))


def phase_encode_rows(x: torch.Tensor, codec, which: str = "k", check: bool = False):
    """Row-invariant fused Triton encode+pack for `[M, D]` K/V rows -> `(packed uint8, rms fp16)`."""
    d = int(codec.D)
    bits = int(codec.bits)
    if not (HAVE_TRITON and x.is_cuda and _geometry(d) and bits in (8, 6, 12)):
        return None
    if check and not bool(torch.isfinite(x).all()):
        raise ValueError("non-finite values in the rows to pack")
    m = int(x.shape[0])
    if m == 0:
        return (torch.empty((0, codec.n_bytes), dtype=torch.uint8, device=x.device),
                torch.empty((0, 1), dtype=torch.float16, device=x.device))
    mu, w = (codec.mu_k, codec.w_k) if which == "k" else (codec.mu_v, codec.wo_w)
    xc = x.contiguous()
    packed = torch.empty((m, codec.n_bytes), dtype=torch.uint8, device=x.device)
    rms = torch.empty((m, 1), dtype=torch.float16, device=x.device)
    _phase_encode_rows_kernel[(m,)](
        xc, mu, w, codec.signs, codec.hadamard, codec.cb, codec.cb_n2,
        packed, rms, xc.stride(0), packed.stride(0),
        D=d, NBLOCKS=d // 4, CENTROIDS=int(codec.centroids),
        INV_SQRT_D=1.0 / math.sqrt(d), BITS=bits, num_warps=4,
    )
    return packed, rms


def phase_index_queries(q_u8: torch.Tensor, codec):
    """The indexer's queries `[Q, H, D]` (FP8 codes) in the frame the packed keys are scored in.

    A packed key decodes to `((H y) * signs / sqrt(D)) / w + mu` with `y` its raw codebook vector.
    The Walsh-Hadamard transform is symmetric, so `q . k = (H (q * signs / (sqrt(D) w))) . y + q . mu`:
    the transform moves to the query, once per query, and a key costs a codebook lookup and a dot.
    Returns `(qt [Q, H, D] fp32, bias [Q, H] fp32)`.
    """
    d = int(codec.D)
    if HAVE_TRITON and q_u8.is_cuda and _geometry(d):
        q_fp8 = q_u8.view(torch.float8_e4m3fn).contiguous()
        q_rows, h = int(q_fp8.shape[0]), int(q_fp8.shape[1])
        qt = torch.empty((q_rows, h, d), dtype=torch.float32, device=q_u8.device)
        bias = torch.empty((q_rows, h), dtype=torch.float32, device=q_u8.device)
        if q_rows > 0:
            inv_wk = 1.0 / codec.w_k.clamp_min(1e-6)
            _phase_query_kernel[(q_rows, h)](
                q_fp8, codec.signs, inv_wk, codec.mu_k, codec.hadamard, qt, bias,
                q_fp8.stride(0), q_fp8.stride(1), qt.stride(0), qt.stride(1), bias.stride(0),
                D=d, NBLOCKS=d // 4, INV_SQRT_D=1.0 / math.sqrt(d), num_warps=4,
            )
        return qt, bias
    qf = q_u8.view(torch.float8_e4m3fn).float()
    scaled = qf * (codec.signs / (math.sqrt(d) * codec.w_k.clamp_min(1e-6)))
    return (scaled @ codec.hadamard).contiguous(), (qf * codec.mu_k).sum(-1).contiguous()


def phase_mqa_fwd(q, kp, kr, vp, vr, idx, codec, scaling, rows_per_split: int = 32):
    """One query row's attention over its selected packed rows, decoded inside the kernel.

    `q` [M, H, D] bf16/fp16 (D = 256), `idx` [M, TOPK] int32 (-1 padding). Three launches, each
    with one program per query row and a fixed operation order, so a row's result is bit-identical
    whatever the batch size (this engine's self-check requires a verify block to reproduce its
    decode rows): the query in the packed frame; the selected rows split across programs, each
    keeping a running softmax state over the rows it decodes; the merge with the value gauge.
    Returns [M, H, D] in `q.dtype`, or None when not served.
    """
    m, h, d = q.shape
    topk = int(idx.shape[1])
    if not (HAVE_TRITON and q.is_cuda and d == 256) or topk < 2 * rows_per_split:
        return None
    bits = codec.bits
    if bits not in (8, 6, 12):
        return None
    splits = triton.next_power_of_2(triton.cdiv(topk, rows_per_split))
    qc = q.contiguous()
    ic = idx.contiguous()
    qt = torch.empty((m, h, d), dtype=torch.float32, device=q.device)
    bias = torch.empty((m, h), dtype=torch.float32, device=q.device)
    inv_sqrt = 1.0 / math.sqrt(d)
    inv_wk = 1.0 / codec.w_k.clamp_min(1e-6)
    inv_wv = 1.0 / codec.wo_w.clamp_min(1e-6)
    _phase_query_kernel[(m, h)](
        qc, codec.signs, inv_wk, codec.mu_k, codec.hadamard, qt, bias,
        qc.stride(0), qc.stride(1), qt.stride(0), qt.stride(1), bias.stride(0),
        D=d, NBLOCKS=d // 4, INV_SQRT_D=inv_sqrt, num_warps=4,
    )
    pm = torch.empty((m, splits, h), dtype=torch.float32, device=q.device)
    pl = torch.empty_like(pm)
    pacc = torch.empty((m, splits, h, d), dtype=torch.float32, device=q.device)
    _phase_mqa_split_kernel[(m, splits)](
        qt, bias, kp, kr, vp, vr, codec.cb, ic, pm, pl, pacc,
        qt.stride(0), qt.stride(1), kp.stride(0), vp.stride(0), ic.stride(0),
        pm.stride(0), pacc.stride(0), pacc.stride(1), float(scaling) * LOG2E,
        H=h, BLOCK_H=max(16, triton.next_power_of_2(h)), D=d, TOPK=topk, ROWS=rows_per_split,
        BLOCK_N=16, NBLOCKS=d // 4, BITS=bits, num_warps=8,
    )
    out = torch.empty_like(qc)
    _phase_combine_kernel[(m, h)](
        pm, pl, pacc, codec.hadamard, codec.signs, inv_wv, codec.mu_v, out,
        pm.stride(0), pm.stride(1), pacc.stride(0), pacc.stride(1), out.stride(0), out.stride(1),
        S=splits, D=d, INV_SQRT_D=inv_sqrt, num_warps=4,
    )
    return out


def phase_decode_rows(packed, rms, rows, head_dim, codec, which: str = "k", out=None, block_n: int = 64,
                      num_warps: int = 8):
    """Decode the packed rows `rows` into a bf16 buffer [U, head_dim], with the gauge of the keys
    (`which="k"`) or of the values (`"v"`). Returns None when not served."""
    d = int(head_dim)
    if not (HAVE_TRITON and packed.is_cuda and _geometry(d)):
        return None
    bits = codec.bits
    if bits not in (8, 6, 12):
        return None
    w, mu = (codec.w_k, codec.mu_k) if which == "k" else (codec.wo_w, codec.mu_v)
    n = int(rows.numel())
    if out is None:
        out = torch.empty((n, d), dtype=torch.bfloat16, device=packed.device)
    _decode_rows_kernel[(triton.cdiv(n, block_n),)](
        packed, rms, codec.cb, codec.hadamard, codec.signs, w, mu, rows.to(torch.int64), out,
        packed.stride(0), out.stride(0), n,
        D=d, BLOCK_N=block_n, NBLOCKS=d // 4, BITS=bits, INV_SQRT_D=1.0 / math.sqrt(d),
        num_warps=num_warps,
    )
    return out
