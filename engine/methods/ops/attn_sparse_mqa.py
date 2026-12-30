"""`attn.sparse_mqa`: NoPE Sparse Multi-Query Attention (`n_kv_heads=1`) with token-level `index.dsa`.

Supports FP8 per-128-group KV (`528 B/tok` for `head_dim=256`, matching target checkpoints), BF16 KV
(`fp8_kv_cache=False`, matching sequential MTP draft heads) and the PhaseAttn-style packed KV
(`kv_format="phase2"` / `"phase15"`, `tools/phase_kv.py`: `66` / `50 B/tok` for `head_dim=256`).

Declares per-layer position-indexed views:
  - `smqa.k.<layer>`, `smqa.v.<layer>`: `[ROWS, head_dim]` (`uint8` if `fp8_kv_cache` else `dtype`);
    with a phase format `[ROWS, packed_bytes]` `uint8`
  - `smqa.ks.<layer>`, `smqa.vs.<layer>`: `[ROWS, head_dim // 128]` `float32` (when `fp8_kv_cache=True`)
  - `smqa.kr.<layer>`, `smqa.vr.<layer>`: `[ROWS, 1]` `float16` (with a phase format)
  - Plus the views declared by its owned `indexer` (`IndexDSA`).
"""

from __future__ import annotations

import weakref
from collections import OrderedDict

import torch

from engine.methods.ops.base import ROWS, Op, Props, Section, StateDecl, Step, View, check_regime, composite
from engine.methods.ops.registry import register
from tools.k_sparse_mqa import (
    KV_GROUP,
    sparse_mqa_fwd,
    sparse_mqa_fwd_multi,
    write_kv_bf16_multi,
    write_kv_fp8_group128,
    write_kv_fp8_group128_multi,
)
from tools.k_phase_mqa import phase_decode_rows, phase_mqa_fwd
from tools.phase_kv import KEY_SHRINKAGE, PHASE_FORMATS, PhaseCodec, row_bytes


@register
class AttnSparseMQA(Op):
    name = "attn.sparse_mqa"
    stateful = True
    commit_on_moved_only = True

    def __init__(
        self,
        layer: int,
        qkv,
        out,
        indexer,
        heads: int = 16,
        head_dim: int = 256,
        fp8_kv_cache: bool = True,
        dtype=torch.bfloat16,
        slot_col: str = "slot",
        kv_format: str | None = None,
        kv_gain: str | None = None,
    ):
        self.layer = int(layer)
        self.qkv = qkv
        self.out = out
        self.indexer = indexer
        self.H = int(heads)
        self.D = int(head_dim)
        self.scaling = self.D**-0.5
        fmt = (kv_format or "").strip().lower() or ("fp8" if fp8_kv_cache else "bf16")
        if fmt not in ("fp8", "bf16") and fmt not in PHASE_FORMATS:
            raise ValueError(f"kv_format must be fp8, bf16 or one of {sorted(PHASE_FORMATS)}, got {fmt!r}")
        self.kv_format = fmt
        self.fp8 = fmt == "fp8"
        self.phase = fmt in PHASE_FORMATS
        self.kv_gain: str | float | None = None
        if self.phase:
            if self.D <= 0 or (self.D & (self.D - 1)) != 0:
                raise ValueError(f"a phase KV format needs a power-of-two head_dim, got {self.D}")
            if PHASE_FORMATS[fmt][3] == 6 and self.D % 16:
                raise ValueError("phase15 packs 6-bit codes four at a time: head_dim must be a multiple of 16")
            if PHASE_FORMATS[fmt][3] == 12 and self.D % 8:
                raise ValueError("phase3 packs 12-bit codes two at a time: head_dim must be a multiple of 8")
            # the key gain: off (the logits as they come), "auto" (1 / the codebook's shrinkage) or a number
            gain = (kv_gain or "").strip().lower()
            if gain in ("", "1", "off"):
                self.kv_gain = None
            elif gain == "auto":
                self.kv_gain = "auto"
            else:
                try:
                    self.kv_gain = float(gain)
                except ValueError:
                    raise ValueError(f"NEMOCHONK_SMQA_KV_GAIN must be auto, off or a number, got {gain!r}") from None
                if not 0.0 < self.kv_gain < 16.0:                    # nan, inf, zero, negatives, absurd values
                    raise ValueError(f"NEMOCHONK_SMQA_KV_GAIN must be a finite positive number below 16, "
                                     f"got {gain!r}")
            shown = (f"auto x{1.0 / KEY_SHRINKAGE[PHASE_FORMATS[fmt][0]]:.4f}" if self.kv_gain == "auto"
                     else "off" if self.kv_gain is None else f"x{self.kv_gain:.4f}")
            print(f"[smqa] layer {self.layer}: packed KV format {fmt} "
                  f"({row_bytes(fmt, self.D)} B/token/tensor), key gain {shown}", flush=True)
        self.dtype = dtype
        self.slot_col = slot_col
        self.q_size = self.H * self.D
        self.k_name = f"smqa.k.{self.layer}"
        self.v_name = f"smqa.v.{self.layer}"
        self.ks_name = f"smqa.ks.{self.layer}"
        self.vs_name = f"smqa.vs.{self.layer}"
        self.kr_name = f"smqa.kr.{self.layer}"
        self.vr_name = f"smqa.vr.{self.layer}"
        # the gauge (mu_k, w_k, mu_v, wo_w) lives in the state, so it travels with the packed rows
        # through a prefix-cache, disk or spill restore into another state
        self.g_name = f"smqa.gauge.{self.layer}"
        self._codecs: "OrderedDict[int, tuple[object, PhaseCodec]]" = OrderedDict()
        self._shared: tuple | None = None        # the Hadamard and codebook, once on the device
        self._wo: torch.Tensor | None = None
        self._wo_warned = False
        if self.indexer is not None and hasattr(self.indexer, "cls_key"):
            self.cls_key = self.indexer.cls_key

    def ctx_class(self, rows: int, cap: int) -> int:
        if self.indexer is not None and hasattr(self.indexer, "ctx_class"):
            return self.indexer.ctx_class(rows, cap)
        return 0

    def weights(self) -> dict:
        out = {}
        out.update({f"qkv.{k}": v for k, v in self.qkv.weights().items()})
        out.update({f"out.{k}": v for k, v in self.out.weights().items()})
        if self.indexer is not None:
            out.update({f"indexer.{k}": v for k, v in self.indexer.weights().items()})
        return out

    def state(self, cap: int) -> StateDecl:
        sections: tuple = ()
        if self.phase:
            nb = row_bytes(self.kv_format, self.D)
            views = [
                View(self.k_name, (ROWS, nb), torch.uint8),
                View(self.v_name, (ROWS, nb), torch.uint8),
                View(self.kr_name, (ROWS, 1), torch.float16),
                View(self.vr_name, (ROWS, 1), torch.float16),
            ]
            sections = (Section(self.g_name, (4, self.D), torch.float32),)
        else:
            dt = torch.uint8 if self.fp8 else self.dtype
            views = [
                View(self.k_name, (ROWS, self.D), dt),
                View(self.v_name, (ROWS, self.D), dt),
            ]
            if self.fp8:
                g = self.D // KV_GROUP
                views.append(View(self.ks_name, (ROWS, g), torch.float32))
                views.append(View(self.vs_name, (ROWS, g), torch.float32))
        if self.indexer is not None:
            idx_decl = self.indexer.state(cap)
            views.extend(idx_decl.views)
            sections = sections + idx_decl.sections
        return StateDecl(sections=sections, views=tuple(views))

    def columns(self) -> tuple:
        cols = [self.slot_col, "ctl", "anc"]
        if self.indexer is not None:
            for c in self.indexer.columns():
                if c not in cols:
                    cols.append(c)
        return tuple(cols)

    def commit_step(self) -> Step:
        k_name, v_name = self.k_name, self.v_name
        ks_name, vs_name = self.ks_name, self.vs_name
        kr_name, vr_name = self.kr_name, self.vr_name
        fp8, phase = self.fp8, self.phase
        idx_commit = self.indexer.commit_step() if self.indexer is not None else None

        def run(cctx):
            if idx_commit is not None:
                idx_commit(cctx)
            if not cctx.moved:
                return
            st, d = cctx.state, cctx.d
            src, dst = d["src"], d["dst"]
            st[k_name].index_copy_(0, dst, st[k_name].index_select(0, src))
            st[v_name].index_copy_(0, dst, st[v_name].index_select(0, src))
            if fp8:
                st[ks_name].index_copy_(0, dst, st[ks_name].index_select(0, src))
                st[vs_name].index_copy_(0, dst, st[vs_name].index_select(0, src))
            elif phase:
                st[kr_name].index_copy_(0, dst, st[kr_name].index_select(0, src))
                st[vr_name].index_copy_(0, dst, st[vr_name].index_select(0, src))

        return Step(
            self.name,
            f"{self.name}.commit",
            run,
            Props(True, "R", True),
            launches=("smqa.commit",),
            stateful=True,
            lanes="each",
            scalars={"layer": self.layer, "fp8_kv_cache": fp8, "kv_format": self.kv_format},
        )

    # ------------------------------------------------------------------ the phase format
    def _codec_for(self, st, device, eager: bool) -> PhaseCodec:
        """The codec of a sequence state. Its gauge lives in the state's gauge section and is
        re-read on every call, hit or miss: rows restored in place into a state that already has a
        codec (the prefix cache on a used lane, a spill restore) must decode with the gauge they
        were packed with, not with the one this codec happened to hold.

        The read is a device-to-device copy, so it is safe inside a CUDA graph capture; only the
        eager prefill reads the section on the host, to tell a restored state from a fresh one. A
        weak reference keeps a finished state collectable; the table is bounded as well."""
        key = id(st)
        hit = self._codecs.get(key)
        if hit is not None and hit[0]() is st:
            codec = hit[1]
            self._codecs.move_to_end(key)
        else:
            if self._shared is None:
                proto = PhaseCodec(self.kv_format, self.D, device=device)
                self._shared = (proto.rh, proto.cb, proto.cb_n2, proto.hadamard, proto.signs)
                codec = proto
            else:
                codec = PhaseCodec(self.kv_format, self.D, device=device, shared=self._shared)
            try:
                ref = weakref.ref(st)
            except TypeError:
                ref = (lambda s=st: s)          # not weak-referenceable: kept, bounded by the table
            self._codecs[key] = (ref, codec)
            while len(self._codecs) > 32:
                self._codecs.popitem(last=False)
        g = st[self.g_name]
        codec.load_gauge(g)
        if eager and not bool(g[1].abs().sum() > 0):
            codec.reset()                       # a fresh state: the caller fits it
        return codec

    def _wo_norms(self, device) -> torch.Tensor:
        """Static ||W_O[:, c]|| column norms of the output projection, averaged over heads ([D]).
        Read once per op; a live edit of the output projection after that is not picked up."""
        if self._wo is None:
            w = next(iter(self.out.weights().values()))
            try:
                if hasattr(w, "dequant"):
                    w = w.dequant()
                w = w.detach().float().cpu()
                if w.dim() == 2 and w.shape[1] == self.H * self.D:
                    self._wo = w.view(w.shape[0], self.H, self.D).pow(2).sum(dim=0).sqrt().mean(dim=0).clamp_min(1e-4)
            except Exception:  # noqa: BLE001 - an unreadable weight only costs the equalization
                self._wo = None
            if self._wo is None:
                self._wo = torch.ones(self.D)
                if not self._wo_warned:
                    self._wo_warned = True
                    print(f"[smqa] layer {self.layer}: no readable output projection of shape "
                          f"[*, {self.H * self.D}]; the value equalization is skipped", flush=True)
        return self._wo.to(device)

    def _key_gain(self, codec: PhaseCodec) -> float:
        """The factor the key side of the logits is multiplied by (1.0 when the knob is off)."""
        if self.kv_gain is None:
            return 1.0
        return codec.key_gain if self.kv_gain == "auto" else float(self.kv_gain)

    def _phase_attend_rows(self, codec: PhaseCodec, q, st, idx, scaling: float):
        """Decode/verify: every query reads its own top-k rows (fixed shapes, no unique). The rows
        are decoded inside the attention by the split-row kernel when it serves this geometry (its
        result is bit-identical for a row at any batch size, which the self-check requires);
        otherwise they are unpacked (fused Triton kernel, else PyTorch) and the ordinary kernel
        attends over the unpacked rows."""
        # every row a decode step reads is a packed row, so the gain applies to all of them
        scaling = scaling * self._key_gain(codec)
        fused = phase_mqa_fwd(q, st[self.k_name], st[self.kr_name], st[self.v_name], st[self.vr_name],
                              idx, codec, scaling)
        if fused is not None:
            return fused
        M, topk = idx.shape
        flat = idx.reshape(-1).to(torch.long).clamp_min(0)
        kd = phase_decode_rows(st[self.k_name], st[self.kr_name], flat, self.D, codec)
        if kd is None:
            kd = codec.decode_rows("k", st[self.k_name], st[self.kr_name], flat)
        vd = phase_decode_rows(st[self.v_name], st[self.vr_name], flat, self.D, codec, which="v")
        if vd is None:
            vd = codec.decode_rows("v", st[self.v_name], st[self.vr_name], flat)
        pos = torch.arange(M * topk, dtype=torch.int32, device=idx.device).reshape(M, topk)
        idx_r = torch.where(idx >= 0, pos, torch.full_like(pos, -1))
        return sparse_mqa_fwd(q, kd, vd, idx_r, scaling=scaling, fp8=False)

    def _phase_attend_chunk(self, codec: PhaseCodec, q, st, idx, k_cur, v_cur, start: int, scaling: float):
        """Prefill chunk: the chunk's own rows are read exactly (as the reference does for its first
        prefill), earlier rows are decoded once from the packed cache and the indices remapped."""
        valid = idx >= 0
        earlier = valid & (idx < start)
        sel = torch.unique(idx[earlier].to(torch.long))
        u = int(sel.numel())
        if u:
            kd = phase_decode_rows(st[self.k_name], st[self.kr_name], sel, self.D, codec)
            if kd is None:
                kd = codec.decode_rows("k", st[self.k_name], st[self.kr_name], sel)
            vd = phase_decode_rows(st[self.v_name], st[self.vr_name], sel, self.D, codec, which="v")
            if vd is None:
                vd = codec.decode_rows("v", st[self.v_name], st[self.vr_name], sel)
            # The gain belongs to the packed rows only, and to what the codebook shrank: the
            # deviation from the gauge's mean. The decoder adds the mean back unscaled, so scaling
            # the whole row would lift every packed row by (g - 1) q.mu over the chunk's own exact
            # rows. (A decode step reads packed rows only; there that offset is one constant per
            # query and the softmax does not see it.)
            g = self._key_gain(codec)
            if g != 1.0:
                kd = (kd + (g - 1.0) * (kd - codec.mu_k)).to(kd.dtype)
            kd = torch.cat([kd, k_cur.to(kd.dtype)], dim=0)
            vd = torch.cat([vd, v_cur.to(vd.dtype)], dim=0)
        else:
            kd, vd = k_cur, v_cur
        lut = torch.full((max(start, 1),), -1, dtype=torch.int32, device=idx.device)
        if u:
            lut[sel] = torch.arange(u, dtype=torch.int32, device=idx.device)
        safe = idx.clamp(min=0, max=max(start, 1) - 1)
        mapped = torch.where(earlier, lut[safe], idx - start + u)
        idx_r = torch.where(valid, mapped, torch.full_like(idx, -1))
        return sparse_mqa_fwd(q, kd, vd, idx_r, scaling=scaling, fp8=False)

    def bind(self, regime: str, device=None, rows: int | None = None) -> list[Step]:
        check_regime(regime)
        if self.phase and device is not None and self._shared is None:
            proto = PhaseCodec(self.kv_format, self.D, device=device)
            self._shared = (proto.rh, proto.cb, proto.cb_n2, proto.hadamard, proto.signs)
        qkv_s = self.qkv.bind(regime, device, rows)[0]
        idx_s = self.indexer.bind(regime, device, rows)[0] if self.indexer is not None else None
        out_s = self.out.bind(regime, device, rows)[0]

        H, D, q_size = self.H, self.D, self.q_size
        scaling, fp8 = self.scaling, self.fp8
        k_name, v_name, ks_name, vs_name = self.k_name, self.v_name, self.ks_name, self.vs_name
        slot_col = self.slot_col
        is_chunk = regime == "chunk"

        def phase_core(ctx, qkv, topk_idx):
            M_tot = qkv.shape[0]
            outs = torch.empty((M_tot, q_size), dtype=qkv.dtype, device=qkv.device)
            for part in ctx.parts:
                sl = part.sl
                qkv_p = qkv[sl]
                q = qkv_p[:, :q_size].view(part.M, H, D)
                k = qkv_p[:, q_size : q_size + D]
                v = qkv_p[:, q_size + D : q_size + 2 * D]
                st = part.state
                slots = (
                    torch.arange(part.start, part.start + part.M, dtype=torch.long, device=qkv.device)
                    if is_chunk
                    else part.d[slot_col].to(torch.long)
                )
                codec = self._codec_for(st, qkv.device, eager=is_chunk)
                if is_chunk and part.start == 0:
                    # a new sequence in this state: fit its own gauge
                    st[self.g_name].zero_()
                    codec.reset()
                if not codec.fitted:
                    codec.fit(k, v, self._wo_norms(qkv.device))
                    codec.store_gauge(st[self.g_name])
                pk, pr = codec.encode_k(k, check=is_chunk)
                pv, vr = codec.encode_v(v, check=is_chunk)
                st[k_name].index_copy_(0, slots, pk)
                st[v_name].index_copy_(0, slots, pv)
                st[self.kr_name].index_copy_(0, slots, pr)
                st[self.vr_name].index_copy_(0, slots, vr)
                idx = topk_idx[sl]
                if is_chunk:
                    o = self._phase_attend_chunk(codec, q, st, idx, k, v, int(part.start), scaling)
                    # the gauge is a recurrent section: a windowed prefill snapshots it per chunk
                    snap = getattr(ctx, "snap", None)
                    if snap is not None:
                        snap(part, (self.g_name,), st)
                else:
                    o = self._phase_attend_rows(codec, q, st, idx, scaling)
                outs[sl] = o.reshape(part.M, q_size)
            return outs

        def core_fn(ctx, qkv, topk_idx):
            if self.phase:
                return phase_core(ctx, qkv, topk_idx)
            M_tot = qkv.shape[0]
            parts = ctx.parts
            if not is_chunk and 1 < len(parts) <= 8:
                m0 = parts[0].M
                if all(p.M == m0 for p in parts):
                    q_all = qkv[:, :q_size].view(M_tot, H, D)
                    k_all = qkv[:, q_size : q_size + D]
                    v_all = qkv[:, q_size + D : q_size + 2 * D]
                    kcs = [p.state[k_name] for p in parts]
                    vcs = [p.state[v_name] for p in parts]
                    sls = [p.d[slot_col] for p in parts]
                    if fp8:
                        kscs = [p.state[ks_name] for p in parts]
                        vscs = [p.state[vs_name] for p in parts]
                        wrote = write_kv_fp8_group128_multi(k_all, v_all, kcs, vcs, kscs, vscs, sls)
                        if wrote:
                            o_all = sparse_mqa_fwd_multi(
                                q_all, kcs, vcs, topk_idx,
                                scaling=scaling, fp8=True, ks_caches=kscs, vs_caches=vscs,
                            )
                            if o_all is not None:
                                return o_all.reshape(M_tot, q_size)
                    else:
                        wrote = write_kv_bf16_multi(k_all, v_all, kcs, vcs, sls)
                        if wrote:
                            o_all = sparse_mqa_fwd_multi(
                                q_all, kcs, vcs, topk_idx, scaling=scaling, fp8=False,
                            )
                            if o_all is not None:
                                return o_all.reshape(M_tot, q_size)
            outs = torch.empty((M_tot, q_size), dtype=qkv.dtype, device=qkv.device)
            for part in parts:
                sl = part.sl
                qkv_p = qkv[sl]
                q = qkv_p[:, :q_size].view(part.M, H, D)
                k = qkv_p[:, q_size : q_size + D]
                v = qkv_p[:, q_size + D : q_size + 2 * D]
                st = part.state
                slots = (
                    torch.arange(part.start, part.start + part.M, dtype=torch.long, device=qkv.device)
                    if is_chunk
                    else part.d[slot_col]
                )
                if fp8:
                    write_kv_fp8_group128(k, v, st[k_name], st[v_name], st[ks_name], st[vs_name], slots)
                    o = sparse_mqa_fwd(
                        q,
                        st[k_name],
                        st[v_name],
                        topk_idx[sl],
                        scaling=scaling,
                        fp8=True,
                        ks_cache=st[ks_name],
                        vs_cache=st[vs_name],
                    )
                else:
                    idx_l = slots.to(torch.long)
                    st[k_name].index_copy_(0, idx_l, k.to(st[k_name].dtype))
                    st[v_name].index_copy_(0, idx_l, v.to(st[v_name].dtype))
                    o = sparse_mqa_fwd(
                        q,
                        st[k_name],
                        st[v_name],
                        topk_idx[sl],
                        scaling=scaling,
                        fp8=False,
                    )
                outs[sl] = o.reshape(part.M, q_size)
            return outs

        core_s = Step(
            self.name,
            f"{self.name}.core/{regime}",
            core_fn,
            Props(True, "R", True),
            launches=("k_sparse_mqa.sparse_mqa_fwd",),
            stateful=True,
            lanes="each",
        )

        def run(ctx, x):
            qkv = qkv_s(ctx, x)
            topk_idx = idx_s(ctx, x)
            o = core_s(ctx, qkv, topk_idx)
            return out_s(ctx, o)

        return [
            composite(
                self.name,
                f"{self.name}/{regime}",
                run,
                (qkv_s, idx_s, core_s, out_s),
                scalars={"layer": self.layer, "heads": H, "head_dim": D, "fp8_kv_cache": fp8,
                         "kv_format": self.kv_format},
                stateful=True,
            )
        ]


__all__ = ["AttnSparseMQA"]
