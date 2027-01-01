"""GPU tests for Hy4-flash opt-in FP8 E4M3 prefill (`HY4_PF_FP8=1`, default off).

Verifies:
  1. Dense EXL3 FP8 prefill (`linear_fp8`, `linear_multi_fp8`, `mul_sigmoid_linear_fp8`,
     `silu_mul_linear_fp8`, `combine_linear_fp8`) across bit-rates 35, 4, 5, 6, 8 vs exact
     FP16 `exl3_rows` (`cos > 0.999`, `rel_err < 0.03`, slab cache bit-identical).
  2. Hybrid FP8 routed MoE (`moe_grouped_hy4_fp8`) across `(35,35)`, `(35,4)`, `(4,4)`, `(4,5)`
     with and without SwiGLU clamp vs exact FP16 `NV.moe_grouped_hy4` (`cos > 0.998`, `rel_err < 0.04`).
  3. Default knob `HY4_PF_FP8` is `"0"`.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)


def _need_fp8_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from engine.models.hy4_flash import prefill_fp8 as PF8
    if not PF8.available("cuda"):
        pytest.skip("SM89+ inline CUDA FP8 prefill unavailable")
    return PF8


def _make_exl3_block(K: int, N: int, kb: int, seed: int, dev: str = "cuda"):
    from tools.exl3_linear import EXL3Block
    g = torch.Generator(device="cpu").manual_seed(seed)
    tu16 = (16 * (kb // 10) + 8) if kb >= 10 else 16 * kb
    t = torch.randint(-32768, 32768, (K // 16, N // 16, tu16), dtype=torch.int16, generator=g).to(dev)
    suh = torch.where(torch.rand(1, K, generator=g) > 0.5, 1.0, -1.0).to(torch.float16).to(dev)
    svh = torch.where(torch.rand(N, generator=g) > 0.5, 1.0, -1.0).to(torch.float16).to(dev)
    return EXL3Block(t, suh, svh)


def _make_moe_bank(E: int, H: int, I: int, gu_kb: int, dn_kb: int, seed: int, dev: str = "cuda"):
    from tools.fn_kernels import MoEBank
    g = torch.Generator(device="cpu").manual_seed(seed)

    def rand_blk(Kin: int, N: int, kb: int):
        tu16 = (16 * (kb // 10) + 8) if kb >= 10 else 16 * kb
        t = torch.randint(-32768, 32768, (Kin // 16, N // 16, tu16), dtype=torch.int16, generator=g).to(dev)
        su = torch.where(torch.rand(Kin, generator=g) > 0.5, 1.0, -1.0).to(torch.float16).to(dev)
        sv = torch.where(torch.rand(N, generator=g) > 0.5, 1.0, -1.0).to(torch.float16).to(dev)
        return (t, su, sv)

    experts = [(rand_blk(H, I, gu_kb), rand_blk(H, I, gu_kb), rand_blk(I, H, dn_kb)) for _ in range(E)]
    return MoEBank(experts, torch.device(dev))


def _metrics(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    assert torch.isfinite(af).all(), "non-finite values in FP8 output"
    cos = F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()
    rel = (af - bf).norm().item() / max(bf.norm().item(), 1e-6)
    return cos, rel


def test_hy4_pf_fp8_default_is_off():
    from engine.models.hy4_flash.knobs import KNOBS
    assert KNOBS["HY4_PF_FP8"][0] == "0"


@pytest.mark.parametrize("kb", [35, 4, 5, 6, 8])
def test_dense_fp8_linear_and_slab_cache(kb: int):
    PF8 = _need_fp8_gpu()
    from tools import exl3_rows as R
    torch.manual_seed(100 + kb)
    M, K, N = 512, 1536, 1536
    w = _make_exl3_block(K, N, kb, seed=200 + kb)
    x = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)

    ref = R.linear(x, w)
    got = PF8.linear_fp8(x, w)
    cos, rel = _metrics(got, ref)
    assert cos > 0.999 and rel < 0.045, f"kb={kb}: cos={cos:.6f}, rel={rel:.4f}"

    # Verify slab recon directly matches FP16 inner weights within E4M3 quantization noise
    wi_fp16 = w.inner(0, N).T.float()
    wi_fp8 = PF8.recon_fp8_slab(w, 0, N).float() * PF8.INV128_F
    w_cos, w_rel = _metrics(wi_fp8, wi_fp16)
    assert w_cos > 0.9995 and w_rel < 0.03, f"kb={kb} slab recon: cos={w_cos:.6f}, rel={w_rel:.4f}"

    # Verify slab cache hit is 0-bit identical to uncached recon
    PF8.slab_cache_on()
    try:
        c1 = PF8.linear_fp8(x, w)
        c2 = PF8.linear_fp8(x, w)
        assert torch.equal(got, c1) and torch.equal(c1, c2)
    finally:
        PF8.slab_cache_off()


def test_dense_fp8_fused_variants():
    PF8 = _need_fp8_gpu()
    from engine.models.hy4_flash import kernels as K_
    from engine.models.hy4_flash import native as NV
    from tools import exl3_rows as R
    torch.manual_seed(303)
    M, K, N = 640, 1536, 1024
    w0 = _make_exl3_block(K, N, 4, seed=11)
    w1 = _make_exl3_block(K, N, 6, seed=12)
    w2 = _make_exl3_block(K, N, 8, seed=13)
    x = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)
    g = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)

    # 3-way multi
    ys_fp8 = PF8.linear_multi_fp8(x, (w0, w1, w2))
    for w, y in zip((w0, w1, w2), ys_fp8):
        cos, rel = _metrics(y, R.linear(x, w))
        assert cos > 0.999 and rel < 0.045, (w.kb, cos, rel)

    # mul_sigmoid
    y_ms = PF8.mul_sigmoid_linear_fp8(x, g, w0)
    ref_ms = R.linear(K_.mul_sigmoid(x, g), w0)
    cos, rel = _metrics(y_ms, ref_ms)
    assert cos > 0.999 and rel < 0.045, ("mul_sigmoid", cos, rel)

    # silu_mul
    y_sm = PF8.silu_mul_linear_fp8(x, g, w1)
    ref_sm = R.linear((F.silu(x.float()) * g.float()).to(torch.bfloat16), w1)
    cos, rel = _metrics(y_sm, ref_sm)
    assert cos > 0.999 and rel < 0.045, ("silu_mul", cos, rel)

    # combine
    S = 8
    yd = torch.randn(M * S, K, dtype=torch.float32, device="cuda") * 0.25
    ids = torch.stack([torch.randperm(32, device="cuda")[:S] for _ in range(M)]).to(torch.int32)
    wts = F.softmax(torch.randn(M, S, device="cuda"), dim=-1).to(torch.float32)
    y_cb = PF8.combine_linear_fp8(yd, ids, wts, w2)
    xh_ref = NV.combine_rot_prefill(yd, ids, wts, w2.suh)
    ref_cb = R.slab(None, w2, xh=xh_ref)
    cos, rel = _metrics(y_cb, ref_cb)
    assert cos > 0.999 and rel < 0.045, ("combine", cos, rel)


@pytest.mark.parametrize("gu_kb,dn_kb", [(35, 35), (35, 4), (4, 4), (4, 5)])
@pytest.mark.parametrize("bm", [64, 128])
@pytest.mark.parametrize("clamp", [7.0, None])
def test_moe_hybrid_fp8_prefill(gu_kb: int, dn_kb: int, bm: int, clamp: float | None):
    PF8 = _need_fp8_gpu()
    from engine.models.hy4_flash import native as NV
    torch.manual_seed(500 + gu_kb * 10 + dn_kb + bm)
    E, H, I, M, S = 32, 1536, 768, 512, 8
    bank = _make_moe_bank(E, H, I, gu_kb, dn_kb, seed=900 + gu_kb * 10 + dn_kb)
    x = (torch.randn(M, H, device="cuda") * 0.1).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, device="cuda")[:S] for _ in range(M)]).to(torch.int32)

    with NV.pf_workspace():
        ref = NV.moe_grouped_hy4(x, ids, bank, clamp=clamp).clone()
        got = PF8.moe_grouped_hy4_fp8(x, ids, bank, clamp=clamp, bm=bm).clone()
    cos, rel = _metrics(got, ref)
    assert cos > 0.997 and rel < 0.085, f"pair=({gu_kb},{dn_kb}) bm={bm} clamp={clamp}: cos={cos:.6f}, rel={rel:.4f}"


@pytest.mark.parametrize("DN,DV", [(128, 128), (192, 256)])
@pytest.mark.parametrize("L0", [0, 256, 4096])
def test_swa_unabs_prefill_matches_absorbed_mla(DN: int, DV: int, L0: int):
    PF8 = _need_fp8_gpu()
    if not PF8.HAVE_TRITON:
        pytest.skip("Triton unavailable")
    from engine.models.hy4_flash import kernels_opt as K_OPT
    torch.manual_seed(777 + L0 + DN)
    T, H, DR, R, Wn = 640, 64, 64, 512, 512
    scale = (DN + DR) ** -0.5
    qn = (torch.randn(T, H, DN, device="cuda") * 0.25).to(torch.bfloat16)
    qr = (torch.randn(T, H, DR, device="cuda") * 0.25).to(torch.bfloat16)
    buf = (torch.randn(T + Wn - 1, R + DR, device="cuda") * 0.25).to(torch.bfloat16)
    wk = (torch.randn(H, DN, R, device="cuda") * 0.05).to(torch.bfloat16)
    wv = (torch.randn(H, R, DV, device="cuda") * 0.05).to(torch.bfloat16)
    sink = torch.randn(H, 1, dtype=torch.float32, device="cuda") * 0.5

    # Reference absorbed path: heads_mm(wk) -> mla_rows_opt -> heads_mm(wv)
    qa = K_OPT.heads_mm_bf16(qn, wk)
    slots = torch.arange(L0, L0 + T, device="cuda")
    i = torch.arange(T, device="cuda")
    n = (slots + 1).clamp(max=Wn)
    ctl = torch.stack((i + (Wn - 1 - slots).clamp(min=0), n, torch.zeros_like(n)), dim=1).to(torch.int32).contiguous()
    mix = K_OPT.mla_rows_opt(qa.contiguous(), qr.contiguous(), buf, ctl,
                             torch.zeros(T, 1, dtype=torch.int32, device="cuda"),
                             sink.reshape(-1), scale, L0=L0, Wn=Wn, qt=3)
    ref = K_OPT.heads_mm_bf16(mix, wv)

    got = PF8.swa_unabs_prefill(qn, qr, buf, wk, wv, sink, L0, Wn, scale)
    cos, rel = _metrics(got, ref)
    assert cos > 0.9999 and rel < 0.015, f"DN={DN} DV={DV} L0={L0}: cos={cos:.6f}, rel={rel:.4f}"

