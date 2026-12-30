"""PhaseAttn-style packed KV for the NoPE sparse MQA op (`tools/phase_kv.py`).

CPU-only: the codec's numerics, and the op end to end on the tiny hybrid model of
`test_shared_wide_gdp_dsa_ops.py` (prompt, decode, tree verify + commit) against the FP8 build.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine.methods.ops.attn_sparse_mqa import AttnSparseMQA  # noqa: E402
from tools.phase_kv import (  # noqa: E402
    PHASE_FORMATS,
    PhaseCodec,
    gaussian_codebook,
    pack6,
    randomized_hadamard,
    row_bytes,
    unpack6,
)
import test_shared_wide_gdp_dsa_ops as T  # noqa: E402

FORMATS = sorted(PHASE_FORMATS)


def test_hadamard_is_orthogonal():
    rh = randomized_hadamard(256)
    assert torch.allclose(rh @ rh.T, torch.eye(256), atol=1e-5)


def test_pack6_roundtrip():
    idx = torch.randint(0, 64, (7, 64), dtype=torch.int64)
    packed = pack6(idx)
    assert packed.shape == (7, 48) and packed.dtype == torch.uint8
    assert torch.equal(unpack6(packed, 64), idx)


@pytest.mark.parametrize("fmt", FORMATS)
def test_codec_keeps_the_carrier_and_beats_plain_quantization(fmt):
    torch.manual_seed(0)
    n, d = 4096, 256
    codec = PhaseCodec(fmt, d)
    mu = torch.randn(d) * 2.0
    sig = torch.rand(d) * 0.5 + 0.05
    k = mu + torch.randn(n, d) * sig
    v = torch.randn(n, d) * 0.3 + 0.7
    codec.fit(k[:2048], v[:2048])
    pk, pr = codec.encode_k(k)
    assert pk.shape == (n, row_bytes(fmt, d)) and pk.dtype == torch.uint8
    assert pr.shape == (n, 1) and pr.dtype == torch.float16
    k2 = codec.decode_k(pk, pr, torch.float32)
    # error against the varying part (the carrier is stored exactly and is not what is quantized)
    rel = float((k2 - k).norm() / (k - k.mean(0)).norm())
    levels = 4 if fmt == "phase2" else 3
    lo, hi = k.min(0).values, k.max(0).values
    step = (hi - lo) / (levels - 1)
    naive = torch.round((k - lo) / step).clamp(0, levels - 1) * step + lo
    rel_naive = float((naive - k).norm() / (k - k.mean(0)).norm())
    # a 4-D Gaussian codebook at 2 / 1.5 bits per element: theory gives sqrt(2^-2R) = 0.25 / 0.35,
    # the per-token scale and the water-filling weights cost a little more
    assert rel < (0.5 if fmt == "phase2" else 0.62)
    assert rel < rel_naive * 0.8
    assert float((k2.mean(0) - k.mean(0)).norm() / k.mean(0).norm()) < 0.01   # the carrier survives
    pv, vr = codec.encode_v(v)
    v2 = codec.decode_v(pv, vr, torch.float32)
    assert float((v2 - v).norm() / (v - v.mean(0)).norm()) < (0.5 if fmt == "phase2" else 0.62)


def test_codec_requires_a_gauge_and_decode_rows_matches_decode():
    codec = PhaseCodec("phase2", 256)
    with pytest.raises((TypeError, AttributeError)):
        codec.encode_k(torch.randn(4, 256))
    torch.manual_seed(1)
    k = torch.randn(64, 256) * 0.4 + 1.0
    v = torch.randn(64, 256) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    rows = torch.tensor([3, 40, 7, 63])
    part = codec.decode_rows("k", pk, pr, rows, torch.float32)
    assert torch.equal(part, codec.decode_k(pk.index_select(0, rows), pr.index_select(0, rows), torch.float32))


def test_unknown_format_is_rejected():
    with pytest.raises(ValueError):
        AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, kv_format="q4")
    with pytest.raises(ValueError):          # not a power of two
        AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, head_dim=192, kv_format="phase2")
    with pytest.raises(ValueError):          # 6-bit codes pack four at a time
        AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, head_dim=8, kv_format="phase15")
    # NaN rows are refused, not packed
    c = PhaseCodec("phase2", 256)
    c.fit(torch.randn(8, 256), torch.randn(8, 256))
    bad = torch.randn(4, 256)
    bad[1, 3] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        c.encode_k(bad)


def test_the_gauge_travels_with_the_state(monkeypatch):
    """Review finding: the gauge lived only in the op's memory, so rows restored into another
    state (prefix cache, disk cache, spill, a side slot) were decoded under the wrong gauge. The
    gauge is a section of the state now; a copied state must decode like the original."""
    monkeypatch.setenv("NEMOCHONK_SMQA_KV", "phase2")
    model = T._build_tiny_hybrid_model("cpu")
    rt = T.Runtime(model, device="cpu", max_len=64)
    src = rt.new_state(64)
    prompt = [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4]
    rt.prompt(src, prompt, head="last")
    op = next(o for o in model.sites[1].mixer.__dict__.values() if isinstance(o, AttnSparseMQA)) \
        if hasattr(model.sites[1], "mixer") else None
    assert src["smqa.gauge.1"].shape == (4, 256)
    assert float(src["smqa.gauge.1"][1].abs().sum()) > 0            # fitted

    dst = rt.new_state(64)
    dst.restore(src.clone())
    for (name, t_src, axis), (_, t_dst, _) in zip(src.views(), dst.views()):
        t_dst[: int(src.length)].copy_(t_src[: int(src.length)])
    dst.length = src.length
    assert torch.equal(dst["smqa.gauge.1"], src["smqa.gauge.1"])

    a = rt.decode(10, src)["logits"][0].clone()
    b = rt.decode(10, dst)["logits"][0].clone()
    assert float((a.float() - b.float()).abs().max()) < 0.02


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_fused_decode_matches_the_pytorch_path(fmt):
    """The fused Triton kernel that unpacks the selected rows, against the PyTorch decode, on CUDA."""
    from tools.k_phase_mqa import phase_decode_rows
    torch.manual_seed(5)
    dev = torch.device("cuda")
    d, rows = 256, 300
    codec = PhaseCodec(fmt, d, device=dev)
    k = torch.randn(rows, d, device=dev) * 0.4 + 1.0
    v = torch.randn(rows, d, device=dev) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    pv, vr = codec.encode_v(v)
    sel = torch.arange(rows, device=dev)
    for packed, rms, want, which in ((pk, pr, codec.decode_k(pk, pr, torch.float32), "k"),
                                     (pv, vr, codec.decode_v(pv, vr, torch.float32), "v")):
        got = phase_decode_rows(packed, rms, sel, d, codec, which=which)
        assert got is not None and got.dtype == torch.bfloat16
        assert float((got.float() - want).abs().max()) < 0.02
    # a subset, in another order, padded rows at the end of the last tile
    sub = torch.tensor([299, 0, 17, 250, 3], device=dev)
    got = phase_decode_rows(pk, pr, sub, d, codec)
    assert torch.equal(got, phase_decode_rows(pk, pr, sel, d, codec)[sub])


@pytest.mark.parametrize("d,topk,n", [(128, 2048, 20000), (64, 256, 6000), (256, 512, 12000)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_packed_indexer_keys_select_what_the_reference_selects(d, topk, n):
    """The indexer's scoring kernels with packed keys (chunk and row regimes) against a PyTorch
    reference on the decoded keys: same top-k up to boundary swaps. Three geometries, because the
    packed tile is built from its four component tiles (never an interleaved dot operand)."""
    import torch.nn.functional as F
    from tools.k_dsa import dsa_select_chunk, dsa_select_rows
    torch.manual_seed(3)
    dev = torch.device("cuda")
    q, h = 32, 4
    start = n - q
    keys = F.layer_norm(torch.randn(n, d, device=dev), (d,)) * 1.2 + 0.3
    qf = torch.randn(q, h, d, device=dev) * 0.5
    w_eff = torch.rand(q, h, device=dev) + 0.2
    q_u8 = (qf / qf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) * 100).clamp(-448, 448)
    q_u8 = q_u8.to(torch.float8_e4m3fn).view(torch.uint8)
    qf8 = q_u8.view(torch.float8_e4m3fn).float()
    causal = torch.arange(n, device=dev)[None, :] <= (start + torch.arange(q, device=dev))[:, None]
    codec = PhaseCodec("phase3", d, device=dev)
    codec.fit(keys[:4096])
    pk, pr = codec.encode_k(keys)
    kd = codec.decode_k(pk, pr, torch.float32)

    def ref(kf):
        s = torch.einsum("qhn,qh->qn", F.relu(torch.einsum("qhd,nd->qhn", qf8, kf)), w_eff)
        return s.masked_fill(~causal, float("-inf"))

    def agree(a, b):
        return sum(len(set(a[i][a[i] >= 0].tolist()) & set(b[i][b[i] >= 0].tolist())) / topk for i in range(a.shape[0])) / a.shape[0]

    got = dsa_select_chunk(q_u8, w_eff, pk, pr, start, topk, phase=(pk, pr, codec))
    want = torch.topk(ref(kd), topk, dim=-1).indices.to(torch.int32)
    # a prompt chunk decodes its keys once into FP8 rows and scans those, so the scan differs from
    # a reference on the decoded keys by the FP8 step (boundary swaps); the rows are the same
    assert agree(got, want) > 0.95
    lt = n - 2
    ctl = torch.tensor([[lt + 2, lt], [lt + 2, lt]], device=dev, dtype=torch.int32)
    anc = torch.tensor([[lt, lt + 1], [lt, lt + 1]], device=dev, dtype=torch.int32)
    got = dsa_select_rows(q_u8[:2], w_eff[:2], pk, pr, ctl, anc, topk, k_bucket=n, phase=(pk, pr, codec))
    for r in (0, 1):
        a = anc[r].to(torch.long)
        sa = torch.einsum("hn,h->n", F.relu(torch.einsum("hd,nd->hn", qf8[r], kd[a])), w_eff[r])
        w = torch.topk(torch.cat([ref(kd)[r, :lt], sa]), topk).indices
        w = torch.where(w < lt, w, a[(w - lt).clamp(0, 1)]).to(torch.int32)
        assert len(set(got[r][got[r] >= 0].tolist()) & set(w.tolist())) / topk > 0.99


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_fused_attention_matches_and_is_row_invariant(fmt):
    """The split-row decode-inside-attention kernel: the same answer as decode-then-attend (up to
    the kernel's rounding), and bit-identical for a row whatever the batch it is computed in (the
    engine's self-check requires a verify block to reproduce its decode rows)."""
    from tools.k_phase_mqa import phase_decode_rows, phase_mqa_fwd
    from tools.k_sparse_mqa import sparse_mqa_fwd
    torch.manual_seed(7)
    dev = torch.device("cuda")
    d, rows, h, topk = 256, 6000, 16, 128
    codec = PhaseCodec(fmt, d, device=dev)
    k = torch.randn(rows, d, device=dev) * 0.4 + 1.0
    v = torch.randn(rows, d, device=dev) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    pv, vr = codec.encode_v(v)
    q = (torch.randn(32, h, d, device=dev) * 0.5).to(torch.bfloat16)
    idx = torch.randint(0, rows, (32, topk), device=dev, dtype=torch.int32)
    idx[:, -4:] = -1
    got = phase_mqa_fwd(q[:8], pk, pr, pv, vr, idx[:8], codec, d ** -0.5)
    assert got is not None and got.shape == (8, h, d)
    flat = idx[:8].reshape(-1).to(torch.long).clamp_min(0)
    pos = torch.arange(8 * topk, dtype=torch.int32, device=dev).reshape(8, topk)
    want = sparse_mqa_fwd(q[:8], phase_decode_rows(pk, pr, flat, d, codec),
                          phase_decode_rows(pv, vr, flat, d, codec, which="v"),
                          torch.where(idx[:8] >= 0, pos, torch.full_like(pos, -1)), scaling=d ** -0.5, fp8=False)
    assert float((got.float() - want.float()).abs().max()) < 0.01
    for m in (1, 2, 25, 32):
        batch = phase_mqa_fwd(q[:m], pk, pr, pv, vr, idx[:m], codec, d ** -0.5)
        assert torch.equal(batch[0], got[0]), f"row 0 differs at batch size {m}"


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA and Triton")
def test_fused_attention_answers_zero_for_a_row_with_nothing_selected(fmt):
    """A query row whose selected indices are all -1 has no keys to attend to: the fused kernel
    answers 0, as the reference kernel does, and never NaN (the merge of empty slices)."""
    from tools.k_phase_mqa import phase_mqa_fwd
    torch.manual_seed(11)
    dev = torch.device("cuda")
    d, rows, h, topk = 256, 4096, 16, 64
    codec = PhaseCodec(fmt, d, device=dev)
    k = torch.randn(rows, d, device=dev) * 0.4 + 1.0
    v = torch.randn(rows, d, device=dev) * 0.4
    codec.fit(k, v)
    pk, pr = codec.encode_k(k)
    pv, vr = codec.encode_v(v)
    q = (torch.randn(3, h, d, device=dev) * 0.5).to(torch.bfloat16)
    idx = torch.randint(0, rows, (3, topk), device=dev, dtype=torch.int32)
    idx[1] = -1                                    # the middle row selects nothing
    got = phase_mqa_fwd(q, pk, pr, pv, vr, idx, codec, d ** -0.5)
    assert got is not None and got.shape == (3, h, d)
    assert torch.isfinite(got.float()).all()
    assert int(got[1].float().abs().sum()) == 0
    assert int(got[0].float().abs().sum()) > 0 and int(got[2].float().abs().sum()) > 0


def test_phase_attend_gathers_exactly_the_selected_rows():
    """The index remapping of the phase paths, checked against the reference kernel on exact rows:
    a codec that returns the rows themselves must give the BF16 answer."""
    torch.manual_seed(3)
    rows, d, h, m, topk = 64, 256, 16, 5, 8
    kc = torch.randn(rows, d)
    vc = torch.randn(rows, d)
    q = torch.randn(m, h, d)
    idx = torch.full((m, topk), -1, dtype=torch.int32)
    for i in range(m):
        idx[i, :6] = torch.randint(0, rows, (6,), dtype=torch.int32)
    op = AttnSparseMQA(layer=0, qkv=None, out=None, indexer=None, heads=h, head_dim=d, kv_format="phase2")

    class Exact:
        def decode_rows(self, which, packed, rms, sel, out_dtype=torch.bfloat16, chunk=32768):
            return (kc if which == "k" else vc).index_select(0, sel).to(out_dtype)

    st = {op.k_name: kc, op.kr_name: None, op.v_name: vc, op.vr_name: None}
    from tools.k_sparse_mqa import sparse_mqa_reference
    ref = sparse_mqa_reference(q, kc.to(torch.bfloat16), vc.to(torch.bfloat16), idx, scaling=op.scaling, fp8=False)
    got_rows = op._phase_attend_rows(Exact(), q, st, idx, op.scaling)
    got_chunk = op._phase_attend_chunk(Exact(), q, st, idx, kc[-m:], vc[-m:], rows - m, op.scaling)
    assert torch.allclose(got_rows.float(), ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(got_chunk.float(), ref.float(), atol=2e-2, rtol=2e-2)


def test_a_restore_into_a_used_state_reloads_the_gauge(monkeypatch):
    """Second review round: a codec that was already cached kept its old gauge when rows and gauge
    were restored in place (the prefix cache on a used lane, a spill restore). The gauge is re-read
    on every call now, so a state restored in place decodes like the state it was restored from."""
    monkeypatch.setenv("NEMOCHONK_SMQA_KV", "phase2")
    model = T._build_tiny_hybrid_model("cpu")
    rt = T.Runtime(model, device="cpu", max_len=64)
    a, b = rt.new_state(64), rt.new_state(64)
    rt.prompt(a, [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4], head="last")      # gauge A
    rt.prompt(b, [7, 9, 13, 21, 34, 55, 89, 12, 6, 44, 23, 1], head="last")     # gauge B
    assert not torch.equal(a["smqa.gauge.1"], b["smqa.gauge.1"])
    # restore B into A in place: every section and every view, A's codec stays cached
    for (name, t_b), (_, t_a) in zip(b.sections().items(), a.sections().items()):
        t_a.copy_(t_b)
    for (_, t_b, ax), (_, t_a, _) in zip(b.views(), a.views()):
        t_a[: int(b.length)].copy_(t_b[: int(b.length)])
    a.length = b.length
    x = rt.decode(10, a)["logits"][0].clone()
    y = rt.decode(10, b)["logits"][0].clone()
    assert float((x.float() - y.float()).abs().max()) < 0.02


def _run(fmt, monkeypatch):
    if fmt is None:
        monkeypatch.delenv("NEMOCHONK_SMQA_KV", raising=False)
    else:
        monkeypatch.setenv("NEMOCHONK_SMQA_KV", fmt)
    model = T._build_tiny_hybrid_model("cpu")
    rt = T.Runtime(model, device="cpu", max_len=64)
    st = rt.new_state(64)
    prompt = [3, 17, 5, 42, 11, 29, 8, 63, 2, 19, 71, 4]
    p_logits = rt.prompt(st, prompt, head="last").clone()
    d1 = rt.decode(10, st)["logits"][0].clone()
    st.length += 1
    rb = rt.verify([20, 30, 40, 50, 60], [-1, 0, 1, 0, 3], st)
    v_logits = rb["logits"][0].clone()
    rt.commit(st, [0, 3, 4])
    st.length += 3
    d2 = rt.decode(77, st)["logits"][0].clone()
    views = {name: (tuple(t.shape), t.dtype) for (name, t, _axis) in st.views()}
    return p_logits, d1, v_logits, d2, views, st


@pytest.mark.parametrize("fmt", FORMATS)
def test_op_phase_kv_matches_fp8_within_quantization_noise(fmt, monkeypatch):
    """End to end on the tiny hybrid model. Its weights are random, so there is no redundancy to
    absorb a 2-bit KV: the logits move by a few tenths (cosine about 0.97) where FP8 moves them by
    0.04. The real model's numbers are in the measurement report, not in this test."""
    ref = _run(None, monkeypatch)
    got = _run(fmt, monkeypatch)
    for a, b, what in zip(ref[:4], got[:4], ("prompt", "decode", "verify", "decode-after-commit")):
        cos = float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))
        assert cos > 0.90, (fmt, what, cos)
    # the first prefill reads its own rows exactly, as the reference does
    assert float((ref[0].float() - got[0].float()).abs().max()) < 0.06
    views = got[4]
    assert views["smqa.k.1"] == ((64, row_bytes(fmt, 256)), torch.uint8)
    assert views["smqa.kr.1"] == ((64, 1), torch.float16)
    assert "smqa.ks.1" not in views
    st = got[5]
    # the packed rows are really filled and the gauge is fitted
    assert int(st["smqa.k.1"][:12].sum()) > 0
