"""Host-side FITQ 2.0 manifest/codec tests against Morrowmake's official conformance vectors."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from engine.models.qwen4_moe import fitq_loader as F

_FIX = Path(__file__).parent / "fixtures" / "fitq2_vectors"
_EXPECTED = json.loads((_FIX / "EXPECTED.json").read_text(encoding="utf-8"))


def _f32(vals):
    return np.asarray(vals, dtype=np.float32)


def _same_bits(a, b) -> bool:
    a, b = _f32(a), _f32(b)
    return a.shape == b.shape and bool(np.all((a.view("<u4") == b.view("<u4")) | (np.isnan(a) & np.isnan(b))))


def _rowwise_ok(a, ref) -> bool:
    a = np.asarray(a, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if a.shape != r.shape or a.ndim == 0:
        return False
    a, r = a.reshape(-1, a.shape[-1]), r.reshape(-1, r.shape[-1])
    if not (np.isfinite(a).all() and np.isfinite(r).all()):
        return False
    d = np.abs(a - r).max(axis=1, initial=0.0)
    m = np.abs(r).max(axis=1, initial=0.0)
    if m.size and (d[m == 0] > 0).any():
        return False
    nz = m > 0
    return bool(not nz.any() or (d[nz] / (2.0 ** -22 * m[nz])).max() <= 1.0)


def test_fitq2_codec_matches_official_single_vectors():
    base = str(_FIX / "single")
    pack = F.Fitq2Pack(base)
    try:
        assert pack.version == 2
        want = _EXPECTED["files"]["single"]["tensors"]
        assert set(want) == set(pack.records)
        checked = 0
        for name in sorted(want):
            e = want[name]
            rec = pack.records[name]
            kind = rec["kind"]
            if kind == "signs":
                bits = pack.sign_bits(name)
                assert bits[:16].tolist() == e["first16_neg"], name
                sv = pack.sign_vector(name, int(e["n"]), "cpu")
                assert sv is not None and sv.shape == (int(e["n"]),), name
                checked += 1
            elif kind == "exact":
                t = F.decode_exact(pack, name, "cpu")
                assert list(t.shape) == e["shape"], name
                raw = t.cpu().contiguous().view(torch.uint8).numpy().tobytes()
                assert hashlib.sha256(raw).hexdigest() == e["raw_sha256"], name
                checked += 1
            elif kind in ("packed", "plain8"):
                got = F.decode_matrix_group(pack, [(name, rec)], "cpu", torch.float32)[0].numpy()
                shape = tuple(int(x) for x in rec["shape"])
                assert got.shape == shape, name
                assert _rowwise_ok(got, np.frombuffer(base64.b64decode(e["orig_f32_b64"]), dtype="<f4").reshape(shape)), name
                checked += 1
            elif kind == "int8row":
                rows, d = [int(x) for x in rec["shape"]]
                u8 = torch.from_numpy(pack.part_numpy(name, "u8", "u1", count=rows * d).reshape(rows, d).copy())
                sc = torch.from_numpy(pack.part_numpy(name, "scale", "<f2", count=rows).copy())
                table = F.FitqInt8RowTable(u8, sc)
                got = table.fetch_device(torch.arange(rows), torch.float32).reshape(rows, d).numpy()
                assert _same_bits(got.reshape(-1)[:16], e["first16"]), name
                checked += 1
            # packedrow table fixtures are decoded by the converter on the serving host;
            # Tandem's FITQ2 path is validated on packed/plain8/exact/int8row.
        assert checked >= 20
    finally:
        pack.close()


def test_fitq2_sharded_vectors_match_single_layout():
    single = F.Fitq2Pack(str(_FIX / "single"))
    sharded = F.Fitq2Pack(str(_FIX / "sharded"))
    try:
        for name, rec in single.records.items():
            if rec["kind"] not in ("packed", "plain8"):
                continue
            a = F.decode_matrix_group(single, [(name, rec)], "cpu", torch.float32)[0]
            b = F.decode_matrix_group(sharded, [(name, sharded.records[name])], "cpu", torch.float32)[0]
            assert torch.equal(a, b), name
    finally:
        single.close()
        sharded.close()


def test_fitq2_exact_bf16_ple_table_and_mtp_expert_parsing(tmp_path):
    from safetensors.torch import save_file
    from engine.models.qwen4_moe.ple import ShardedSafetensorsNGramTable

    s0 = torch.randn(4, 8, dtype=torch.bfloat16)
    s1 = torch.randn(4, 8, dtype=torch.bfloat16)
    shard_name = "model-00001-of-00001.safetensors"
    k0 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    k1 = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
    save_file({k0: s0, k1: s1}, str(tmp_path / shard_name))
    manifest = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {"shards": [{"file": shard_name}]},
        "tensors": {
            k0: {"kind": "exact", "dtype": "BF16", "shape": [4, 8], "shard": 0, "parts": {"data": k0}},
            k1: {"kind": "exact", "dtype": "BF16", "shape": [4, 8], "shard": 0, "parts": {"data": k1}},
        },
    }
    (tmp_path / "fitq_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    pack = F.Fitq2Pack(str(tmp_path))
    try:
        tbl = F._load_ple_table(pack, 1, "cpu")
        try:
            assert isinstance(tbl, ShardedSafetensorsNGramTable)
            got = tbl.fetch(torch.tensor([[0, 5], [3, 7]], dtype=torch.long), "cpu", torch.bfloat16)
            expected = torch.cat([s0, s1], dim=0)[torch.tensor([[0, 5], [3, 7]])].flatten(-2)
            assert torch.equal(got, expected)
        finally:
            tbl.close()
    finally:
        pack.close()

    assert F._expert_part_for_prefix("mtp.layers.0.mlp.experts.17.gate_up", "mtp.layers.0.mlp.experts.") == (17, "gate_up")
    assert F._expert_part_for_prefix("mtp.layers.0.mlp.experts.3.down.weight", "mtp.layers.0.mlp.experts.") == (3, "down")
    assert F._expert_part_for_prefix("mtp.fc_hidden.weight", "mtp.layers.0.mlp.experts.") is None


def test_pr195_review_guards():
    import tempfile
    from safetensors.torch import save_file
    from engine.models.qwen4_moe import describe as D
    from engine.models.qwen4_moe import mtp_head as M
    import inspect

    with tempfile.TemporaryDirectory() as td:
        tmp_path = Path(td)
        # 1. Shard path traversal / absolute path / escaping symlink must be refused.
        outside = tmp_path.parent / f"{tmp_path.name}_escape.safetensors"
        save_file({"x": torch.zeros(2, dtype=torch.bfloat16)}, str(outside))
        try:
            for bad in ("../" + outside.name, str(outside)):
                man = {
                    "format": "FITQ",
                    "version": 2,
                    "tile_order": "input_major",
                    "meta": {"shards": [{"file": bad}]},
                    "tensors": {"x": {"kind": "exact", "dtype": "BF16", "shape": [2], "shard": 0, "parts": {"data": "x"}}},
                }
                (tmp_path / "fitq_manifest.json").write_text(json.dumps(man), encoding="utf-8")
                try:
                    F.Fitq2Pack(str(tmp_path))
                except F.FitqFormatError as e:
                    assert "escapes model folder" in str(e), str(e)
                else:
                    raise AssertionError(f"expected refusal for {bad!r}")

            # 2. _vision_hook returns no-ops on FITQ folders without touching vision_config.
            man = {
                "format": "FITQ",
                "version": 2,
                "tile_order": "input_major",
                "meta": {"shards": [{"file": "model.safetensors"}]},
                "tensors": {
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": {
                        "kind": "exact", "dtype": "BF16", "shape": [2, 4], "shard": 0, "parts": {"data": "p"},
                    },
                },
            }
            (tmp_path / "fitq_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            tower_of, config_of = D._vision_hook(str(tmp_path), None, "cpu")
            assert tower_of(object()) is None and config_of(str(tmp_path)) is None

            # 3. Host-mapped exact PLE manifest disables CUDA graphs before self_check.
            assert D._fitq_has_host_ple(str(tmp_path)) is True
            man["tensors"]["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"]["kind"] = "int8row"
            (tmp_path / "fitq_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            assert D._fitq_has_host_ple(str(tmp_path)) is False
        finally:
            if outside.exists():
                outside.unlink()

    # 4. MTP NVFP4/MXFP8 branches use tools.k_sm121_mma decode/prefill (never nonexistent tools.k_mxfp8_moe).
    src = inspect.getsource(M.Qwen4MTPHead._moe_step)
    assert "k_mxfp8_moe" not in src
    assert "tools.k_sm121_mma" in src and "mxfp8_moe_sm121_decode" in src and "mxfp8_moe_sm121_prefill" in src
    assert "nvfp4_moe_sm121_decode" in src and "nvfp4_moe_sm121_prefill" in src
    # 5. FITQ 1.0 exact PLE table honors target device instead of hard-coding "cpu".
    ple_src = inspect.getsource(F._load_ple_table)
    assert 'decode_exact(pack, n, "cpu")' not in ple_src
    assert "decode_exact(pack, n, device)" in ple_src


def test_fitq2_symlinks_and_bounds_hardening():
    import os
    import tempfile
    from safetensors.torch import save_file

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        # Escaping symlink outside a normal folder must be refused.
        outside = base / "outside.safetensors"
        save_file({"x": torch.zeros(2, dtype=torch.bfloat16)}, str(outside))
        model_dir = base / "local_model"
        model_dir.mkdir()
        link = model_dir / "model.safetensors"
        os.symlink(str(outside), str(link))
        man = {
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {"shards": [{"file": "model.safetensors"}]},
            "tensors": {"x": {"kind": "exact", "dtype": "BF16", "shape": [2], "shard": 0, "parts": {"data": "x"}}},
        }
        (model_dir / "fitq_manifest.json").write_text(json.dumps(man), encoding="utf-8")
        try:
            F.Fitq2Pack(str(model_dir))
        except F.FitqFormatError as e:
            assert "escapes model folder" in str(e), str(e)
        else:
            raise AssertionError("expected refusal for escaping symlink")

        # Standard Hugging Face hub cache snapshot symlink (snapshots/<rev>/file -> ../../blobs/<sha>) is accepted.
        blobs = base / "hub_repo" / "blobs"
        snap = base / "hub_repo" / "snapshots" / "deadbeef"
        blobs.mkdir(parents=True)
        snap.mkdir(parents=True)
        blob = blobs / "abc123"
        save_file({"x": torch.tensor([1.5, -2.0], dtype=torch.bfloat16)}, str(blob))
        os.symlink(os.path.join("..", "..", "blobs", "abc123"), str(snap / "model.safetensors"))
        (snap / "fitq_manifest.json").write_text(json.dumps(man), encoding="utf-8")
        pack = F.Fitq2Pack(str(snap))
        try:
            got = F.decode_exact(pack, "x", "cpu")
            assert torch.equal(got, torch.tensor([1.5, -2.0], dtype=torch.bfloat16))
        finally:
            pack.close()

        # Invalid shard index in PLE table and duplicate/OOB expert IDs must raise FitqFormatError.
        good_dir = base / "bounds_model"
        good_dir.mkdir()
        save_file({"p": torch.zeros((2, 4), dtype=torch.bfloat16)}, str(good_dir / "model.safetensors"))
        bad_ple_man = {
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {"shards": [{"file": "model.safetensors"}]},
            "tensors": {
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": {
                    "kind": "exact", "dtype": "BF16", "shape": [2, 4], "shard": -1, "parts": {"data": "p"},
                },
            },
        }
        (good_dir / "fitq_manifest.json").write_text(json.dumps(bad_ple_man), encoding="utf-8")
        pack = F.Fitq2Pack(str(good_dir))
        try:
            try:
                F._load_ple_table(pack, 1, "cpu")
            except F.FitqFormatError as e:
                assert "invalid shard index" in str(e), str(e)
            else:
                raise AssertionError("expected FitqFormatError for shard=-1")

            dup_groups = {
                ("down", "exact", None, (2, 2), 0.0, 1, 1): [
                    (0, "e0a", {"kind": "exact", "shape": [2, 2]}),
                    (0, "e0b", {"kind": "exact", "shape": [2, 2]}),
                ],
            }
            try:
                F._decode_expert_groups(pack, dup_groups, 2, "layer 0", "cpu")
            except F.FitqFormatError as e:
                assert "duplicate expert id" in str(e), str(e)
            else:
                raise AssertionError("expected FitqFormatError for duplicate expert id")

            oob_groups = {
                ("down", "exact", None, (2, 2), 0.0, 1, 1): [
                    (0, "e0", {"kind": "exact", "shape": [2, 2]}),
                    (5, "e5", {"kind": "exact", "shape": [2, 2]}),
                ],
            }
            try:
                F._decode_expert_groups(pack, oob_groups, 2, "layer 0", "cpu")
            except F.FitqFormatError as e:
                assert "out of range" in str(e), str(e)
            else:
                raise AssertionError("expected FitqFormatError for OOB expert id")
        finally:
            pack.close()

    # Non-power-of-two FWHT block raises FitqFormatError; unrotate applies sign_in even when rot_in == 1.
    try:
        F._fwht(torch.zeros(2, 6), 6)
    except F.FitqFormatError:
        pass
    else:
        raise AssertionError("expected FitqFormatError for non-power-of-two FWHT block")
    w = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    s_in = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    assert torch.equal(F.unrotate(w, s_in, 1, None, 1), w * s_in)


def test_fitq2_end_to_end_load_describe_and_mtp_forward():
    import os
    import tempfile
    from safetensors.torch import save_file
    from engine.methods.passes.runtime import Runtime
    from engine.models.qwen4_moe import describe as D
    from engine.models.qwen4_moe import mtp_head as MTP
    from engine.models.qwen4_moe import names as N
    from engine.models.qwen4_moe.config import config_from_dict
    from tests.test_qwen4_moe import _make_tiny_state_dict, _tiny_raw_config

    raw_cfg = _tiny_raw_config(num_layers=4, ple_layer_ids=[2])
    cfg = config_from_dict(raw_cfg)
    sd = _make_tiny_state_dict(cfg, seed=19, dtype=torch.bfloat16, fmt="bf16", include_mtp=True)

    st_tensors: dict[str, torch.Tensor] = {}
    manifest_tensors: dict[str, dict] = {}
    dtype_tags = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.int64: "I64",
    }

    for k, v in sd.items():
        if k.endswith(".mlp.experts.gate_up_proj") or k.endswith(".mlp.experts.down_proj"):
            is_gu = k.endswith(".gate_up_proj")
            base_p = k[:-len("gate_up_proj")] if is_gu else k[:-len("down_proj")]
            leaf = "gate_up" if is_gu else "down"
            for e in range(cfg.num_experts):
                ek = f"{base_p}{e}.{leaf}"
                ev = v[e].contiguous()
                st_tensors[ek] = ev
                manifest_tensors[ek] = {
                    "kind": "exact",
                    "dtype": dtype_tags[ev.dtype],
                    "shape": list(ev.shape),
                    "shard": 0,
                    "parts": {"data": ek},
                }
            continue
        if k.endswith(".ple.ple_embedding.ngram_embedding.weight"):
            half = v.shape[0] // 2
            base_p = k[:-len("weight")]
            for si, part_t in enumerate((v[:half].contiguous(), v[half:].contiguous())):
                sk = f"{base_p}shard_{si}.weight"
                st_tensors[sk] = part_t
                manifest_tensors[sk] = {
                    "kind": "exact",
                    "dtype": dtype_tags[part_t.dtype],
                    "shape": list(part_t.shape),
                    "shard": 0,
                    "parts": {"data": sk},
                }
            continue
        cv = v.contiguous()
        st_tensors[k] = cv
        manifest_tensors[k] = {
            "kind": "exact",
            "dtype": dtype_tags[cv.dtype],
            "shape": list(cv.shape),
            "shard": 0,
            "parts": {"data": k},
        }

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
        save_file(st_tensors, str(root / "model.safetensors"))
        manifest = {
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {"shards": [{"file": "model.safetensors"}]},
            "tensors": manifest_tensors,
        }
        (root / "fitq_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        prev_fmt = os.environ.get("TANDEM_ENGINE_QWEN4_EXPERTS_FMT")
        try:
            os.environ["TANDEM_ENGINE_QWEN4_EXPERTS_FMT"] = "bf16"
            loaded_cfg, loaded, timing = N.load(str(root), device="cpu", log=None)
            try:
                assert loaded.has_vision is False
                assert "fitq2" in loaded.notes and "ple-bf16-warm" in loaded.notes, loaded.notes
                assert 0 in loaded.mtp_experts and timing["notes"] == loaded.notes

                ref_loaded = N.host_loaded(cfg, sd, dtype=torch.bfloat16, experts_fmt="bf16")
                prompt = [5, 11, 23, 7, 19, 31]

                rt_fitq = Runtime(D.describe(loaded_cfg, loaded, device="cpu", max_len=64, dtype=torch.bfloat16), "cpu", 64)
                rt_ref = Runtime(D.describe(cfg, ref_loaded, device="cpu", max_len=64, dtype=torch.bfloat16), "cpu", 64)
                st_f = rt_fitq.new_state(64)
                st_r = rt_ref.new_state(64)
                lg_f = rt_fitq.prompt(st_f, prompt)
                lg_r = rt_ref.prompt(st_r, prompt)
                assert torch.isfinite(lg_f).all()
                assert torch.equal(lg_f, lg_r), (lg_f - lg_r).abs().max().item()

                # Exercise MTP layer-0 forward on the FITQ-loaded checkpoint.
                head = MTP.Qwen4MTPHead(None, loaded_cfg, loaded, depth=1, max_len=64)
                hc = torch.randn((2, loaded_cfg.hc_hidden_size), dtype=torch.bfloat16)
                mtp_lg, next_hc = head.forward_step(torch.tensor([11, 23], dtype=torch.long), hc, 0, write=True)
                assert mtp_lg.shape == (2, loaded_cfg.vocab_size) and torch.isfinite(mtp_lg).all()
                assert next_hc.shape == hc.shape and torch.isfinite(next_hc).all()
            finally:
                for tbl in loaded.ple_tables.values():
                    tbl.close()
        finally:
            if prev_fmt is None:
                os.environ.pop("TANDEM_ENGINE_QWEN4_EXPERTS_FMT", None)
            else:
                os.environ["TANDEM_ENGINE_QWEN4_EXPERTS_FMT"] = prev_fmt


if __name__ == "__main__":
    import scriptmode
    scriptmode.run(globals())
