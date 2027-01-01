"""The KV cache format field of the setup wizard (NemoChonk): the options, the estimate, the overlay.

A model may offer a `kv_format` enum among its methods whose options carry the KV bytes a token they
keep, the serve.env keys they set and, optionally, the weight profiles they work with. NemoChonk is
the first: FP8, BF16 and the packed formats of its sparse layers (and of the indexer's keys).
"""

import copy
import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from server.setup import apply as apply_mod  # noqa: E402
from server.setup import estimate, registry  # noqa: E402

MID = "nemochonk-nano-95b-a7b"
BYTES = {"fp8": 5280, "bf16": 9248, "phase2": 2112, "phase15": 1856, "phase2-idx": 1456, "phase15-idx": 1200}
ENV = {"fp8": ("fp8", "fp8"), "bf16": ("bf16", "fp8"), "phase2": ("phase2", "fp8"),
       "phase15": ("phase15", "fp8"), "phase2-idx": ("phase2", "phase3"), "phase15-idx": ("phase15", "phase3")}
SMQA, DSA = "TANDEM_ENGINE_NEMOCHONK_SMQA_KV", "TANDEM_ENGINE_NEMOCHONK_DSA_KV"


@pytest.fixture(scope="module")
def m():
    return registry.get(MID)


def sel(m, fmt=None, profile=None):
    body = {"model": m["id"]}
    if fmt is not None:
        body["methods"] = {"kv_format": fmt}
    if profile is not None:
        body["profile"] = profile
    return estimate.check(m, body)


def raw_model():
    with open(os.path.join(ROOT, "models", MID, "model.yaml")) as fh:
        return yaml.safe_load(fh)


def mutated(change):
    """A copy of NemoChonk's model.yaml whose kv_format field `change(field, model)` has edited."""
    d = raw_model()
    f = next(x for x in d["methods"] if x["id"] == "kv_format")
    change(f, d)
    return d


def test_the_field_is_a_method_with_the_six_options(m):
    f = next(x for x in m["methods"] if x["id"] == "kv_format")
    assert f["type"] == "enum" and f["knob"] is None and f["default"] == f["recommended"] == "fp8"
    assert [o["value"] for o in f["options"]] == list(BYTES)
    assert all(o["kv_bytes_per_token"] == BYTES[o["value"]] for o in f["options"])
    assert all("smaller" in o["label"] or "larger" in o["label"] or o["value"] == "fp8" for o in f["options"]), "the label says what it costs"
    assert "other models and quantisations will differ" in f["what"]
    methods = next(s for s in registry.wizard_fields(m) if s["id"] == "methods")
    assert methods["fields"][0] == {"field": "kv_format", "label": "KV cache format", "type": "enum",
                                    "options": list(BYTES)}


def test_no_other_model_offers_the_field(m):
    for mid in registry.load_all()[0]:
        if mid == MID:
            continue
        other = registry.get(mid)
        assert not any(f["id"] == "kv_format" for f in other["methods"] + other["advanced"]), mid
        assert estimate.kv_bytes(other, estimate.defaults(other)) == other["parallelism"]["kv_bytes_per_token"]


def test_the_default_is_the_models_own_cache(m):
    s = sel(m)
    assert s["methods"]["kv_format"] == "fp8"
    assert estimate.kv_bytes(m, s) == 5280 == m["parallelism"]["kv_bytes_per_token"]
    out = apply_mod.overlay_values(m, s)
    assert (out[SMQA], out[DSA]) == ("fp8", "fp8")


@pytest.mark.parametrize("fmt", list(BYTES))
def test_every_option_sets_its_bytes_and_its_knobs(m, fmt):
    s = sel(m, fmt)
    assert estimate.kv_bytes(m, s) == BYTES[fmt]
    assert estimate.estimate(m, s)["kv_bytes_per_token"] == BYTES[fmt]
    out = apply_mod.overlay_values(m, s)
    assert (out[SMQA], out[DSA]) == ENV[fmt]
    assert all(isinstance(v, str) for v in out.values())
    assert all(apply_mod._value_ok(v) for v in out.values())


def test_a_smaller_format_fits_more_context(m):
    big = estimate.estimate(m, sel(m, "fp8"))
    small = estimate.estimate(m, sel(m, "phase15-idx"))
    assert small["context_tokens_fit"] > big["context_tokens_fit"]
    assert small["kv_worst_gb"] < big["kv_worst_gb"]


def test_an_unknown_format_is_refused(m):
    with pytest.raises(estimate.SelectionError) as exc:
        sel(m, "q4")
    assert exc.value.status == 422 and exc.value.errors[0]["field"] == "methods.kv_format"


def test_an_option_can_be_limited_to_weight_profiles():
    d = raw_model()
    f = next(x for x in d["methods"] if x["id"] == "kv_format")
    next(o for o in f["options"] if o["value"] == "phase2")["profiles"] = [d["profiles"][0]["id"]]
    mm = registry.parse(d)
    assert estimate.kv_bytes(mm, sel(mm, "phase2", d["profiles"][0]["id"])) == 2112
    with pytest.raises(estimate.SelectionError) as exc:
        sel(mm, "phase2", d["profiles"][1]["id"])
    assert exc.value.status == 422 and "not available" in str(exc.value)


@pytest.mark.parametrize("name,change,part", [
    ("an option without bytes", lambda f, d: f["options"][1].pop("kv_bytes_per_token"), "options[1]"),
    ("an option without env", lambda f, d: f["options"][1].pop("env"), "options[1]"),
    ("a bad env key", lambda f, d: f["options"][1]["env"].update({"lower": "x"}), "env.lower"),
    ("a bad env value", lambda f, d: f["options"][1]["env"].update({SMQA: "a b"}), f"env.{SMQA}"),
    ("an unknown profile", lambda f, d: f["options"][1].update({"profiles": ["nope"]}), "profiles"),
    ("an empty profile list", lambda f, d: f["options"][1].update({"profiles": []}), "profiles"),
    ("a restricted default", lambda f, d: f["options"][0].update({"profiles": [d["profiles"][0]["id"]]}),
     "options[0].profiles"),
    ("a knob of its own", lambda f, d: f.update({"knob": "QSE_SOMETHING"}), "kv_bytes_per_token"),
])
def test_the_registry_refuses_a_malformed_field(name, change, part):
    with pytest.raises(registry.RegistryError) as exc:
        registry.parse(mutated(change))
    assert part in str(exc.value), (name, str(exc.value))


def test_the_keys_the_field_writes_are_registered(m):
    assert registry.unregistered_keys(m) == []
    keys = registry.env_keys(m)
    assert keys[SMQA] == keys[DSA] == "methods.kv_format"


def test_the_shipped_field_is_not_mutated_by_the_tests():
    assert copy.deepcopy(raw_model()) == raw_model()


def test_default_fp8_omits_unset_kv_format_keys_in_overlay(m, monkeypatch):
    monkeypatch.setattr(apply_mod, "resolve_env", lambda keys, **kw: {})
    monkeypatch.setattr(apply_mod, "carried_values", lambda path=None: {})
    text_fp8 = apply_mod.render_overlay(m, sel(m, "fp8"))
    assert SMQA not in text_fp8 and DSA not in text_fp8
    text_p2 = apply_mod.render_overlay(m, sel(m, "phase2"))
    assert f"{SMQA}='phase2'" in text_p2 and DSA not in text_p2
    text_p2i = apply_mod.render_overlay(m, sel(m, "phase2-idx"))
    assert f"{SMQA}='phase2'" in text_p2i and f"{DSA}='phase3'" in text_p2i


def test_current_selection_reads_back_kv_format(m, monkeypatch):
    monkeypatch.setattr(apply_mod.device_mod, "active_profile", lambda: m["profiles"][0]["id"])
    monkeypatch.setattr(apply_mod, "resolve_env", lambda keys, **kw: {})
    assert apply_mod.current_selection(m)["selection"]["methods"]["kv_format"] == "fp8"
    monkeypatch.setattr(apply_mod, "resolve_env", lambda keys, **kw: {SMQA: "phase2"})
    assert apply_mod.current_selection(m)["selection"]["methods"]["kv_format"] == "phase2"
    monkeypatch.setattr(apply_mod, "resolve_env", lambda keys, **kw: {SMQA: "phase15", DSA: "phase3"})
    assert apply_mod.current_selection(m)["selection"]["methods"]["kv_format"] == "phase15-idx"
    monkeypatch.setattr(apply_mod, "resolve_env", lambda keys, **kw: {SMQA: "unknown"})
    cur = apply_mod.current_selection(m)
    assert cur["selection"]["methods"]["kv_format"] == "fp8"
    assert any(u["field"] == "methods.kv_format" for u in cur["unmatched"])


if __name__ == "__main__":
    from scriptmode import run_pytest
    run_pytest(__file__)
