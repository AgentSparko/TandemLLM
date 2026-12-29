"""On-demand install of Wren's model (`POST /v1/setup/assistant/install`, `server/setup/wren.py`).

Wren's model (Qwen3.5-2B, about 4.3 GB) is what `install.sh --setup` fetches. With
`--no-assistant` the installer downloads no model at all and TandemApp asks for it with the
install route when Chat is turned on:

  1  the install downloads Qwen/Qwen3.5-2B into a sibling `.partial` staging dir and promotes it
     into ~/.qwen38-spark-engine/models/qwen3.5-2b once complete; a second call is idempotent
                                                                              test_install_then_present
  2  a failed download is reported as failed with its error even if config/tokenizer already
     landed, stays unchooseable, and a retry resumes and promotes             test_failed_then_retry
  3  concurrent install calls while a download is active reuse the in-flight download, and
     `choose()` does not expose partial files mid-download                    test_concurrent_download_and_partial_isolation
  4  a model already on disk is present without a download                    test_already_on_disk
  5  GET /v1/setup/assistant/status carries `model_install`, clears stale `not_on_disk` once
     weights arrive, and the POST route answers its state                     test_status_and_route
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server.setup import wren  # noqa: E402


class _TempModels:
    """A temporary models folder and a clean install state; the real ones are put back."""

    def __enter__(self):
        self.dir, self.state, self.thread = wren.MODELS_DIR, dict(wren.INSTALL), wren._INSTALL_THREAD
        self.tmp = tempfile.TemporaryDirectory()
        wren.MODELS_DIR = self.tmp.name
        wren.INSTALL.update(state="idle", error=None, started=None, finished=None)
        wren._INSTALL_THREAD = None
        return self

    def __exit__(self, *exc):
        t = wren._INSTALL_THREAD
        if t is not None and t.is_alive():
            t.join(timeout=5.0)
        wren.MODELS_DIR, wren._INSTALL_THREAD = self.dir, self.thread
        wren.INSTALL.clear()
        wren.INSTALL.update(self.state)
        self.tmp.cleanup()
        return False


def _wait(pred, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _write_model(folder, *, weights: bool = True):
    os.makedirs(folder, exist_ok=True)
    for f in ("config.json", "tokenizer.json"):
        with open(os.path.join(folder, f), "w", encoding="utf-8") as fh:
            fh.write("{}")
    if weights:
        with open(os.path.join(folder, "model.safetensors"), "wb") as fh:
            fh.write(b"weights")


def test_install_then_present():
    with _TempModels():
        seen = []

        def fake(repo, folder):
            seen.append((repo, folder))
            _write_model(folder)

        st = wren.install_model(downloader=fake)
        assert st["state"] == "downloading", st
        assert _wait(lambda: wren.model_install_state()["state"] == "present")
        assert seen == [("Qwen/Qwen3.5-2B", f"{wren.wren_folder()}.partial")], seen
        assert wren.choose()[0] == "qwen3.5-2b"
        assert not os.path.exists(f"{wren.wren_folder()}.partial")
        # idempotent: the model is there, nothing is downloaded again
        st = wren.install_model(downloader=fake)
        assert st["state"] == "present" and len(seen) == 1, (st, seen)


def test_failed_then_retry():
    with _TempModels():
        def boom(repo, folder):
            # Simulate network drop after tiny metadata files landed before weights
            _write_model(folder, weights=False)
            raise RuntimeError("network down")

        wren.install_model(downloader=boom)
        assert _wait(lambda: wren.model_install_state()["state"] == "failed")
        st = wren.model_install_state()
        assert st["state"] == "failed" and "RuntimeError: network down" in (st["error"] or ""), st
        assert wren.choose()[0] is None
        seen = []

        def good(repo, folder):
            seen.append((repo, os.path.isfile(os.path.join(folder, "config.json"))))
            _write_model(folder)

        st = wren.install_model(downloader=good)
        assert st["state"] == "downloading", st
        assert _wait(lambda: wren.model_install_state()["state"] == "present")
        # Retry reused the staging directory so snapshot_download can resume
        assert seen == [("Qwen/Qwen3.5-2B", True)], seen
        assert wren.choose()[0] == "qwen3.5-2b"


def test_concurrent_download_and_partial_isolation():
    with _TempModels():
        started = threading.Event()
        release = threading.Event()
        calls = []

        def slow(repo, folder):
            calls.append(repo)
            _write_model(folder, weights=False)
            started.set()
            assert release.wait(timeout=5.0)
            _write_model(folder, weights=True)

        st1 = wren.install_model(downloader=slow)
        assert st1["state"] == "downloading", st1
        assert started.wait(timeout=5.0)
        # While downloading, partial files must not expose the model to choose() or a second call
        assert wren.choose()[0] is None
        st2 = wren.install_model(downloader=slow)
        assert st2["state"] == "downloading" and len(calls) == 1, (st2, calls)
        release.set()
        assert _wait(lambda: wren.model_install_state()["state"] == "present")
        assert len(calls) == 1 and wren.choose()[0] == "qwen3.5-2b"


def test_already_on_disk():
    with _TempModels():
        _write_model(wren.wren_folder())
        called = []
        st = wren.install_model(downloader=lambda repo, folder: called.append(repo))
        assert st["state"] == "present" and not called, (st, called)
        assert wren.model_install_state()["state"] == "present"


def test_status_and_route():
    import test_setup_api as t
    with _TempModels():
        t._setup()
        # Simulate setup-mode boot autoload when weights are absent, then weights arriving
        code, body = t.call("POST", "/v1/setup/assistant/load", {})
        assert code == 200 and body["state"] == "failed" and body["can_load"] is False, (code, body)
        _write_model(wren.wren_folder())
        code, body = t.call("GET", "/v1/setup/assistant/status")
        assert code == 200 and body["name"] == "Wren", (code, body)
        assert body["state"] == "not_loaded" and body["can_load"] is True and body["reason"] is None, body
        assert body["model_install"]["state"] == "present", body.get("model_install")
        code, body = t.call("POST", "/v1/setup/assistant/install", {})
        assert code == 200 and body["state"] == "present", (code, body)


if __name__ == "__main__":
    passed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  {name:68s} ok")
            passed += 1
    print(f"{passed} passed")
