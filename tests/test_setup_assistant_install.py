"""On-demand install of Wren's model (`POST /v1/setup/assistant/install`, `server/setup/wren.py`).

Wren's model (Qwen3.5-2B, about 4.3 GB) is what `install.sh --setup` fetches. With
`--no-assistant` the installer downloads no model at all and TandemApp asks for it with the
install route when Chat is turned on:

  1  the install downloads Qwen/Qwen3.5-2B into ~/.qwen38-spark-engine/models/qwen3.5-2b in the
     background: `downloading` then `present`; a second call downloads nothing   test_install_then_present
  2  a failed download is reported as failed with its error, and a retry runs  test_failed_then_retry
  3  a model already on disk is present without a download                      test_already_on_disk
  4  GET /v1/setup/assistant/status carries `model_install`, and the POST route answers its state
                                                                              test_status_and_route
"""

from __future__ import annotations

import os
import sys
import tempfile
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


def _write_model(folder):
    os.makedirs(folder, exist_ok=True)
    for f in ("config.json", "tokenizer.json"):
        with open(os.path.join(folder, f), "w", encoding="utf-8") as fh:
            fh.write("{}")


def test_install_then_present():
    with _TempModels():
        seen = []

        def fake(repo, folder):
            seen.append((repo, folder))
            _write_model(folder)

        st = wren.install_model(downloader=fake)
        assert st["state"] == "downloading", st
        assert _wait(lambda: wren.model_install_state()["state"] == "present")
        assert seen == [("Qwen/Qwen3.5-2B", wren.wren_folder())], seen
        # idempotent: the model is there, nothing is downloaded again
        st = wren.install_model(downloader=fake)
        assert st["state"] == "present" and len(seen) == 1, (st, seen)


def test_failed_then_retry():
    with _TempModels():
        def boom(repo, folder):
            raise RuntimeError("network down")

        wren.install_model(downloader=boom)
        assert _wait(lambda: wren.model_install_state()["state"] == "failed")
        st = wren.model_install_state()
        assert "RuntimeError: network down" in (st["error"] or ""), st
        seen = []

        def good(repo, folder):
            seen.append(repo)
            _write_model(folder)

        wren.install_model(downloader=good)
        assert _wait(lambda: wren.model_install_state()["state"] == "present")
        assert seen == ["Qwen/Qwen3.5-2B"], seen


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
        _write_model(wren.wren_folder())
        t._setup()
        code, body = t.call("GET", "/v1/setup/assistant/status")
        assert code == 200 and body["name"] == "Wren", (code, body)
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
