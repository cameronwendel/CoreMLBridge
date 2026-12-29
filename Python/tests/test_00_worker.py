"""Exercise the isolated worker before in-process tests initialize OpenMP."""
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from importlib.util import find_spec
from pathlib import Path
import test_pipeline

import worker as worker_module
from bridge.runtime import RuntimeCapabilities, RuntimeResult, TextSourceEngine


class IsolatedWorkerTests(unittest.TestCase):
    setUp = test_pipeline.PipelineTests.setUp
    config = test_pipeline.PipelineTests.config
    make_tokenizer = test_pipeline.PipelineTests.make_tokenizer
    worker = test_pipeline.PipelineTests.worker

    def test_local_inspect_reports_unsupported_format(self):
        (self.snapshot / "model.safetensors").unlink()
        (self.snapshot / "model.gguf").write_bytes(b"fixture")
        response = self.worker({**self.request, "op": "inspect"}, 1)
        self.assertIn("GGUF", response[-1]["error"])
        self.assertIn("safetensors", response[-1]["error"])

    @unittest.skipUnless(
        all(find_spec(dep) for dep in ("torch", "transformers", "safetensors", "tokenizers")),
        "Tiny local BERT requires PyTorch, Transformers, safetensors and tokenizers",
    )
    def test_worker_exports_real_local_bert_and_reuses_its_tokenizer(self):
        # Keep the fixture generator and worker in sibling processes. Loading
        # OpenMP in both the parent and child can fail in a sandboxed process.
        self.make_tokenizer()
        subprocess.run([sys.executable, "-I", "-B", "-c", """
from transformers import BertConfig, BertModel
from pathlib import Path
import sys
snapshot = Path(sys.argv[1])
config = BertConfig.from_json_file(str(snapshot / "config.json"))
BertModel(config).eval().save_pretrained(snapshot, safe_serialization=True)
""", str(self.snapshot)], check=True, timeout=60)
        events = self.worker({**self.request, "op": "convert"}, 0)
        dest = Path(events[-1]["result"]["path"])
        self.assertEqual(json.loads((dest / "bridge.json").read_text())["task"], "embedding")
        package = dest / "Model.mlpackage"
        manifest = json.loads((package / "Manifest.json").read_text())
        entry = manifest["itemInfoEntries"][manifest["rootModelIdentifier"]]
        self.assertGreater((package / "Data" / entry["path"]).stat().st_size, 0)
        # The exported folder must work independently of the source snapshot.
        (self.snapshot / "tokenizer.json").unlink()
        events = self.worker({"op": "encode", "folder": str(dest), "text": "hello world"}, 0)
        ids = events[-1]["result"]["ids"]
        self.assertEqual(ids, [1, 2, 3, 4])
        events = self.worker({"op": "decode", "folder": str(dest), "ids": ids}, 0)
        self.assertEqual(events[-1]["result"]["text"], "hello world")


class _StubTextSource:
    """text_source seam double: counts loads, can stall one inference."""

    def __init__(self):
        self.load_count = 0
        self.infer_count = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def load(self, folder, task):
        self.load_count += 1
        return {"folder": str(folder), "task": task}

    def infer(self, source, task, text, limit, length, model=None):
        self.infer_count += 1
        if text == "nonfinite":
            return {"text": "sensitive", "outputTokens": 1, "vector": [float("nan")]}
        if text == "slow":
            self.started.set()
            self.release.wait(timeout=5)
            return {"text": "slow done", "outputTokens": 1}
        return {"text": "echo:" + text, "outputTokens": 1, "vector": [1.0, 0.0]}


class PersistentDaemonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        (self.folder / "bridge.json").write_text(json.dumps({
            "task": "embedding", "length": 8, "status": "alternative",
            "hasSource": True, "components": [], "validated": False,
            "format": "source", "repository": "stub/model", "revision": "local",
            "family": "bert", "vocabSize": 8, "padID": 0,
        }), encoding="utf-8")
        self.stub = _StubTextSource()
        caps = {"torch-cpu": RuntimeCapabilities(
            "torch-cpu", True, devices=("cpu",), persistent_session=True)}
        self.daemon = worker_module.SessionDaemon(
            engine_factory=lambda task, length: TextSourceEngine(
                task, length, text_source=self.stub),
            capabilities=caps)

    def tearDown(self):
        self.daemon.shutdown()
        self.tmp.cleanup()

    def run_request(self, request_id="r1", text="hello", **extra):
        request = {"op": "session_run", "requestId": request_id,
                   "folder": str(self.folder), "text": text,
                   "engine": "source", "policy": "cpuOnly",
                   "manualLock": {"engine": "source", "policy": "cpuOnly"}}
        request.update(extra)
        return self.daemon.handle_line(json.dumps(request))

    def test_repeated_runs_load_once_and_report_alternative(self):
        first = self.run_request()
        self.assertEqual(first["requestId"], "r1")
        result = first["result"]
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["output"]["text"], "echo:hello")
        self.assertEqual(result["executionKind"], "alternative")
        self.assertFalse(result["claimsCoreMLConversion"])
        self.assertEqual(self.stub.load_count, 1)
        second = self.run_request("r2", "again")
        self.assertEqual(second["result"]["status"], "ok")
        self.assertFalse(result["reusedModel"])
        self.assertTrue(second["result"]["reusedModel"])
        self.assertEqual(second["result"]["sessionLoads"], 1)
        self.assertEqual(self.stub.load_count, 1)  # resident handle reused
        self.assertEqual(self.stub.infer_count, 2)

    def test_unload_releases_resident_model(self):
        self.assertEqual(self.run_request()["result"]["status"], "ok")
        reply = self.daemon.handle_line(json.dumps(
            {"op": "session_unload", "requestId": "u1", "folder": str(self.folder)}))
        self.assertEqual(reply["requestId"], "u1")
        self.assertTrue(reply["result"]["unloaded"])
        self.assertEqual(self.run_request("r2")["result"]["status"], "ok")
        self.assertEqual(self.stub.load_count, 2)  # reloaded after unload

    def test_cancel_without_killing_daemon(self):
        replies = []
        thread = threading.Thread(
            target=lambda: replies.append(self.run_request("slow1", "slow")),
            daemon=True)
        thread.start()
        self.assertTrue(self.stub.started.wait(timeout=5))
        ack = self.daemon.handle_line(json.dumps(
            {"op": "session_cancel", "requestId": "slow1"}))
        self.assertEqual(ack["requestId"], "slow1")
        self.assertTrue(ack["result"]["cancelled"])
        self.stub.release.set()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(replies[0]["result"]["status"], "cancelled")
        # Daemon still serves the next request (no terminate() semantics).
        self.assertEqual(self.run_request("r2")["result"]["status"], "ok")

    def test_malformed_and_unknown_requests_are_contained(self):
        bad = self.daemon.handle_line("not json")
        self.assertIsNone(bad["requestId"])
        self.assertIn("error", bad)
        unknown = self.daemon.handle_line(json.dumps({"op": "nope", "requestId": "x"}))
        self.assertEqual(unknown["requestId"], "x")
        self.assertIn("error", unknown)
        bad_lock = self.run_request("bad", manualLock={"engine": 123})
        self.assertIn("error", bad_lock)
        self.assertEqual(self.stub.infer_count, 0)

    def test_resident_sessions_are_capped_lru(self):
        folders = []
        for name in ("a", "b", "c"):
            folder = Path(self.tmp.name) / name
            folder.mkdir()
            (folder / "bridge.json").write_text(
                (self.folder / "bridge.json").read_text(encoding="utf-8"),
                encoding="utf-8")
            folders.append(folder)
        for index, folder in enumerate(folders):
            reply = self.run_request(f"cap{index}", folder=str(folder))
            self.assertEqual(reply["result"]["status"], "ok")
        self.assertEqual(len(self.daemon._sessions), 2)
        self.assertEqual(self.stub.load_count, 3)
        reply = self.run_request("cap-reopen", folder=str(folders[0]))
        self.assertEqual(reply["result"]["status"], "ok")
        self.assertEqual(self.stub.load_count, 4)  # evicted model reloads
        self.assertEqual(len(self.daemon._sessions), 2)

    def test_pipelined_serialization_failure_recovery_and_ordered_unload(self):
        def run(rid, text):
            return dict(op="session_run", requestId=rid, folder=str(self.folder),
                        text=text, engine="source", policy="cpuOnly",
                        manualLock={"engine": "source", "policy": "cpuOnly"})
        requests = [run("bad", "nonfinite"), run("good", "hello"),
                    dict(op="session_unload", requestId="u"),
                    dict(op="session_shutdown", requestId="s")]
        output = io.StringIO()
        def lines():
            for request in requests:
                if request["op"] == "session_shutdown":
                    # Keep shutdown cancellation independent of result encoding.
                    self.daemon._executor.submit(lambda: None).result(timeout=5)
                yield json.dumps(request) + "\n"
        stream = iter(lines())
        class Stream:
            def readline(self):
                return next(stream, "")
        self.daemon.serve_stdio(Stream(), output)
        replies = list(map(json.loads, output.getvalue().splitlines()))
        self.assertEqual([r["requestId"] for r in replies], ["bad", "good", "u", "s"])
        self.assertIn("serialized", replies[0]["error"])
        self.assertNotIn("sensitive", output.getvalue())
        self.assertEqual(replies[1]["result"]["status"], "ok")
        self.assertEqual(replies[2]["result"]["unloaded"], 1)
        self.assertEqual(replies[3]["result"]["status"], "ok")

    def test_stdio_shutdown_cancels_in_flight_and_preserves_reply_order(self):
        class QueueStream:
            def __init__(self):
                self._cond = threading.Condition()
                self._lines = []

            def push(self, line):
                with self._cond:
                    self._lines.append(line)
                    self._cond.notify()

            def readline(self):
                with self._cond:
                    while not self._lines:
                        self._cond.wait(timeout=5)
                    return self._lines.pop(0) if self._lines else ""

        stream = QueueStream()
        output = io.StringIO()
        thread = threading.Thread(
            target=lambda: self.daemon.serve_stdio(stream, output), daemon=True)
        thread.start()
        stream.push(json.dumps({
            "op": "session_run", "requestId": "slow1",
            "folder": str(self.folder), "text": "slow", "engine": "source",
            "policy": "cpuOnly",
            "manualLock": {"engine": "source", "policy": "cpuOnly"},
        }) + "\n")
        self.assertTrue(self.stub.started.wait(timeout=5))
        with self.daemon._lock:
            token = self.daemon._tokens.get("slow1")
        self.assertIsNotNone(token)
        stream.push(json.dumps({"op": "session_shutdown", "requestId": "sd1"}) + "\n")
        deadline = time.monotonic() + 5
        while not token.cancelled and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(token.cancelled)  # shutdown line itself cancelled it
        self.stub.release.set()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        replies = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([reply["requestId"] for reply in replies], ["slow1", "sd1"])
        self.assertEqual(replies[0]["result"]["status"], "cancelled")
        self.assertEqual(replies[1]["result"]["status"], "ok")

    def test_shutdown_unloads_and_rejects_later_runs(self):
        self.assertEqual(self.run_request()["result"]["status"], "ok")
        reply = self.daemon.handle_line(json.dumps(
            {"op": "session_shutdown", "requestId": "sd0"}))
        self.assertEqual(reply["requestId"], "sd0")
        self.assertEqual(reply["result"]["status"], "ok")
        self.assertEqual(reply["result"]["unloaded"], 1)
        self.assertIn("error", self.run_request("late"))


class PersistentDaemonSubprocessTests(unittest.TestCase):
    def test_daemon_stdio_round_trip_and_clean_exit(self):
        worker_py = Path(__file__).resolve().parents[1] / "worker.py"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env.update(HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        payload = "\n".join([
            json.dumps({"op": "session_run", "requestId": "r1",
                        "folder": "/definitely/missing/model-xyz",
                        "text": "hello", "engine": "source"}),
            json.dumps({"op": "session_shutdown", "requestId": "sd1"}),
        ]) + "\n"
        completed = subprocess.run(
            [sys.executable, "-I", "-B", str(worker_py), "--daemon"],
            input=payload, text=True, capture_output=True, timeout=60, env=env)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        replies = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertEqual(replies[0]["requestId"], "r1")
        self.assertIn("error", replies[0])  # missing folder, contained
        self.assertEqual(replies[-1]["requestId"], "sd1")
        self.assertEqual(replies[-1]["result"]["status"], "ok")
