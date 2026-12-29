"""One JSON request on stdin. Progress and exactly one result or error on stdout."""

import contextlib
import json
import math
import os
import re
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path

# Invoked with -I. Load only the bundled adapter code, never a model's directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
from bridge import pipeline


def send(**event):
    print(json.dumps(event, allow_nan=False), flush=True, file=sys.__stdout__)


def progress(message):
    send(progress=message)


def handle(request):
    op = request["op"]
    if op == "inspect":
        progress("Reading model details")
        try:
            metadata, _, files = pipeline.inspect(request)
        except ValueError as error:
            # Enrich failed local inspections without vetoing supported adapters
            # or reading extra files from the Hub.
            if request.get("local") and isinstance(request.get("source"), str):
                from bridge.ingest import inspect_local
                try:
                    audit = inspect_local(request["source"], task=request.get("task", "auto"),
                                          length=request.get("length", 128))
                except (OSError, ValueError, TypeError):
                    raise error from None
                errors = [item for item in audit["diagnostics"] if item["severity"] == "error"]
                if errors:
                    item = next((d for d in errors if d["code"].startswith("unsupported_format")), errors[0])
                    raise ValueError(f"{error} {item['message']} {item['action']}") from error
            raise
        return {**metadata, "files": files}
    if op == "convert":
        return pipeline.convert(request, progress)
    if op == "run":
        folder = Path(request["folder"])
        manifest = json.loads((folder / "bridge.json").read_text())
        if manifest.get("task") in ("embedding", "classification", "generation"):
            from bridge.text_source import run
        else:
            from bridge.modalities import run
        return run(request)
    if op == "optimize":
        from bridge.optimization import optimize
        return optimize(request, progress)
    if op == "encode":
        return pipeline.encode(Path(request["folder"]), request["text"])
    if op == "decode":
        return pipeline.decode(Path(request["folder"]), request["ids"])
    raise ValueError("Unknown worker operation.")


def interrupted(*_):
    raise KeyboardInterrupt


# ---- Persistent session daemon (additive; one-shot protocol unchanged) -------
#
# ``worker.py --daemon`` keeps one process resident and speaks the same
# line-delimited JSON envelope as the one-shot mode, correlated by
# ``requestId``:
#   -> {"op": "session_run", "requestId": ..., "folder": ..., "text": ...,
#       "limit"?: int, "engine"?: "source", "policy"?: str,
#       "manualLock"?: {"engine": ..., "policy": ...},
#       "timeoutSeconds"?: number, "allowFallback"?: bool}
#   <- {"requestId": ..., "result": RuntimeResult.to_dict()}  (output nested
#       under result["output"], never merged with text_source.run's str plan)
#   -> {"op": "session_cancel", "requestId": ...}
#   <- {"requestId": ..., "result": {"cancelled": bool}}     (immediate ack;
#       the run itself replies cancelled/timeout when infer returns --
#       torch inference is not hard-interruptible in-process)
#   -> {"op": "session_unload", "requestId": ..., "folder"?: ...}
#   <- {"requestId": ..., "result": {"unloaded": int}}
#   -> {"op": "session_shutdown", "requestId": ...}
#   <- {"requestId": ..., "result": {"status": "ok", "unloaded": int}}
# Malformed lines and unknown ops reply {"requestId": ..., "error": ...}
# without killing the daemon. EOF on stdin, session_shutdown, and SIGTERM
# unload every resident session. Cancellation never terminates the process;
# SIGTERM is reserved for shutdown (matching the Swift client's contract).
#
# Threading: a single executor thread runs every session_run (serializing
# engine access through PersistentEngineSession's lock, which is the
# TextSourceEngine thread-safety contract), while the stdin reader stays
# free to ack cancels. The reader must therefore never call handle_line
# for session_run from the executor itself.


class _DaemonShutdown(Exception):
    """Raised by the SIGTERM handler to unwind the stdio loop."""


def _sanitize(message):
    from bridge.runtime import sanitize_error as _runtime_sanitize
    return _runtime_sanitize(message)


class SessionDaemon:
    """Resident text-session registry over PersistentEngineSession.

    One session per published folder (keyed with its task/length, which
    bind the engine at construction). Only ``torch-cpu`` (the Swift
    ``source`` alias) execution is served here, and only when
    ``plan_execution`` routes the record to it as ``alternative``
    execution; anything else is a classified blocked/unavailable result
    or a contained error reply, never a silent engine switch.
    """

    def __init__(self, *, engine_factory=None, capabilities=None):
        from bridge.runtime import TextSourceEngine, probe_capabilities
        self._factory = engine_factory or (
            lambda task, length: TextSourceEngine(task, length))
        self._capabilities = (capabilities if capabilities is not None
                              else probe_capabilities())
        self._sessions = OrderedDict()  # (folder, task, length) -> PersistentEngineSession
        self._tokens = {}    # requestId -> runtime.CancelToken
        self._lock = threading.RLock()
        self._closed = False
        self._executor_closed = False
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="worker-session")

    # -- lifecycle ---------------------------------------------------------
    def shutdown(self):
        """Cancel in-flight work, unload every session, stop the executor.

        Idempotent and safe to call from the stdio reader thread or from
        test teardown; never called from the executor thread itself.
        """
        self._begin_shutdown()
        with self._lock:
            if self._executor_closed:
                return
            self._executor_closed = True
        # Drain accepted work rather than cancelling it: session_shutdown
        # legitimately queues behind a run, and its reply must be written
        # before exit. Cancellation tokens have already been signalled by
        # _begin_shutdown, so cooperative runs unwind promptly.
        self._executor.shutdown(wait=True, cancel_futures=False)

    def _begin_shutdown(self):
        with self._lock:
            if self._closed:
                return 0
            self._closed = True
            tokens = list(self._tokens.values())
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for token in tokens:
            token.cancel()
        for session in sessions:
            try:
                session.unload()
            except Exception:
                pass
        return len(sessions)

    def _cancel_in_flight(self):
        """Cancel every registered run token without closing the daemon.

        Used when session_shutdown arrives on the stdio reader: the
        in-flight cooperative run then unwinds (its late output is
        discarded by PersistentEngineSession) instead of being waited on
        forever, while its reply still precedes the shutdown reply in the
        single executor queue.
        """
        with self._lock:
            tokens = list(self._tokens.values())
        for token in tokens:
            token.cancel()

    # -- request handling ----------------------------------------------------
    def handle_line(self, line):
        """Handle one JSON line; always returns a reply dict, never raises
        for request/engine failures. ``session_run`` is submitted to the
        single executor thread and awaited, so callers on other threads
        can still deliver ``session_cancel`` meanwhile. Must not be called
        from the executor thread (the stdio loop dispatches runs directly).
        """
        try:
            request = json.loads(line)
        except Exception as exc:
            return {"requestId": None, "error": _sanitize(f"malformed request: {exc}")}
        if not isinstance(request, dict):
            return {"requestId": None, "error": "request must be a JSON object"}
        request_id = request.get("requestId")
        if isinstance(request_id, bool) \
                or not isinstance(request_id, (str, int)) \
                or (isinstance(request_id, str) and not request_id.strip()):
            return {"requestId": None,
                    "error": "requestId is required for correlation"}
        if request.get("op") in ("session_run", "session_unload"):
            with self._lock:
                if self._closed:
                    return {"requestId": request_id,
                            "error": "persistent session daemon is shut down"}
                future = self._executor.submit(self._dispatch, request)
            return future.result()
        return self._dispatch(request)

    def _dispatch(self, request):
        request_id = request.get("requestId")
        op = request.get("op")
        try:
            if op == "session_run":
                result = self._run_session(request)
                return {"requestId": request_id, "result": result}
            if op == "session_cancel":
                return {"requestId": request_id,
                        "result": {"cancelled": self._cancel(request)}}
            if op == "session_unload":
                return {"requestId": request_id,
                        "result": {"unloaded": self._unload(request)}}
            if op == "session_shutdown":
                count = self._begin_shutdown()
                return {"requestId": request_id,
                        "result": {"status": "ok", "unloaded": count}}
            raise ValueError(f"unknown session operation {op!r}")
        except Exception as exc:
            return {"requestId": request_id, "error": _sanitize(str(exc) or type(exc).__name__)}

    def _cancel(self, request):
        from bridge.runtime import CancelToken  # noqa: F401  (type anchor)
        request_id = request.get("requestId")
        if request_id is None or isinstance(request_id, bool) \
                or not isinstance(request_id, (str, int)):
            raise ValueError("session_cancel requires a string/int requestId")
        with self._lock:
            token = self._tokens.get(request_id)
        if token is None:
            return False
        token.cancel()
        return True

    def _unload(self, request):
        folder = request.get("folder")
        with self._lock:
            if folder is None:
                items = list(self._sessions.values())
                self._sessions.clear()
            else:
                if not isinstance(folder, str) or not folder.strip():
                    raise ValueError("session_unload folder must be a non-empty string")
                key = str(Path(folder).expanduser().resolve())
                items = [session for (name, _, _), session in
                         list(self._sessions.items()) if name == key]
                for name in [k for k in self._sessions if k[0] == key]:
                    del self._sessions[name]
        for session in items:
            try:
                session.unload()
            except Exception:
                pass
        return len(items)

    def _run_session(self, request):
        from bridge.runtime import (CancelToken, PersistentEngineSession,
                                    TextSourceEngine, normalize_engine_id,
                                    plan_execution)
        with self._lock:
            if self._closed:
                raise ValueError("persistent session daemon is shut down")
        folder_raw = request.get("folder")
        if not isinstance(folder_raw, str) or not folder_raw.strip():
            raise ValueError("session_run requires a non-empty folder string")
        folder = Path(folder_raw).expanduser().resolve()
        try:
            manifest = json.loads((folder / "bridge.json").read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"model record unavailable: {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError("model record unavailable: bridge.json is not an object")
        task = manifest.get("task")
        length = manifest.get("length")
        if task not in TextSourceEngine.SUPPORTED_TASKS:
            raise ValueError(
                f"persistent sessions serve text tasks only (got {task!r}); "
                "use the one-shot worker for other tasks")
        if isinstance(length, bool) or not isinstance(length, int) or length < 1:
            raise ValueError("model record has no usable context length")
        lock = self._manual_lock(request)
        allow_fallback = request.get("allowFallback", True)
        if not isinstance(allow_fallback, bool):
            raise ValueError("allowFallback must be a boolean")
        requested = request.get("engine")
        if requested is not None:
            if not isinstance(requested, str) \
                    or normalize_engine_id(requested) != "torch-cpu":
                raise ValueError(
                    "persistent sessions serve only the source (torch-cpu) "
                    f"engine (got {requested!r})")
        timeout_s = self._timeout(request)
        plan = plan_execution(manifest, self._capabilities,
                              manual_lock=lock, allow_fallback=allow_fallback)
        if plan.kind != "alternative" \
                or normalize_engine_id(plan.engine or "") != "torch-cpu":
            from bridge.runtime import RuntimeResult
            status = "blocked" if plan.kind == "blocked" else "unavailable"
            return RuntimeResult(
                status=status, engine=plan.engine,
                error=plan.reason or "persistent session cannot execute this record",
                error_code=f"plan_{plan.kind}", plan=plan,
                diagnostics=[dict(d) for d in plan.diagnostics]).to_dict()
        token = CancelToken()
        request_id = request.get("requestId")
        trackable = request_id is not None and not isinstance(request_id, bool) \
            and isinstance(request_id, (str, int))
        if trackable:
            # Register before session creation, closed-check atomically.
            with self._lock:
                if self._closed:
                    raise ValueError("persistent session daemon is shut down")
                self._tokens[request_id] = token
        try:
            session = self._session_for(str(folder), task, length)
            previous_loads = session.loads
            result = session.run(
                str(folder),
                {"text": request.get("text", ""), "limit": request.get("limit", 64)},
                policy=plan.policy, timeout_s=timeout_s,
                cancel_token=token, plan=plan)
        finally:
            if trackable:
                with self._lock:
                    if self._tokens.get(request_id) is token:
                        del self._tokens[request_id]
        payload = result.to_dict()
        # A stable PID alone cannot distinguish a hot model from a reload.
        if result.ok:
            payload["sessionLoads"] = session.loads
            payload["reusedModel"] = previous_loads > 0 and session.loads == previous_loads
        if result.ok and isinstance(payload.get("output"), dict):
            output = dict(payload["output"])
            output.setdefault("plan", "Transformers local source; CPU "
                                       "(persistent session)")
            output.setdefault("elapsedMilliseconds",
                              payload.get("elapsedMilliseconds"))
            output.setdefault("outputTokens", 0)
            payload["output"] = output
            payload["result"] = output
        return payload

    _MAX_SESSIONS = 2

    def _session_for(self, folder_key, task, length):
        from bridge.runtime import PersistentEngineSession
        key = (folder_key, task, length)
        with self._lock:
            if self._closed:
                raise ValueError("persistent session daemon is shut down")
            session = self._sessions.get(key)
            if session is not None:
                self._sessions.move_to_end(key)
                return session
            # Resident models are the daemon's dominant memory cost on a
            # 16 GB machine; cap residency (LRU) instead of accumulating
            # one loaded model per folder ever opened. Eviction runs on
            # the single executor thread, so no evicted session can be
            # mid-run.
            while len(self._sessions) >= self._MAX_SESSIONS:
                _, evicted = self._sessions.popitem(last=False)
                try:
                    evicted.unload()
                except Exception:
                    pass
            session = PersistentEngineSession(self._factory(task, length))
            self._sessions[key] = session
            return session

    @staticmethod
    def _manual_lock(request):
        if "manualLock" not in request or request.get("manualLock") is None:
            return None
        lock = request["manualLock"]
        if not isinstance(lock, dict):
            raise ValueError("manualLock must be an object with engine/policy")
        engine = lock.get("engine")
        policy = lock.get("policy")
        if not isinstance(engine, str) or not engine.strip():
            raise ValueError("manualLock.engine must be a non-empty string")
        if policy is not None and not isinstance(policy, str):
            raise ValueError("manualLock.policy must be a string")
        return {"engine": engine, "policy": policy}

    @staticmethod
    def _timeout(request):
        raw = request.get("timeoutSeconds")
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) \
                or not math.isfinite(raw) or raw < 0:
            raise ValueError("timeoutSeconds must be a finite number >= 0")
        return float(raw)

    # -- stdio loop ------------------------------------------------------------
    def serve_stdio(self, stream=None, out=None):
        stream = stream or sys.stdin
        out = out or sys.__stdout__
        write_lock = threading.Lock()

        def writer(payload):
            try:
                line = json.dumps(payload, allow_nan=False)
            except (TypeError, ValueError, OverflowError, RecursionError):
                line = json.dumps({"requestId": payload.get("requestId"),
                                   "error": "Worker result could not be serialized."})
            with write_lock:
                out.write(line + "\n")
                out.flush()

        def on_sigterm(*_):
            raise _DaemonShutdown()

        previous_term = signal.getsignal(signal.SIGTERM)
        previous_int = signal.getsignal(signal.SIGINT)
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, on_sigterm)
            signal.signal(signal.SIGINT, on_sigterm)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                while True:
                    line = stream.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    try:
                        request = json.loads(line)
                    except Exception as exc:
                        writer({"requestId": None,
                                "error": _sanitize(f"malformed request: {exc}")})
                        continue
                    if not isinstance(request, dict):
                        writer({"requestId": None,
                                "error": "request must be a JSON object"})
                        continue
                    _rid = request.get("requestId")
                    if isinstance(_rid, bool) \
                            or not isinstance(_rid, (str, int)) \
                            or (isinstance(_rid, str) and not _rid.strip()):
                        writer({"requestId": None,
                                "error": "requestId is required for correlation"})
                        continue
                    if request.get("op") in ("session_run", "session_unload"):
                        with self._lock:
                            closed = self._closed
                            if not closed:
                                self._executor.submit(
                                    lambda req=request: writer(self._dispatch(req)))
                        if closed:
                            writer({"requestId": request.get("requestId"),
                                    "error": "persistent session daemon is shut down"})
                        continue
                    if request.get("op") == "session_shutdown":
                        # Cancel in-flight work now (a stuck cooperative run
                        # unwinds instead of blocking this reader forever),
                        # then queue shutdown behind previously accepted
                        # runs so replies stay in submission order and a run
                        # submitted just before shutdown is answered by its
                        # own dispatch, not as a spurious shut-down error.
                        # The reader stops here: lines after shutdown are
                        # moot because _begin_shutdown cancels every token.
                        # A queued run without a registered token can still
                        # drain before the shutdown reply.
                        with self._lock:
                            closed = self._closed
                            if not closed:
                                self._cancel_in_flight()
                                shutdown_reply = self._executor.submit(
                                    lambda req=request: writer(self._dispatch(req)))
                        if closed:
                            writer({"requestId": request.get("requestId"),
                                    "error": "persistent session daemon is shut down"})
                        else:
                            # Drain prior runs and ordered unloads before the
                            # finally block marks the daemon closed.
                            shutdown_reply.result()
                        break
                    reply = self._dispatch(request)
                    writer(reply)
        except (_DaemonShutdown, KeyboardInterrupt):
            pass
        finally:
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGTERM, previous_term)
                signal.signal(signal.SIGINT, previous_int)
            self.shutdown()
        return 0


def serve_daemon():
    return SessionDaemon().serve_stdio()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--daemon" in args:
        return serve_daemon()
    signal.signal(signal.SIGTERM, interrupted)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = handle(json.load(sys.stdin))
        send(result=result)
    except KeyboardInterrupt:
        send(error="Cancelled.")
        return 130
    except Exception as exc:
        message = str(exc) or type(exc).__name__
        if isinstance(exc, ModuleNotFoundError):
            message = f"Missing Python package {exc.name}. Run scripts/setup.sh or select a configured Python interpreter."
        # Hub exceptions can include bearer tokens or temporary signed download URLs.
        message = re.sub(r"hf_[A-Za-z0-9]{8,}", "[redacted]", message)
        message = re.sub(r"(https?://[^?\s]+)\?\S+", r"\1", message)
        send(error=message[:1000])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
