"""Spawn-isolated execution for the shared CPU point-contact application service."""

import json
import math
import multiprocessing
import queue
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass
from typing import Literal

from ehl_solver.application import (
    ApplicationError,
    ApplicationProgress,
    ApplicationRunRequest,
    ApplicationRunResult,
    _load_root_archive,
    atomic_write_text,
    audit_root,
    clean_json,
    digest,
    load_run,
    preflight_run,
    run_application,
    write_failure_markdown,
    write_markdown,
)
from ehl_solver.line_application_case import LineApplicationCase
from ehl_solver.results import write_result_manifest


@dataclass(frozen=True)
class ApplicationWorkerError:
    code: str
    phase: str
    message: str
    traceback: str | None = None


@dataclass(frozen=True)
class ApplicationWorkerEvent:
    kind: Literal["progress", "completed", "cancelled", "error", "interrupted"]
    progress: ApplicationProgress | None = None
    result: ApplicationRunResult | None = None
    error: ApplicationWorkerError | None = None


_TERMINAL_EVENTS = frozenset({"completed", "cancelled", "error", "interrupted"})


def _validated_saved_root(request):
    output = request.output_directory
    summary_path = output / "summary.json"
    if not summary_path.is_file():
        return None, None
    try:
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        if report.get("status") != "accepted_numerical_root":
            return None, None
        if isinstance(request.case, LineApplicationCase):
            from ehl_solver.line_application import audit_saved_line_solution
            from ehl_solver.results import load_results

            saved = load_results(output)
            expected = {"type": "classical_line_contact", **asdict(request.case)}
            if saved.case_configuration != expected:
                return None, "saved line case does not match the worker request"
            audit = audit_saved_line_solution(request.case, output / "solution.npz")
            if not audit["numerically_accepted"]:
                return None, "saved line state failed independent numerical qualification"
            report["independent_audit"] = audit
            return (request.case, report, audit), None
        case, root, report = load_run(output)
        if case != request.case:
            return None, "saved case does not match the worker request"
        audit = audit_root(case, root)
        if not audit["numerically_accepted"]:
            return None, "saved state failed independent numerical qualification"
        report["independent_audit"] = audit
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return (case, report, audit), None


def _requalify_uncommitted_solution(request):
    if isinstance(request.case, LineApplicationCase):
        return None, None
    output = request.output_directory
    summary_path = output / "summary.json"
    state_path = output / "solution.npz"
    if not summary_path.is_file() or not state_path.is_file():
        return None, None
    try:
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            not isinstance(report, dict)
            or report.get("status") != "running"
            or report.get("case") != clean_json(asdict(request.case))
        ):
            return None, None
        root = _load_root_archive(request.case, state_path)
        audit = audit_root(request.case, root)
        if not audit["numerically_accepted"]:
            return None, "saved solution archive failed independent CPU qualification"
        report.update(
            status="accepted_numerical_root",
            independent_audit=audit,
            state_sha256=digest(state_path),
            worker_recovery={
                "status": "accepted_root_requalified_from_solution_archive",
                "history_audit_available": "history_audit" in report,
                "postprocessing_complete": bool(report.get("run_summary_figure")),
            },
        )
        try:
            write_markdown(output, report)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            report["worker_recovery"]["report_error"] = f"{type(exc).__name__}: {exc}"
        atomic_write_text(
            summary_path,
            json.dumps(clean_json(report), indent=2, allow_nan=False),
        )
        write_result_manifest(output)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return (report, audit), None


def _is_final_nonaccepted_run(request):
    summary_path = request.output_directory / "summary.json"
    if not summary_path.is_file():
        return False
    try:
        report = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if (
        not isinstance(report, dict)
        or report.get("case") != _case_values(request.case)
        or report.get("status") not in {"cancelled", "rejected"}
    ):
        return False
    audit = report.get("independent_audit", {})
    if isinstance(audit, dict) and audit.get("numerically_accepted") is True:
        return False
    if report["status"] == "cancelled":
        return not (request.output_directory / "solution.npz").exists() and (
            "state_sha256" not in report
        )
    return True


def _case_values(case):
    values = clean_json(asdict(case))
    if isinstance(case, LineApplicationCase):
        return {"type": "classical_line_contact", **values}
    return values


def _mark_interrupted_artifacts(request, message):
    output = request.output_directory
    if not output.is_dir():
        return
    recovered, recovery_error = _validated_saved_root(request)
    if recovered is not None:
        return
    uncommitted, uncommitted_error = _requalify_uncommitted_solution(request)
    if uncommitted is not None:
        return
    if recovery_error is None:
        recovery_error = uncommitted_error
    if _is_final_nonaccepted_run(request):
        return
    if recovery_error:
        message = f"{message} Accepted-root recovery failed: {recovery_error}"

    summary_path = output / "summary.json"
    try:
        report = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        report = {}
    if not isinstance(report, dict):
        report = {}
    report.setdefault("case", _case_values(request.case))
    report["status"] = "interrupted"
    report["failure_reason"] = message
    report["worker"] = {"status": "terminated", "accepted_root_recovered": False}
    report.pop("state_sha256", None)
    report.pop("independent_audit", None)
    report.pop("history_audit", None)
    atomic_write_text(
        summary_path,
        json.dumps(clean_json(report), indent=2, allow_nan=False),
    )
    if isinstance(request.case, LineApplicationCase):
        (output / "report.md").write_text(
            f"# Classical line-contact run\n\nStatus: interrupted\n\n{message}\n",
            encoding="utf-8",
        )
    else:
        write_failure_markdown(output, report)
    write_result_manifest(output)


def _worker_entry(request, cancellation_event, events):
    def publish_progress(progress):
        events.put(ApplicationWorkerEvent("progress", progress=progress))

    preflight = None
    try:
        preflight = preflight_run(request)
        result = run_application(
            request,
            progress_callback=publish_progress,
            cancellation_requested=cancellation_event.is_set,
        )
    except ApplicationError as exc:
        if exc.phase != "preflight":
            _mark_interrupted_artifacts(request, str(exc))
        events.put(
            ApplicationWorkerEvent(
                "error",
                error=ApplicationWorkerError(
                    code=exc.code,
                    phase=exc.phase,
                    message=str(exc),
                ),
            )
        )
    except Exception as exc:
        if preflight is not None:
            _mark_interrupted_artifacts(
                request, f"{type(exc).__name__}: {exc}"
            )
        events.put(
            ApplicationWorkerEvent(
                "error",
                error=ApplicationWorkerError(
                    code="worker_failed",
                    phase="worker",
                    message=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc(),
                ),
            )
        )
    else:
        kind = "cancelled" if result.status == "cancelled" else "completed"
        events.put(ApplicationWorkerEvent(kind, result=result))


class ApplicationWorker:
    """Manage one isolated application run and its cancellation lifecycle.

    The process uses the portable ``spawn`` start method. ``cancel`` waits for
    cooperative cancellation, then applies bounded terminate/kill fallbacks.
    Events received while waiting remain available through ``poll_event``.
    """

    def __init__(
        self,
        request: ApplicationRunRequest,
        *,
        cancellation_grace_seconds: float = 30.0,
        termination_grace_seconds: float = 3.0,
        kill_grace_seconds: float = 3.0,
    ):
        if not isinstance(request, ApplicationRunRequest):
            raise TypeError("request must be an ApplicationRunRequest")
        for name, value in (
            ("cancellation_grace_seconds", cancellation_grace_seconds),
            ("termination_grace_seconds", termination_grace_seconds),
            ("kill_grace_seconds", kill_grace_seconds),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number")

        self.request = request
        self._preflight = preflight_run(request)
        self._cancellation_grace_seconds = float(cancellation_grace_seconds)
        self._termination_grace_seconds = float(termination_grace_seconds)
        self._kill_grace_seconds = float(kill_grace_seconds)
        self._context = multiprocessing.get_context("spawn")
        self._events = self._context.Queue()
        self._cancellation_event = self._context.Event()
        self._process = self._context.Process(
            target=_worker_entry,
            args=(request, self._cancellation_event, self._events),
            name="ehl-solver-application-worker",
        )
        self._pending_events = deque()
        self._started = False
        self._closed = False
        self._terminal_event = None
        self._cancel_requested_at = None

    @property
    def is_alive(self) -> bool:
        return self._started and not self._closed and self._process.is_alive()

    def start(self) -> None:
        if self._started:
            raise RuntimeError("application worker has already been started")
        try:
            self._process.start()
        except (OSError, RuntimeError) as exc:
            self._release_unstarted_resources()
            raise ApplicationError(
                "worker_start_failed",
                "worker",
                str(exc),
                output_directory=self.request.output_directory,
                preflight=self._preflight,
            ) from exc
        self._started = True

    def poll_event(self, timeout: float = 0.0) -> ApplicationWorkerEvent | None:
        if not self._started:
            raise RuntimeError("application worker has not been started")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise ValueError("timeout must be a finite non-negative number")
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be a finite non-negative number")
        self._force_cancel_if_due()
        if self._pending_events:
            return self._pending_events.popleft()
        if self._terminal_event is not None or self._closed:
            return None

        wait_timeout = float(timeout)
        if self._cancel_requested_at is not None:
            remaining = (
                self._cancel_requested_at
                + self._cancellation_grace_seconds
                - time.monotonic()
            )
            wait_timeout = min(wait_timeout, max(0.0, remaining))
        try:
            event = self._events.get(timeout=wait_timeout)
        except queue.Empty:
            if self._process.is_alive():
                self._force_cancel_if_due()
                if self._pending_events:
                    return self._pending_events.popleft()
                return None
            self._drain_queued_events()
            if self._pending_events:
                return self._pending_events.popleft()
            return self._recover_worker_exit(cancel_requested=self._cancellation_event.is_set())
        except (EOFError, OSError):
            if self._process.is_alive():
                raise
            return self._recover_worker_exit(cancel_requested=self._cancellation_event.is_set())

        self._record_terminal_event(event)
        return event

    def cancel(self) -> None:
        """Request cooperative cancellation and force-stop only after bounded waits."""
        if not self._started:
            raise RuntimeError("application worker has not been started")
        if self._terminal_event is not None or self._closed:
            return

        self.request_cancel()
        deadline = self._cancel_requested_at + self._cancellation_grace_seconds
        while self._process.is_alive() and time.monotonic() < deadline:
            timeout = min(0.1, max(0.0, deadline - time.monotonic()))
            try:
                event = self._events.get(timeout=timeout)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                if self._process.is_alive():
                    continue
                break
            self._pending_events.append(event)
            if event.kind in _TERMINAL_EVENTS:
                self._record_terminal_event(event)
                return

        forced_termination = self._process.is_alive()
        if forced_termination:
            self._terminate_with_fallback()

        if not forced_termination:
            self._drain_queued_events()
        if self._terminal_event is None:
            self._pending_events.append(
                self._recover_worker_exit(cancel_requested=True)
            )

    def request_cancel(self) -> None:
        """Request cancellation without blocking; continue polling for its event."""
        if not self._started:
            raise RuntimeError("application worker has not been started")
        if self._terminal_event is not None or self._closed:
            return
        if self._cancel_requested_at is None:
            self._cancel_requested_at = time.monotonic()
            self._cancellation_event.set()

    def close(self) -> None:
        if self._closed:
            return
        if self._started and self._process.is_alive():
            self.cancel()
        if self._started and self._terminal_event is None:
            self._pending_events.append(
                self._recover_worker_exit(
                    cancel_requested=self._cancellation_event.is_set()
                )
            )
        self._release_resources()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.close()

    def _record_terminal_event(self, event):
        if event.kind not in _TERMINAL_EVENTS:
            return
        self._terminal_event = event
        self._join_and_release()

    def _force_cancel_if_due(self):
        if (
            self._cancel_requested_at is None
            or self._terminal_event is not None
            or self._closed
            or not self._process.is_alive()
            or time.monotonic()
            < self._cancel_requested_at + self._cancellation_grace_seconds
        ):
            return
        self._terminate_with_fallback()
        event = self._recover_worker_exit(cancel_requested=True)
        self._pending_events.append(event)

    def _join_and_release(self):
        if self._closed:
            return
        if self._process.is_alive():
            self._process.join(timeout=self._termination_grace_seconds)
        if self._process.is_alive():
            self._terminate_with_fallback()
        self._release_resources()

    def _terminate_with_fallback(self):
        if not self._process.is_alive():
            return
        self._process.terminate()
        self._process.join(timeout=self._termination_grace_seconds)
        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=self._kill_grace_seconds)
        if self._process.is_alive():
            raise ApplicationError(
                "worker_termination_failed",
                "worker",
                "Worker remained alive after terminate and kill timeouts.",
                output_directory=self.request.output_directory,
                preflight=self._preflight,
            )

    def _drain_queued_events(self):
        while self._terminal_event is None:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                break
            except (EOFError, OSError):
                break
            self._pending_events.append(event)
            if event.kind in _TERMINAL_EVENTS:
                self._terminal_event = event
                break
        if self._terminal_event is not None:
            self._join_and_release()

    def _recover_worker_exit(self, *, cancel_requested):
        if self._terminal_event is not None:
            return self._terminal_event

        recovered, recovery_error = self._recover_accepted_result()
        if recovered is None:
            recovered, uncommitted_error = self._recover_uncommitted_accepted_root()
            if recovery_error is None:
                recovery_error = uncommitted_error
        if recovered is not None:
            event = ApplicationWorkerEvent("completed", result=recovered)
        else:
            final_result = None
            statuses = (
                ("cancelled", "rejected") if cancel_requested else ("rejected", "cancelled")
            )
            for status in statuses:
                final_result = self._recover_final_nonaccepted_result(status)
                if final_result is not None:
                    break
            if final_result is not None:
                kind = "cancelled" if final_result.status == "cancelled" else "completed"
                event = ApplicationWorkerEvent(kind, result=final_result)
                self._terminal_event = event
                self._join_and_release()
                return event
            message = (
                "Worker was terminated after cancellation without a qualified root."
                if cancel_requested
                else f"Worker exited without a terminal event (exit code {self._process.exitcode})."
            )
            if recovery_error:
                message = f"{message} Accepted-root recovery failed: {recovery_error}"
            self._mark_interrupted(message)
            kind = "interrupted" if cancel_requested else "error"
            event = ApplicationWorkerEvent(
                kind,
                error=ApplicationWorkerError(
                    code="worker_terminated" if cancel_requested else "worker_exited",
                    phase="worker",
                    message=message,
                ),
            )

        self._terminal_event = event
        self._join_and_release()
        return event

    def _recover_final_nonaccepted_result(self, status):
        output = self.request.output_directory
        summary_path = output / "summary.json"
        if not summary_path.is_file():
            return None
        try:
            report = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            not isinstance(report, dict)
            or report.get("status") != status
            or report.get("case") != _case_values(self.request.case)
        ):
            return None
        audit = report.get("independent_audit")
        if isinstance(audit, dict) and audit.get("numerically_accepted") is True:
            return None
        solution_path = output / "solution.npz"
        if status == "cancelled" and (
            solution_path.exists() or "state_sha256" in report
        ):
            return None
        report_path = output / "report.md"
        if not report_path.exists():
            if isinstance(self.request.case, LineApplicationCase):
                report_path.write_text(
                    f"# Classical line-contact run\n\nStatus: {status}\n",
                    encoding="utf-8",
                )
            else:
                write_failure_markdown(output, report)
        write_result_manifest(output)
        return ApplicationRunResult(
            schema_version=1,
            case=self.request.case,
            status=status,
            accepted=False,
            output_directory=output,
            report_path=report_path,
            summary_path=summary_path,
            solution_path=solution_path if solution_path.is_file() else None,
            independent_audit=audit,
            report=report,
            preflight=self._preflight,
        )

    def _recover_accepted_result(self):
        recovered, error = _validated_saved_root(self.request)
        if recovered is None:
            return None, error
        case, report, audit = recovered
        output = self.request.output_directory
        report["worker_recovery"] = {
            "status": "accepted_root_requalified_after_worker_exit",
            "postprocessing_complete": bool(report.get("run_summary_figure")),
        }
        if not isinstance(case, LineApplicationCase):
            try:
                write_markdown(output, report)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                report["worker_recovery"]["report_error"] = f"{type(exc).__name__}: {exc}"
        atomic_write_text(
            output / "summary.json",
            json.dumps(clean_json(report), indent=2, allow_nan=False),
        )
        write_result_manifest(output)
        result = ApplicationRunResult(
            schema_version=1,
            case=case,
            status="accepted_numerical_root",
            accepted=True,
            output_directory=output,
            report_path=output / "report.md",
            summary_path=output / "summary.json",
            solution_path=output / "solution.npz",
            independent_audit=audit,
            report=report,
            preflight=self._preflight,
        )
        return result, None

    def _recover_uncommitted_accepted_root(self):
        recovered, error = _requalify_uncommitted_solution(self.request)
        if recovered is None:
            return None, error
        report, audit = recovered
        output = self.request.output_directory
        result = ApplicationRunResult(
            schema_version=1,
            case=self.request.case,
            status="accepted_numerical_root",
            accepted=True,
            output_directory=output,
            report_path=output / "report.md",
            summary_path=output / "summary.json",
            solution_path=output / "solution.npz",
            independent_audit=audit,
            report=report,
            preflight=self._preflight,
        )
        return result, None

    def _mark_interrupted(self, message):
        _mark_interrupted_artifacts(self.request, message)

    def _release_unstarted_resources(self):
        self._events.close()
        self._events.join_thread()
        self._closed = True

    def _release_resources(self):
        if self._closed:
            return
        if self._started and self._process.is_alive():
            raise RuntimeError("cannot release resources while worker is alive")
        if self._started:
            self._process.close()
        self._events.close()
        self._events.join_thread()
        self._closed = True
