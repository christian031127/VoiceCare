"""Start the VoiceCare model, API, and React development server."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Final
from urllib.error import URLError
from urllib.request import urlopen


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
MODEL_PATH: Final[Path] = PROJECT_ROOT / "cognitive_load_model.pkl"
TRAINING_SCRIPT: Final[Path] = PROJECT_ROOT / "03_cognitive_load_baseline.py"
FRONTEND_ROOT: Final[Path] = PROJECT_ROOT / "frontend"
BACKEND_URL: Final[str] = "http://127.0.0.1:8000"
FRONTEND_URL: Final[str] = "http://127.0.0.1:5173"
BACKEND_STARTUP_TIMEOUT: Final[float] = 30.0


def command_environment() -> dict[str, object]:
    """Return platform-specific subprocess options for isolated process groups."""
    if os.name == "nt":
        return {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP,
        }
    return {"start_new_session": True}


def run_training() -> None:
    """Train the model when the saved artifact is missing."""
    if MODEL_PATH.is_file():
        print(f"[ready] Model found: {MODEL_PATH.name}")
        return

    if not TRAINING_SCRIPT.is_file():
        raise FileNotFoundError(f"Training script not found: {TRAINING_SCRIPT}")

    print("[setup] Model not found; training the cognitive-load classifier...")
    subprocess.run(
        [sys.executable, str(TRAINING_SCRIPT)],
        cwd=PROJECT_ROOT,
        check=True,
    )
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"Training completed without creating the expected model: {MODEL_PATH}"
        )
    print(f"[ready] Model saved: {MODEL_PATH.name}")


def start_process(
    command: list[str], cwd: Path, label: str
) -> subprocess.Popen[bytes]:
    """Start a long-running development process in its own process group."""
    platform_options = command_environment()
    print(f"[start] {label}: {' '.join(command)}")
    return subprocess.Popen(command, cwd=cwd, **platform_options)


def stop_process(process: subprocess.Popen[bytes], label: str) -> None:
    """Stop a process group, escalating to terminate if it does not exit."""
    if process.poll() is not None:
        return

    print(f"[stop] Stopping {label}...")
    if os.name == "nt":
        process.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        os.killpg(process.pid, signal.SIGTERM)

    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        print(f"[stop] {label} did not exit gracefully; terminating it.")
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def backend_is_ready() -> bool:
    """Return whether an already-running VoiceCare backend can be reused."""
    try:
        with urlopen(f"{BACKEND_URL}/health", timeout=1) as response:
            return response.status == 200
    except (OSError, URLError):
        return False


def wait_for_backend(process: subprocess.Popen[bytes]) -> None:
    """Wait until the newly started API is ready, or report its startup failure."""
    deadline = time.monotonic() + BACKEND_STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        exit_code = process.poll()
        if exit_code is not None:
            raise RuntimeError(
                "FastAPI backend exited during startup with code "
                f"{exit_code}. See the backend error output above."
            )
        if backend_is_ready():
            print(f"[ready] FastAPI backend responding at {BACKEND_URL}")
            return
        time.sleep(0.25)
    raise TimeoutError(
        f"FastAPI backend did not become ready at {BACKEND_URL} "
        f"within {BACKEND_STARTUP_TIMEOUT:.0f} seconds."
    )


def main() -> int:
    """Launch and supervise the VoiceCare development services."""
    processes: list[tuple[str, subprocess.Popen[bytes]]] = []
    shutdown_requested = False
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def request_shutdown(_signum: int, _frame: object) -> None:
        nonlocal shutdown_requested
        shutdown_requested = True

    signal.signal(signal.SIGINT, request_shutdown)
    try:
        run_training()

        if backend_is_ready():
            print(f"[ready] FastAPI backend already running at {BACKEND_URL}")
        else:
            backend = start_process(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "backend.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8000",
                ],
                PROJECT_ROOT,
                "FastAPI backend",
            )
            processes.append(("FastAPI backend", backend))
            wait_for_backend(backend)

        npm = "npm.cmd" if os.name == "nt" else "npm"
        frontend = start_process(
            [npm, "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173"],
            FRONTEND_ROOT,
            "React frontend",
        )
        processes.append(("React frontend", frontend))

        print("\nVoiceCare is running.")
        print(f"  Frontend: {FRONTEND_URL}")
        print(f"  Backend:  {BACKEND_URL}")
        print(f"  API docs: {BACKEND_URL}/docs")
        print("\nPress Ctrl+C to stop both services.\n")

        while True:
            time.sleep(1)
            if shutdown_requested:
                print("\n\n[shutdown] Ctrl+C received.")
                return 0
            for label, process in processes:
                exit_code = process.poll()
                if exit_code is not None:
                    raise RuntimeError(
                        f"{label} exited unexpectedly with code {exit_code}. "
                        "Check the service output above for the underlying error."
                    )
    except KeyboardInterrupt:
        print("\n\n[shutdown] Ctrl+C received.")
        return 0
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)
        for label, process in reversed(processes):
            stop_process(process, label)
        print("[shutdown] VoiceCare services stopped.")


if __name__ == "__main__":
    raise SystemExit(main())
