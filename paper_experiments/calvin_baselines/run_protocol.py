#!/usr/bin/env python3
"""Launch one frozen CALVIN paper-baseline run and capture provenance."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any


HERE = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = HERE / "protocol.json"


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    bootstrap_args, _ = bootstrap.parse_known_args()
    protocol = load_json(bootstrap_args.protocol)
    methods = sorted(protocol["methods"])
    reparsed = argparse.ArgumentParser(description=__doc__)
    reparsed.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    reparsed.add_argument("--workspace", type=Path, default=HERE.parents[2])
    reparsed.add_argument("--method", choices=methods)
    reparsed.add_argument("--model-seed")
    reparsed.add_argument("--num-sequences", type=int)
    reparsed.add_argument("--sequence-seed", type=int)
    reparsed.add_argument("--dry-run", action="store_true")
    reparsed.add_argument("--preflight", action="store_true")
    reparsed.add_argument("--overwrite", action="store_true")
    reparsed.add_argument("--skip-memory", action="store_true")
    reparsed.add_argument(
        "--allow-shared-gpu",
        action="store_true",
        help="Permit a smoke test on a busy GPU; never use for paper measurements.",
    )
    return reparsed.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def resolve(workspace: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else workspace / path


def git_revision(path: Path) -> dict[str, Any]:
    try:
        root = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"], text=True
        ).strip()
        revision = subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", root, "status", "--porcelain"], text=True
            ).strip()
        )
        return {"root": root, "revision": revision, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"root": str(path), "revision": None, "dirty": None}


def file_identity(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    if not path.exists():
        return {"path": str(path), "exists": False}
    stat = path.stat()
    identity: dict[str, Any] = {
        "path": str(path.resolve()),
        "exists": True,
        "kind": "directory" if path.is_dir() else "file",
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if path.is_file() and stat.st_size <= 32 * 1024 * 1024:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        identity["sha256"] = digest.hexdigest()
    return identity


def choose_seed(method: dict[str, Any], requested: str | None) -> tuple[str, str | None]:
    seeds = method.get("model_seeds", {"official": None})
    if requested is not None:
        if requested not in seeds:
            raise SystemExit(f"Unknown model seed {requested!r}; choose one of {sorted(seeds)}")
        return requested, seeds[requested]
    if len(seeds) != 1:
        raise SystemExit(f"--model-seed is required; choose one of {sorted(seeds)}")
    key = next(iter(seeds))
    return key, seeds[key]


def quote(command: list[str]) -> str:
    return shlex.join(command)


def gpu_processes(gpu: int) -> list[dict[str, str]]:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu}",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    processes = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",", 2)]
        if len(fields) == 3:
            processes.append({"pid": fields[0], "name": fields[1], "used_memory_mib": fields[2]})
    return processes


def wait_for_gpu_idle(gpu: int, timeout: float = 60.0) -> bool:
    """Wait for CUDA/NVML to drop processes terminated by the prior run."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not gpu_processes(gpu):
            return True
        time.sleep(0.5)
    return not gpu_processes(gpu)


def wait_for_port(process: subprocess.Popen[Any], host: str, port: int, timeout: int = 900) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Policy server exited early with code {process.returncode}")
        try:
            with socket.create_connection((host, port), timeout=1):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError(f"Policy server did not listen on {host}:{port} within {timeout}s")


class MemoryMonitor:
    """Poll total compute memory on an otherwise exclusive evaluation GPU."""

    def __init__(self, gpu: int, output: Path):
        self.gpu = gpu
        self.output = output
        self.samples: list[dict[str, Any]] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> dict[str, Any]:
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.output.write_text(json.dumps(self.samples, indent=2) + "\n")
        values = [sample["used_memory_mib"] for sample in self.samples if sample["used_memory_mib"] is not None]
        return {
            "measurement": "total used memory on evaluation GPU; requires exclusive GPU",
            "gpu": self.gpu,
            "samples": len(self.samples),
            "peak_used_memory_mib": max(values) if values else None,
        }

    def _run(self) -> None:
        while not self.stop_event.is_set():
            value = None
            try:
                output = subprocess.check_output(
                    [
                        "nvidia-smi",
                        f"--id={self.gpu}",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                value = int(output.strip().splitlines()[0])
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass
            self.samples.append(
                {"time_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "used_memory_mib": value}
            )
            self.stop_event.wait(1)


def preflight(protocol: dict[str, Any], workspace: Path) -> int:
    required = {
        "workspace": workspace,
        "dataset": resolve(workspace, protocol["dataset"]),
        "evaluator": resolve(workspace, protocol["paths"]["evaluator"]),
        "server": resolve(workspace, protocol["paths"]["server"]),
    }
    failures = 0
    for label, path in required.items():
        ok = bool(path and path.exists())
        print(f"{'OK' if ok else 'MISSING':7} {label:12} {path}")
        failures += int(not ok)
    for name, method in protocol["methods"].items():
        for seed, checkpoint in method.get("model_seeds", {}).items():
            if checkpoint is None:
                continue
            path = resolve(workspace, checkpoint)
            ok = bool(path and path.exists())
            print(f"{'OK' if ok else 'MISSING':7} {name}:{seed} {path}")
            failures += int(not ok)
        if method["kind"] == "calvin_native":
            for key in ("train_folder", "checkpoint"):
                path = resolve(workspace, method[key])
                ok = bool(path and path.exists())
                print(f"{'OK' if ok else 'MISSING':7} {name}:{key} {path}")
                failures += int(not ok)
    for executable in ("conda", "git"):
        ok = shutil.which(executable) is not None
        print(f"{'OK' if ok else 'MISSING':7} executable   {executable}")
        failures += int(not ok)
    return failures


def main() -> int:
    args = parse_args()
    protocol = load_json(args.protocol)
    workspace = args.workspace.expanduser().resolve()
    if args.preflight:
        return 1 if preflight(protocol, workspace) else 0
    if args.method is None:
        raise SystemExit("--method is required unless --preflight is used")

    method = protocol["methods"][args.method]
    model_seed, checkpoint_value = choose_seed(method, args.model_seed)
    num_sequences = args.num_sequences or int(protocol["num_sequences"])
    sequence_seed = (
        int(args.sequence_seed)
        if args.sequence_seed is not None
        else int(protocol["official_sequence_seed"])
    )
    run_id = f"{args.method}__model-seed-{model_seed}__n-{num_sequences}"
    results_root = resolve(workspace, protocol["paths"]["results_root"])
    assert results_root is not None
    run_dir = results_root / run_id
    if run_dir.exists() and any(run_dir.iterdir()) and not (args.overwrite or args.dry_run):
        raise SystemExit(f"Run directory is not empty: {run_dir}; use --overwrite intentionally")
    run_dir.mkdir(parents=True, exist_ok=True)

    evaluator = resolve(workspace, protocol["paths"]["evaluator"])
    server = resolve(workspace, protocol["paths"]["server"])
    dataset = resolve(workspace, protocol["dataset"])
    checkpoint = resolve(workspace, checkpoint_value)
    policy_env = protocol["environments"]["policy"]
    calvin_env = protocol["environments"]["calvin"]
    gpu = int(protocol["gpu"])

    manifest: dict[str, Any] = {
        "status": "planned" if args.dry_run else "running",
        "protocol_version": protocol["protocol_version"],
        "run_id": run_id,
        "method": args.method,
        "description": method["description"],
        "model_seed": model_seed,
        "official_sequence_seed": protocol["official_sequence_seed"],
        "sequence_seed_used": sequence_seed,
        "num_sequences": num_sequences,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol": file_identity(args.protocol.resolve()),
        "evaluator": file_identity(evaluator),
        "server": file_identity(server) if method["kind"] == "server" else None,
        "checkpoint": file_identity(checkpoint),
        "repositories": {
            "benchmark": git_revision(HERE),
            "calvin": git_revision(workspace / "calvin"),
            "openvla_oft": git_revision(workspace / "openvla-oft"),
        },
    }

    client_command = [
        "conda", "run", "--no-capture-output", "-n", calvin_env,
        "python", "-u", str(evaluator), "--dataset_path", str(dataset),
        "--eval_log_dir", str(run_dir), "--device", str(gpu),
        "--num_sequences", str(num_sequences), "--sequence_seed", str(sequence_seed),
    ]
    server_command: list[str] | None = None
    server_environment: dict[str, str] = {}
    client_environment: dict[str, str] = {
        key: str(value)
        for key, value in method.get("client_environment", {}).items()
    }

    if method["kind"] == "server":
        client_command.append("--custom_model")
        server_environment.update(protocol["fixed_policy_settings"])
        server_environment.update(method.get("environment", {}))
        server_environment = {
            key: str(checkpoint) if value == "__MODEL_CHECKPOINT__" else value
            for key, value in server_environment.items()
        }
        server_environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if method.get("base_checkpoint"):
            server_environment["OPENVLA_CHECKPOINT"] = method["base_checkpoint"]
            server_environment["OPENVLA_COMPONENT_CHECKPOINT"] = str(checkpoint)
        else:
            server_environment["OPENVLA_CHECKPOINT"] = (
                str(checkpoint)
                if server_environment.get("CALVIN_NATIVE_POLICY") == "1"
                else method["checkpoint"]
            )
        if checkpoint_value and "CALVIN_ADAPTER_PATH" not in method.get("environment", {}):
            server_environment["CALVIN_ADAPTER_PATH"] = str(checkpoint)
        server_command = [
            "conda", "run", "--no-capture-output", "-n", policy_env,
            "python", "-u", str(server),
        ]
    else:
        client_command.extend(
            [
                "--train_folder", str(resolve(workspace, method["train_folder"])),
                "--checkpoint", str(resolve(workspace, method["checkpoint"])),
            ]
        )

    manifest["commands"] = {
        "server": quote(server_command) if server_command else None,
        "client": quote(client_command),
    }
    manifest["server_environment"] = server_environment
    manifest["client_environment"] = client_environment
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["commands"], indent=2))
    if args.dry_run:
        return 0

    existing_gpu_processes = gpu_processes(gpu)
    manifest["preexisting_gpu_processes"] = existing_gpu_processes
    if existing_gpu_processes and not args.allow_shared_gpu:
        manifest["status"] = "blocked_busy_gpu"
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        details = ", ".join(
            f"pid={item['pid']} {item['name']} ({item['used_memory_mib']} MiB)"
            for item in existing_gpu_processes
        )
        raise SystemExit(
            "GPU is already in use; refusing a confounded paper run. "
            f"Existing processes: {details}. Use --allow-shared-gpu only for a smoke test."
        )

    monitor = None if args.skip_memory else MemoryMonitor(gpu, run_dir / "gpu_memory_samples.json")
    server_process: subprocess.Popen[Any] | None = None
    server_log = None
    return_code = 1
    try:
        if monitor:
            monitor.start()
        if server_command:
            server_log = (run_dir / "server.log").open("w")
            environment = os.environ.copy()
            environment.update(server_environment)
            server_process = subprocess.Popen(
                server_command,
                cwd=workspace / "openvla-oft",
                env=environment,
                stdout=server_log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            wait_for_port(server_process, "127.0.0.1", 8008)
        with (run_dir / "evaluation.log").open("w") as evaluation_log:
            completed = subprocess.run(
                client_command,
                cwd=workspace / "calvin",
                env={
                    **os.environ,
                    "CALVIN_SAVE_VIDEO": "0",
                    **client_environment,
                },
                stdout=evaluation_log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        return_code = completed.returncode
    finally:
        if server_process is not None and server_process.poll() is None:
            # ``conda run`` creates a wrapper process whose Python child owns the
            # CUDA context. Terminating only the wrapper can leave that child
            # alive, blocking the next paper run. The server is launched in its
            # own session above, so clean up the complete process group.
            os.killpg(server_process.pid, signal.SIGTERM)
            try:
                server_process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server_process.pid, signal.SIGKILL)
                server_process.wait()
        # CUDA process accounting can lag process exit briefly. Without this
        # barrier, the next exclusive paper run may see the just-terminated
        # server and incorrectly report a busy GPU.
        gpu_released = wait_for_gpu_idle(gpu)
        if server_log is not None:
            server_log.close()
        memory = monitor.stop() if monitor else None
        manifest["status"] = "complete" if return_code == 0 else "failed"
        manifest["return_code"] = return_code
        manifest["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        manifest["memory"] = memory
        manifest["gpu_released_after_cleanup"] = gpu_released
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{manifest['status']}: {run_dir}")
    return return_code


if __name__ == "__main__":
    sys.exit(main())
