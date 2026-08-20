#!/usr/bin/env python3
"""Run the maintained C608 absolute geometric-pitch workflow.

The bundled ``case_template`` is used by default, or
``C608_TEMPLATE_CASE_DIRECTORY`` may select another complete case. The
template is never modified. Every trial starts from the pristine source STL.

Requested angle convention
--------------------------
The supplied C608 STL already contains +2.15 degrees of geometric incidence.
For a requested absolute target angle ``alpha``, this script applies

    STL rotation = alpha - 2.15 degrees

about the spanwise +y axis through the documented nose datum (0, 0, 0).  Thus
the default 0.00--4.95 degree grid applies -2.15--+2.80 degrees of rotation in
100 trials.  The operation is never cumulative: every case starts from the
same pristine ``constant/triSurface/c608.stl``.

The NASA geometry README calls the embedded 2.15 degrees design incidence and
recommends simulations at zero flow AoA with the STL unchanged. Consequently,
this requested workflow is recorded as an *absolute geometric-pitch sweep*.
Historical ``AoA`` filenames, environment variables, and schema keys are kept
for compatibility; here they denote target geometric pitch, not a conventional
fixed-geometry flow-AoA method.

Maintained rerun controller
---------------------------
The controller supports a full or non-contiguous rerun. A skewness-only
``checkMesh`` failure is retained as an explicit quality flag instead of
blocking the solve; every other mesh check remains fatal. The default uses the
maintained Tadmor startup and restores baseline Kurganov for production.

Run from an OpenFOAM terminal, or set ``C608_OPENFOAM_BASHRC``:

    python3 simulation/run_c608_aoa.py

This script deliberately has no third-party dependency in its controller.
R/L=1 extraction uses the ``pvpython`` shipped with ParaView.
"""

from __future__ import annotations

import csv
from decimal import Decimal
import atexit
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, NoReturn, Sequence


# ===========================================================================
# USER SETTINGS -- edit this block on each machine
# ===========================================================================

# Selected publication grid. 0.00..4.95 inclusive by 0.05 = 100 trials.
ABSOLUTE_AOA_MIN_DEG = 0.00
ABSOLUTE_AOA_MAX_DEG = 4.95
AOA_INCREMENT_DEG = 0.05

# Contiguous fallback slice, inclusive.  C608_TRIAL_INDICES overrides this
# range for the normal non-contiguous missing-case recovery run.
FIRST_TRIAL_INDEX = int(os.environ.get("C608_FIRST_TRIAL_INDEX", "0"))
LAST_TRIAL_INDEX = int(os.environ.get("C608_LAST_TRIAL_INDEX", "99"))
# Optional comma/space-separated non-contiguous trial selection.  This is the
# normal interface for the missing-case recovery batch.
TRIAL_INDICES_RAW = os.environ.get("C608_TRIAL_INDICES", "")

# The source STL already contains this geometric rotation.  Each applied STL
# rotation is target absolute angle minus this value.
SOURCE_STL_EMBEDDED_PITCH_DEG = 2.15
ROTATION_PIVOT_M = (0.0, 0.0, 0.0)  # documented C608 nose datum

# Solver and time-budget settings. The maintained recovery profile defaults to
# 1.0 s; a future homogeneous 5 s rerun may set C608_END_TIME_S=5.0.
END_TIME_S = float(os.environ.get("C608_END_TIME_S", "1.0"))
WRITE_INTERVAL_S = 0.05
BASELINE_DELTA_T_S = 2.7e-5
BASELINE_MAX_CO = 0.35
BASELINE_MAX_DELTA_T_S = 2.7e-5

# Optional, explicitly fingerprinted negative-temperature startup recovery.
# This is disabled unless requested.  When enabled, every phase must
# land on an exact common-rank checkpoint, and the original baseline controls
# are restored at t=0.05 s before the production portion of the solution.
STARTUP_RECOVERY_RAW = os.environ.get("C608_STARTUP_RECOVERY", "1")
STARTUP_RECOVERY_ENABLED = STARTUP_RECOVERY_RAW == "1"
STARTUP_RECOVERY_PHASES: tuple[dict[str, Any], ...] = (
    {
        "name": "micro_startup",
        "start_time_s": 0.0,
        "end_time_s": 0.001,
        "delta_t_s": 2.7e-7,
        "max_co": 0.01,
        "max_delta_t_s": 2.7e-7,
        "write_interval_s": 0.001,
        "flux_scheme": "Tadmor",
    },
    {
        "name": "startup_ramp",
        "start_time_s": 0.001,
        "end_time_s": 0.01,
        "delta_t_s": 2.7e-6,
        "max_co": 0.10,
        "max_delta_t_s": 2.7e-6,
        "write_interval_s": 0.009,
        "flux_scheme": "Tadmor",
    },
    {
        "name": "baseline_bridge",
        "start_time_s": 0.01,
        "end_time_s": 0.05,
        "delta_t_s": BASELINE_DELTA_T_S,
        "max_co": BASELINE_MAX_CO,
        "max_delta_t_s": BASELINE_MAX_DELTA_T_S,
        "write_interval_s": 0.04,
        "flux_scheme": "baseline_default_Kurganov",
    },
)
BASELINE_FLUX_SCHEME_RESTORED_AT_S = 0.01
WALL_BUDGET_HOURS = float(os.environ.get("C608_WALL_BUDGET_HOURS", "100000"))
MEASURED_SOLVER_SECONDS_PER_CASE = float(
    os.environ.get("C608_MEASURED_SOLVER_SECONDS_PER_CASE", "2400")
)
RESERVED_NON_SOLVER_SECONDS_PER_CASE = 120.0
# Stop launching commands this far before the absolute budget expires, leaving
# time for OpenMPI termination, log flushing, and a clean restart checkpoint.
BATCH_SHUTDOWN_MARGIN_SECONDS = 300.0

# MPI settings.  Keep every MPI rank single-threaded.  Use the same rank count
# as the successful 0.00--4.90 deg campaign; the environment override is for
# the cluster wrapper and does not alter the solver physics.
MPI_RANKS = int(os.environ.get("C608_MPI_RANKS", "10"))
MPI_LAUNCHER = "mpirun"
MPI_EXTRA_ARGUMENTS: tuple[str, ...] = tuple(
    shlex.split(
        os.environ.get(
            "C608_MPI_EXTRA_ARGUMENTS",
            "--bind-to none",
        )
    )
)
ALLOW_MPI_OVERSUBSCRIPTION = False

# Generated cases use an ignored workflow-local root by default.
RUN_DIRECTORY_NAME = os.environ.get(
    "C608_RUN_DIRECTORY_NAME",
    "runs",
)
RUN_ROOT_DIRECTORY = os.environ.get("C608_RUN_ROOT")

# The rotated geometry exceeds the original aircraftRefinement box near the
# ends of this requested sweep.  Expand the same box for every generated case,
# using the union of the full angle grid plus this x/z margin.  No refinement
# level or other meshing control is changed.
AUTO_EXPAND_AIRCRAFT_REFINEMENT = True
AIRCRAFT_REFINEMENT_MARGIN_M = 0.10

# Keep only reconstructed results after a successful case by default.  Set
# True if you need decomposed fields for later continuation.
KEEP_PROCESSOR_DIRECTORIES = False

# Restart policy.  Completed cases are always skipped.  Solver interruptions
# resume from the latest complete time common to every MPI rank.  A case that
# stopped before Mesh OK is not deleted unless this is explicitly enabled.
RESUME_INCOMPLETE_CASES = True
REBUILD_INCOMPLETE_PREMESH_CASES = True
STOP_ON_CASE_FAILURE = False

# Set True to print/write the plan without invoking any OpenFOAM command.
PLAN_ONLY = os.environ.get("C608_PLAN_ONLY", "0") == "1"

# Optional explicit tool locations.  Environment overrides keep this portable
# without editing the controller on each machine.
OPENFOAM_BASHRC: str | None = os.environ.get("C608_OPENFOAM_BASHRC")
PVPYTHON_EXECUTABLE: str | None = os.environ.get("C608_PVPYTHON_EXECUTABLE")

# Optional complete template-case directory. The bundled template is used when
# unset.
TEMPLATE_CASE_DIRECTORY = os.environ.get("C608_TEMPLATE_CASE_DIRECTORY")

# R/L=1 diagnostic.  These are the established local C608/SBPW coordinates.
REFERENCE_LENGTH_M = 27.432
MACH_NUMBER = 1.4
P_INF_PA = 10520.0
R_OVER_L = 1.0
LINE_Y_M = -0.0000254
EQUIVALENT_X_OVER_L_MIN = -0.199572876525
EQUIVALENT_X_OVER_L_MAX = 1.700427123475
LINE_SAMPLE_POINTS = 2401
DIAGNOSTIC_TIMES_S = tuple(
    round(END_TIME_S - WRITE_INTERVAL_S * offset, 12)
    for offset in range(4, -1, -1)
)

# Heuristic waveform-stationarity checks.  This is a temporal R/L=1 diagnostic,
# not mesh convergence, residual convergence, or validation-quality physics.
STATIONARITY_CORRELATION_MIN = 0.999
STATIONARITY_P2P_DRIFT_MAX = 0.01
STATIONARITY_NORMALIZED_RMSE_MAX = 0.01
STATIONARITY_NORMALIZED_MAX_DIFFERENCE_MAX = 0.02
STATIONARITY_MAX_SHIFT_SAMPLES = 2
STATIONARITY_REQUIRED_LATER_TRACES = 3
MAX_SAMPLE_COORDINATE_DIFFERENCE_M = 5.0e-5


# ===========================================================================
# Implementation
# ===========================================================================

SCRIPT_VERSION = "1.4.1-public-source-portable"
CASE_MARKER = ".c608_aoa_case.json"
ROOT_MARKER = ".c608_aoa_sweep_root.json"
AUTOMATION_DIR = "_automation"
NUMBER = r"[-+0-9.eE]+"
ACTIVE_DEADLINE_MONOTONIC: float | None = None


class SweepError(RuntimeError):
    pass


def fail(message: str) -> NoReturn:
    raise SweepError(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")
    os.replace(temporary, path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"could not read JSON {path}: {exc}")
    if not isinstance(value, dict):
        fail(f"expected a JSON object in {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def combined_fingerprint(items: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(items.items()):
        digest.update(key.encode())
        digest.update(b"\0")
        digest.update(value.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def object_fingerprint(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def process_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_root_lock(path: Path) -> None:
    """Acquire one sweep-wide lock, recovering only a provably stale local lock."""
    payload = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "created_utc": utc_now(),
        "script": str(Path(__file__).resolve()),
    }
    for attempt in range(2):
        try:
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            try:
                existing = read_json(path)
            except SweepError:
                existing = {}
            same_host = existing.get("hostname") == socket.gethostname()
            stale = same_host and not process_is_alive(int(existing.get("pid", -1)))
            if stale and attempt == 0:
                path.unlink()
                continue
            fail(
                f"another sweep appears active; lock={path}, owner={existing}. "
                "Do not launch two controllers against one run root."
            )
        else:
            with os.fdopen(descriptor, "w") as stream:
                stream.write(json.dumps(payload, indent=2) + "\n")
            atexit.register(lambda: path.unlink(missing_ok=True))
            return
    fail(f"could not acquire sweep lock {path}")


def time_tag(value: float) -> str:
    return f"{value:.12g}".replace("-", "m").replace(".", "p")


def angle_tag(value: float) -> str:
    sign = "m" if value < 0 else ""
    return sign + f"{abs(value):05.2f}".replace(".", "p")


def build_angle_grid() -> list[float]:
    low = Decimal(str(ABSOLUTE_AOA_MIN_DEG))
    high = Decimal(str(ABSOLUTE_AOA_MAX_DEG))
    step = Decimal(str(AOA_INCREMENT_DEG))
    if step <= 0 or high < low:
        fail("invalid target geometric-pitch grid bounds/increment")
    quotient = (high - low) / step
    if quotient != quotient.to_integral_value():
        fail("target geometric-pitch range must be an exact integer number of increments")
    return [float(low + step * index) for index in range(int(quotient) + 1)]


def read_text(path: Path) -> str:
    try:
        return path.read_text()
    except UnicodeDecodeError as exc:
        fail(f"expected an ASCII file at {path}: {exc}")


def foam_entry(text: str, name: str) -> str:
    match = re.search(rf"(?m)^\s*{re.escape(name)}\s+([^;]+);", text)
    if not match:
        fail(f"missing OpenFOAM entry '{name}'")
    return match.group(1).strip()


def set_foam_entry(text: str, name: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^(\s*{re.escape(name)}\s+)([^;]+)(;)")
    updated, count = pattern.subn(
        lambda match: f"{match.group(1)}{value}{match.group(3)}",
        text,
        count=1,
    )
    if count != 1:
        fail(f"could not set exactly one '{name}' entry")
    return updated


def parse_searchable_box(path: Path, box_name: str) -> tuple[list[float], list[float]]:
    text = read_text(path)
    pattern = re.compile(
        rf"{re.escape(box_name)}\s*\{{\s*type\s+searchableBox\s*;"
        rf"\s*min\s*\(\s*({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*\)\s*;"
        rf"\s*max\s*\(\s*({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*\)\s*;",
        re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        fail(f"could not parse searchableBox '{box_name}' in {path}")
    return ([float(match.group(i)) for i in (1, 2, 3)],
            [float(match.group(i)) for i in (4, 5, 6)])


def set_searchable_box(
    path: Path,
    box_name: str,
    minimum: Sequence[float],
    maximum: Sequence[float],
) -> None:
    text = read_text(path)
    pattern = re.compile(
        rf"({re.escape(box_name)}\s*\{{\s*type\s+searchableBox\s*;"
        rf"\s*min\s*)\(\s*{NUMBER}\s+{NUMBER}\s+{NUMBER}\s*\)(\s*;"
        rf"\s*max\s*)\(\s*{NUMBER}\s+{NUMBER}\s+{NUMBER}\s*\)(\s*;)",
        re.DOTALL,
    )
    min_text = "(" + " ".join(f"{value:.9g}" for value in minimum) + ")"
    max_text = "(" + " ".join(f"{value:.9g}" for value in maximum) + ")"
    updated, count = pattern.subn(
        lambda match: match.group(1) + min_text + match.group(2) + max_text + match.group(3),
        text,
        count=1,
    )
    if count != 1:
        fail(f"could not patch searchableBox '{box_name}' in {path}")
    path.write_text(updated)


def stl_vertices(path: Path) -> list[tuple[float, float, float]]:
    vertices: set[tuple[float, float, float]] = set()
    vertex_re = re.compile(
        rf"^\s*vertex\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*$"
    )
    try:
        with path.open() as stream:
            first = stream.readline()
            if not first.lstrip().startswith("solid"):
                fail(f"{path} is not the expected ASCII STL")
            for line in stream:
                match = vertex_re.match(line)
                if match:
                    vertices.add(tuple(float(match.group(i)) for i in (1, 2, 3)))
    except UnicodeDecodeError:
        fail(f"{path} must be ASCII STL; binary STL is not supported")
    if not vertices:
        fail(f"no vertices found in {path}")
    return sorted(vertices)


def rotate_point(
    point: Sequence[float], angle_deg: float, pivot: Sequence[float]
) -> tuple[float, float, float]:
    """Positive right-hand pitch about +y; a positive angle lowers the tail."""
    theta = math.radians(angle_deg)
    cosine, sine = math.cos(theta), math.sin(theta)
    x, y, z = point
    px, py, pz = pivot
    dx, dy, dz = x - px, y - py, z - pz
    return (
        px + cosine * dx + sine * dz,
        py + dy,
        pz - sine * dx + cosine * dz,
    )


def bounds(points: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    return ([min(point[i] for point in points) for i in range(3)],
            [max(point[i] for point in points) for i in range(3)])


def rotation_union_bounds(
    vertices: Sequence[Sequence[float]], applied_angles: Sequence[float]
) -> tuple[list[float], list[float]]:
    minimum = [math.inf, math.inf, math.inf]
    maximum = [-math.inf, -math.inf, -math.inf]
    for angle in applied_angles:
        for vertex in vertices:
            point = rotate_point(vertex, angle, ROTATION_PIVOT_M)
            for axis in range(3):
                minimum[axis] = min(minimum[axis], point[axis])
                maximum[axis] = max(maximum[axis], point[axis])
    return minimum, maximum


def rotate_ascii_stl(source: Path, destination: Path, angle_deg: float) -> dict[str, Any]:
    vertex_re = re.compile(
        rf"^(\s*vertex\s+)({NUMBER})(\s+)({NUMBER})(\s+)({NUMBER})(\s*)$"
    )
    normal_re = re.compile(
        rf"^(\s*facet\s+normal\s+)({NUMBER})(\s+)({NUMBER})(\s+)({NUMBER})(\s*)$"
    )
    output: list[str] = []
    rotated_vertices: list[tuple[float, float, float]] = []
    vertex_count = 0
    with source.open() as stream:
        first = stream.readline()
        if not first.lstrip().startswith("solid"):
            fail(f"{source} must be an ASCII STL")
        output.append(first.rstrip("\n"))
        for raw in stream:
            line = raw.rstrip("\n")
            vertex_match = vertex_re.match(line)
            if vertex_match:
                point = rotate_point(
                    [float(vertex_match.group(i)) for i in (2, 4, 6)],
                    angle_deg,
                    ROTATION_PIVOT_M,
                )
                rotated_vertices.append(point)
                vertex_count += 1
                output.append(
                    vertex_match.group(1)
                    + f"{point[0]:.12g}{vertex_match.group(3)}"
                    + f"{point[1]:.12g}{vertex_match.group(5)}"
                    + f"{point[2]:.12g}{vertex_match.group(7)}"
                )
                continue
            normal_match = normal_re.match(line)
            if normal_match:
                normal = rotate_point(
                    [float(normal_match.group(i)) for i in (2, 4, 6)],
                    angle_deg,
                    (0.0, 0.0, 0.0),
                )
                magnitude = math.sqrt(sum(value * value for value in normal))
                if magnitude > 0:
                    normal = tuple(value / magnitude for value in normal)
                output.append(
                    normal_match.group(1)
                    + f"{normal[0]:.12g}{normal_match.group(3)}"
                    + f"{normal[1]:.12g}{normal_match.group(5)}"
                    + f"{normal[2]:.12g}{normal_match.group(7)}"
                )
                continue
            output.append(line)
    if vertex_count == 0 or vertex_count % 3:
        fail(f"invalid ASCII STL vertex count in {source}: {vertex_count}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text("\n".join(output) + "\n")
    os.replace(temporary, destination)
    minimum, maximum = bounds(rotated_vertices)
    return {
        "vertex_rows": vertex_count,
        "triangle_count": vertex_count // 3,
        "bounds_m": {"min": minimum, "max": maximum},
        "sha256": sha256(destination),
    }


def template_hashes(template: Path) -> dict[str, str]:
    relative_files = [
        "constant/triSurface/c608.stl",
        "constant/thermophysicalProperties",
        "constant/turbulenceProperties",
        "system/blockMeshDict",
        "system/surfaceFeatureExtractDict",
        "system/snappyHexMeshDict",
        "system/controlDict",
        "system/decomposeParDict",
        "system/fvSchemes",
        "system/fvSolution",
        "0/U",
        "0/p",
        "0/T",
    ]
    missing = [name for name in relative_files if not (template / name).is_file()]
    if missing:
        fail("not a complete C608 template; missing " + ", ".join(missing))
    return {name: sha256(template / name) for name in relative_files}


def source_environment(explicit_bashrc: str | None) -> tuple[dict[str, str], str | None]:
    required = (
        "surfaceCheck", "blockMesh", "surfaceFeatureExtract", "snappyHexMesh",
        "checkMesh", "decomposePar", "rhoCentralFoam", "reconstructPar",
        MPI_LAUNCHER,
    )
    base = dict(os.environ)
    if all(shutil.which(name, path=base.get("PATH")) for name in required):
        return base, None

    candidates: list[Path] = []
    if explicit_bashrc:
        candidates.append(Path(explicit_bashrc).expanduser())
    if os.environ.get("WM_PROJECT_DIR"):
        candidates.append(Path(os.environ["WM_PROJECT_DIR"]) / "etc" / "bashrc")
    candidates.extend(
        [
            Path.home() / "OpenFOAM/OpenFOAM-v2606/etc/bashrc",
            Path.home() / "OpenFOAM/OpenFOAM-v2512/etc/bashrc",
            Path.home() / "OpenFOAM/OpenFOAM-v2506/etc/bashrc",
        ]
    )
    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen or not candidate.is_file():
            continue
        seen.add(candidate)
        command = f"source {shlex.quote(str(candidate))} >/dev/null 2>&1 && env -0"
        completed = subprocess.run(
            ["bash", "-lc", command], capture_output=True, check=False
        )
        if completed.returncode:
            continue
        environment: dict[str, str] = {}
        for item in completed.stdout.split(b"\0"):
            if item and b"=" in item:
                key, value = item.split(b"=", 1)
                environment[key.decode(errors="replace")] = value.decode(errors="replace")
        if all(shutil.which(name, path=environment.get("PATH")) for name in required):
            return environment, str(candidate)
    fail("OpenFOAM tools were not found; use an OpenFOAM terminal or set OPENFOAM_BASHRC")


def tune_environment(environment: dict[str, str]) -> dict[str, str]:
    tuned = dict(environment)
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VTK_SMP_MAX_THREADS",
    ):
        tuned[name] = "1"
    return tuned


def executable_map(environment: dict[str, str]) -> dict[str, str]:
    names = (
        "surfaceCheck", "blockMesh", "surfaceFeatureExtract", "snappyHexMesh",
        "checkMesh", "decomposePar", "rhoCentralFoam", "reconstructPar",
        MPI_LAUNCHER,
    )
    result: dict[str, str] = {}
    for name in names:
        path = shutil.which(name, path=environment.get("PATH"))
        if not path:
            fail(f"missing executable in OpenFOAM environment: {name}")
        result[name] = path
    return result


def find_pvpython(environment: dict[str, str]) -> Path:
    candidates: list[Path] = []
    if PVPYTHON_EXECUTABLE:
        candidates.append(Path(PVPYTHON_EXECUTABLE).expanduser())
    if os.environ.get("PV_PYTHON"):
        candidates.append(Path(os.environ["PV_PYTHON"]).expanduser())
    on_path = shutil.which("pvpython", path=environment.get("PATH"))
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    fail("pvpython was not found; set C608_PVPYTHON_EXECUTABLE")


def run_logged(
    command: Sequence[str],
    case_dir: Path,
    log_path: Path,
    environment: dict[str, str],
    solver_progress: bool = False,
) -> float:
    global ACTIVE_DEADLINE_MONOTONIC
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN:", " ".join(shlex.quote(str(item)) for item in command), flush=True)
    started = time.monotonic()
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [str(item) for item in command],
            cwd=str(case_dir),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        assert process.stdout is not None

        def terminate_process_group() -> None:
            if process.poll() is not None:
                return
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                if process.poll() is None:
                    process.terminate()
            try:
                process.wait(timeout=15.0)
                return
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                if process.poll() is None:
                    process.kill()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass

        stop_watchdog = threading.Event()
        deadline_expired = threading.Event()
        watchdog: threading.Thread | None = None
        prior_signal_handlers: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            def terminate_controller_on_signal(signum: int, _frame: Any) -> NoReturn:
                raise SystemExit(128 + signum)

            for handled_signal in (signal.SIGTERM, signal.SIGHUP):
                prior_signal_handlers[handled_signal] = signal.getsignal(handled_signal)
                signal.signal(handled_signal, terminate_controller_on_signal)
        if ACTIVE_DEADLINE_MONOTONIC is not None:
            def enforce_deadline() -> None:
                remaining = max(0.0, ACTIVE_DEADLINE_MONOTONIC - time.monotonic())
                if stop_watchdog.wait(remaining):
                    return
                deadline_expired.set()
                terminate_process_group()

            watchdog = threading.Thread(target=enforce_deadline, daemon=True)
            watchdog.start()
        last_report = -math.inf
        try:
            for line in process.stdout:
                log.write(line)
                if solver_progress:
                    match = re.match(r"^Time =\s*([-+0-9.eE]+)", line)
                    if match:
                        value = float(match.group(1))
                        if value - last_report >= 0.05 - 1.0e-9:
                            print(f"  solver time {value:.4f} s", flush=True)
                            last_report = value
            return_code = process.wait()
        except BaseException:
            terminate_process_group()
            raise
        finally:
            stop_watchdog.set()
            if watchdog is not None:
                watchdog.join(timeout=1.0)
            for handled_signal, prior_handler in prior_signal_handlers.items():
                signal.signal(handled_signal, prior_handler)
    elapsed = time.monotonic() - started
    if deadline_expired.is_set():
        fail(
            f"absolute batch deadline reached; command was terminated safely; "
            f"resume this case later. log={log_path}"
        )
    if return_code:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-35:])
        fail(f"command failed with status {return_code}; log={log_path}\n{tail}")
    print(f"  completed in {elapsed:.1f} wall seconds", flush=True)
    return elapsed


def update_progress(case_dir: Path, **updates: Any) -> dict[str, Any]:
    path = case_dir / AUTOMATION_DIR / "case_progress.json"
    data = read_json(path) if path.is_file() else {}
    data.update(updates)
    data["updated_utc"] = utc_now()
    atomic_json(path, data)
    return data


def safe_owned_case(
    case_dir: Path,
    template: Path,
    template_fingerprint: str,
    configuration_fingerprint: str,
) -> dict[str, Any]:
    marker = case_dir / CASE_MARKER
    if not marker.is_file():
        fail(f"refusing to modify unrecognized directory {case_dir}; missing {CASE_MARKER}")
    data = read_json(marker)
    if Path(str(data.get("template_case", ""))).resolve() != template.resolve():
        fail(f"case {case_dir} belongs to a different template")
    if data.get("template_fingerprint") != template_fingerprint:
        fail(f"template inputs changed since {case_dir} was created")
    if data.get("configuration_fingerprint") != configuration_fingerprint:
        fail(
            f"sweep configuration changed since {case_dir} was created; "
            "use a new RUN_DIRECTORY_NAME"
        )
    return data


def stage_case(
    template: Path,
    case_dir: Path,
    trial_index: int,
    target_angle: float,
    applied_rotation: float,
    hashes: dict[str, str],
    template_fingerprint: str,
    configuration_fingerprint: str,
    refinement_min: Sequence[float],
    refinement_max: Sequence[float],
) -> dict[str, Any]:
    case_dir.mkdir(parents=True)
    marker = {
        "created_utc": utc_now(),
        "script_version": SCRIPT_VERSION,
        "template_case": str(template.resolve()),
        "template_fingerprint": template_fingerprint,
        "configuration_fingerprint": configuration_fingerprint,
        "trial_index": trial_index,
        "target_absolute_angle_deg": target_angle,
        "source_embedded_pitch_deg": SOURCE_STL_EMBEDDED_PITCH_DEG,
        "applied_stl_rotation_deg": applied_rotation,
        "rotation_axis": "+y through pivot",
        "rotation_pivot_m": list(ROTATION_PIVOT_M),
    }
    atomic_json(case_dir / CASE_MARKER, marker)
    update_progress(case_dir, status="staging", mesh_complete=False)

    shutil.copytree(template / "0", case_dir / "0", copy_function=shutil.copy2)
    shutil.copytree(template / "system", case_dir / "system", copy_function=shutil.copy2)
    shutil.copytree(
        template / "constant",
        case_dir / "constant",
        copy_function=shutil.copy2,
        ignore=shutil.ignore_patterns(
            "polyMesh", "extendedFeatureEdgeMesh", "*.eMesh", "*.vtp", "*.obj", ".DS_Store"
        ),
    )

    # Preserve the exact generated baseline fvSchemes so a temporary startup
    # flux change can be restored byte-for-byte before production.
    baseline_fv_schemes = read_text(case_dir / "system/fvSchemes")
    atomic_text(
        case_dir / AUTOMATION_DIR / "baseline_fvSchemes",
        baseline_fv_schemes,
    )

    source_stl = template / "constant/triSurface/c608.stl"
    case_stl = case_dir / "constant/triSurface/c608.stl"
    geometry = rotate_ascii_stl(source_stl, case_stl, applied_rotation)

    control_path = case_dir / "system/controlDict"
    control = read_text(control_path)
    for name, value in (
        ("startFrom", "startTime"),
        ("startTime", "0"),
        ("endTime", f"{END_TIME_S:.12g}"),
        ("writeInterval", f"{WRITE_INTERVAL_S:.12g}"),
    ):
        control = set_foam_entry(control, name, value)
    control_path.write_text(control)

    decomposition_path = case_dir / "system/decomposeParDict"
    decomposition = set_foam_entry(
        read_text(decomposition_path), "numberOfSubdomains", str(MPI_RANKS)
    )
    decomposition_path.write_text(decomposition)
    set_searchable_box(
        case_dir / "system/snappyHexMeshDict",
        "aircraftRefinement",
        refinement_min,
        refinement_max,
    )

    manifest = {
        **marker,
        "template_hashes": hashes,
        "source_stl_sha256": hashes["constant/triSurface/c608.stl"],
        "rotated_stl": geometry,
        "aircraft_refinement_box_m": {
            "min": list(refinement_min), "max": list(refinement_max)
        },
        "mpi_ranks": MPI_RANKS,
        "end_time_s": END_TIME_S,
        "write_interval_s": WRITE_INTERVAL_S,
        "baseline_fv_schemes_sha256": hashlib.sha256(
            baseline_fv_schemes.encode()
        ).hexdigest(),
        "startup_recovery": {
            "enabled": STARTUP_RECOVERY_ENABLED,
            "phases": list(STARTUP_RECOVERY_PHASES) if STARTUP_RECOVERY_ENABLED else [],
            "baseline_timestep_and_courant_controls_restored_at_s": (
                STARTUP_RECOVERY_PHASES[-1]["start_time_s"]
                if STARTUP_RECOVERY_ENABLED
                else 0.0
            ),
            "full_baseline_controlDict_restored_at_s": (
                STARTUP_RECOVERY_PHASES[-1]["end_time_s"]
                if STARTUP_RECOVERY_ENABLED
                else 0.0
            ),
            "baseline_flux_scheme_restored_at_s": (
                BASELINE_FLUX_SCHEME_RESTORED_AT_S
                if STARTUP_RECOVERY_ENABLED
                else 0.0
            ),
        },
    }
    atomic_json(case_dir / AUTOMATION_DIR / "input_manifest.json", manifest)
    update_progress(case_dir, status="inputs_prepared", input_manifest_complete=True)
    return manifest


def processor_layout_complete(case_dir: Path) -> bool:
    for rank in range(MPI_RANKS):
        processor = case_dir / f"processor{rank}"
        if not (processor / "constant/polyMesh/boundary").is_file():
            return False
        # rho is created by rhoCentralFoam and is not present in the pristine
        # baseline's time-zero fields.
        if not all((processor / "0" / field).is_file() for field in ("p", "U", "T")):
            return False
    return True


def numeric_directories(path: Path) -> list[tuple[float, Path]]:
    found: list[tuple[float, Path]] = []
    if not path.is_dir():
        return found
    for child in path.iterdir():
        if not child.is_dir():
            continue
        try:
            value = float(child.name)
        except ValueError:
            continue
        found.append((value, child))
    return sorted(found)


def latest_common_processor_time(case_dir: Path) -> float:
    common: set[float] | None = None
    for rank in range(MPI_RANKS):
        processor = case_dir / f"processor{rank}"
        if not processor.is_dir():
            return 0.0
        times = {
            round(value, 12)
            for value, directory in numeric_directories(processor)
            if value > 0.0
            and all((directory / field).is_file() for field in ("p", "U", "T", "rho"))
        }
        common = times if common is None else common & times
    return max(common) if common else 0.0


def remove_partial_processor_times(case_dir: Path, checkpoint: float) -> list[str]:
    removed: list[str] = []
    for rank in range(MPI_RANKS):
        processor = case_dir / f"processor{rank}"
        for value, directory in numeric_directories(processor):
            if value > checkpoint + 1.0e-10:
                shutil.rmtree(directory)
                removed.append(str(directory.relative_to(case_dir)))
    return removed


def solver_phase_text(
    text: str,
    *,
    start_time: float,
    end_time: float,
    write_interval: float,
    delta_t: float,
    max_co: float,
    max_delta_t: float,
) -> str:
    for name, value in (
        ("startFrom", "startTime"),
        ("startTime", f"{start_time:.12g}"),
        ("endTime", f"{end_time:.12g}"),
        ("deltaT", f"{delta_t:.12g}"),
        ("adjustTimeStep", "yes"),
        ("maxCo", f"{max_co:.12g}"),
        ("maxDeltaT", f"{max_delta_t:.12g}"),
        ("writeInterval", f"{write_interval:.12g}"),
    ):
        text = set_foam_entry(text, name, value)
    return text


def patch_solver_phase(
    case_dir: Path,
    *,
    start_time: float,
    end_time: float,
    write_interval: float,
    delta_t: float,
    max_co: float,
    max_delta_t: float,
) -> str:
    path = case_dir / "system/controlDict"
    text = solver_phase_text(
        read_text(path),
        start_time=start_time,
        end_time=end_time,
        write_interval=write_interval,
        delta_t=delta_t,
        max_co=max_co,
        max_delta_t=max_delta_t,
    )
    atomic_text(path, text)
    return sha256(path)


def patch_restart_time(case_dir: Path, start_time: float) -> str:
    """Restore the production controls at an exact restart checkpoint."""
    return patch_solver_phase(
        case_dir,
        start_time=start_time,
        end_time=END_TIME_S,
        write_interval=WRITE_INTERVAL_S,
        delta_t=BASELINE_DELTA_T_S,
        max_co=BASELINE_MAX_CO,
        max_delta_t=BASELINE_MAX_DELTA_T_S,
    )


def baseline_fv_schemes_path(case_dir: Path) -> Path:
    return case_dir / AUTOMATION_DIR / "baseline_fvSchemes"


def flux_scheme_text(case_dir: Path, scheme: str) -> str:
    backup = baseline_fv_schemes_path(case_dir)
    if not backup.is_file():
        fail(f"missing exact baseline fvSchemes backup: {backup}")
    baseline = read_text(backup)
    if scheme == "baseline_default_Kurganov":
        return baseline
    if scheme not in ("Tadmor", "Kurganov"):
        fail(f"unsupported rhoCentralFoam flux scheme: {scheme}")
    pattern = re.compile(r"(?m)^(\s*fluxScheme\s+)([^;]+)(;)")
    updated, count = pattern.subn(
        lambda match: f"{match.group(1)}{scheme}{match.group(3)}",
        baseline,
        count=1,
    )
    if count == 1:
        return updated
    anchor = re.search(r"(?m)^ddtSchemes\s*$", baseline)
    if anchor is None:
        fail("could not insert top-level fluxScheme before ddtSchemes")
    return baseline[:anchor.start()] + f"fluxScheme     {scheme};\n\n" + baseline[anchor.start():]


def patch_flux_scheme(case_dir: Path, scheme: str) -> str:
    path = case_dir / "system/fvSchemes"
    atomic_text(path, flux_scheme_text(case_dir, scheme))
    return sha256(path)


def expected_flux_scheme_hash(case_dir: Path, scheme: str) -> str:
    return hashlib.sha256(flux_scheme_text(case_dir, scheme).encode()).hexdigest()


def verify_baseline_fv_schemes(case_dir: Path) -> None:
    current = case_dir / "system/fvSchemes"
    backup = baseline_fv_schemes_path(case_dir)
    if not current.is_file() or not backup.is_file() or sha256(current) != sha256(backup):
        fail("baseline fvSchemes was not restored byte-for-byte")


def baseline_controls() -> dict[str, Any]:
    return {
        "deltaT": BASELINE_DELTA_T_S,
        "adjustTimeStep": "yes",
        "maxCo": BASELINE_MAX_CO,
        "maxDeltaT": BASELINE_MAX_DELTA_T_S,
        "writeInterval_s": WRITE_INTERVAL_S,
        "fluxScheme": "baseline_default_Kurganov",
    }


def phase_provenance_path(case_dir: Path) -> Path:
    return case_dir / AUTOMATION_DIR / "control_phase_provenance.json"


def case_configuration_fingerprint(case_dir: Path) -> str:
    marker = read_json(case_dir / CASE_MARKER)
    value = marker.get("configuration_fingerprint")
    if not isinstance(value, str) or not value:
        fail(f"case marker has no configuration fingerprint: {case_dir}")
    return value


def write_phase_provenance(case_dir: Path, records: Sequence[dict[str, Any]]) -> None:
    atomic_json(
        phase_provenance_path(case_dir),
        {
            "schema_version": 2,
            "configuration_fingerprint": case_configuration_fingerprint(case_dir),
            "startup_recovery_enabled": STARTUP_RECOVERY_ENABLED,
            "baseline_controls": baseline_controls(),
            "baseline_fv_schemes_sha256": sha256(
                baseline_fv_schemes_path(case_dir)
            ),
            "approved_startup_schedule": (
                list(STARTUP_RECOVERY_PHASES) if STARTUP_RECOVERY_ENABLED else []
            ),
            "records": list(records),
        },
    )


def read_phase_records(case_dir: Path) -> list[dict[str, Any]]:
    path = phase_provenance_path(case_dir)
    if not path.is_file():
        return []
    data = read_json(path)
    expected_schedule = list(STARTUP_RECOVERY_PHASES) if STARTUP_RECOVERY_ENABLED else []
    if data.get("schema_version") != 2:
        fail(f"unsupported control-phase provenance schema: {path}")
    if data.get("configuration_fingerprint") != case_configuration_fingerprint(case_dir):
        fail(f"control-phase provenance configuration mismatch: {path}")
    if data.get("startup_recovery_enabled") is not STARTUP_RECOVERY_ENABLED:
        fail(f"control-phase provenance startup mode mismatch: {path}")
    if data.get("approved_startup_schedule") != expected_schedule:
        fail(f"control-phase provenance startup schedule mismatch: {path}")
    if data.get("baseline_controls") != baseline_controls():
        fail(f"control-phase provenance baseline controls mismatch: {path}")
    if data.get("baseline_fv_schemes_sha256") != sha256(
        baseline_fv_schemes_path(case_dir)
    ):
        fail(f"control-phase provenance baseline fvSchemes mismatch: {path}")
    records = data.get("records")
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        fail(f"invalid control-phase records: {path}")
    return records


def expected_phase_control_hash(
    case_dir: Path,
    *,
    start_time: float,
    end_time: float,
    controls: dict[str, Any],
) -> str:
    text = solver_phase_text(
        read_text(case_dir / "system/controlDict"),
        start_time=start_time,
        end_time=end_time,
        write_interval=float(controls["writeInterval_s"]),
        delta_t=float(controls["deltaT"]),
        max_co=float(controls["maxCo"]),
        max_delta_t=float(controls["maxDeltaT"]),
    )
    return hashlib.sha256(text.encode()).hexdigest()


def phase_log_path(case_dir: Path, record: dict[str, Any]) -> Path:
    relative = Path(str(record.get("log_relative_path", "")))
    if relative.is_absolute() or ".." in relative.parts:
        fail(f"unsafe phase-log path in provenance: {relative}")
    path = (case_dir / relative).resolve()
    log_root = (case_dir / AUTOMATION_DIR / "logs").resolve()
    if log_root not in path.parents:
        fail(f"phase-log path is outside the case log root: {relative}")
    return path


def validate_phase_record_semantics(
    case_dir: Path,
    record: dict[str, Any],
    *,
    phase_name: str,
    start_time: float,
    end_time: float,
    controls: dict[str, Any],
    require_complete: bool,
) -> Path:
    if record.get("phase") != phase_name:
        fail(f"phase record has wrong name for {phase_name}: {record}")
    if not math.isclose(
        float(record.get("start_time_s", math.nan)), start_time, abs_tol=1.0e-10
    ) or not math.isclose(
        float(record.get("end_time_s", math.nan)), end_time, abs_tol=1.0e-10
    ):
        fail(f"phase record has wrong endpoints for {phase_name}: {record}")
    if record.get("controls") != controls:
        fail(f"phase record has wrong controls for {phase_name}: {record}")
    expected_hash = expected_phase_control_hash(
        case_dir,
        start_time=start_time,
        end_time=end_time,
        controls=controls,
    )
    if record.get("control_dict_sha256") != expected_hash:
        fail(f"phase record control hash mismatch for {phase_name}")
    flux_scheme = str(controls.get("fluxScheme", "baseline_default_Kurganov"))
    if record.get("fv_schemes_sha256") != expected_flux_scheme_hash(
        case_dir, flux_scheme
    ):
        fail(f"phase record fvSchemes hash mismatch for {phase_name}")
    log_path = phase_log_path(case_dir, record)
    if require_complete:
        if record.get("status") != "complete":
            fail(f"phase {phase_name} is not durably complete")
        if not math.isclose(
            float(record.get("completed_common_checkpoint_s", math.nan)),
            end_time,
            abs_tol=1.0e-8,
        ):
            fail(f"phase {phase_name} lacks its exact common-rank endpoint")
        if not log_path.is_file() or record.get("log_sha256") != sha256(log_path):
            fail(f"phase {phase_name} log hash is missing or mismatched")
        log_text = read_text(log_path)
        if solver_log_completion_errors(log_text):
            fail(f"phase {phase_name} log does not prove a clean solver exit")
        if flux_scheme != "baseline_default_Kurganov" and not re.search(
            rf"(?m)^fluxScheme:\s+{re.escape(flux_scheme)}\s*$", log_text
        ):
            fail(f"phase {phase_name} log does not attest fluxScheme: {flux_scheme}")
    return log_path


def completed_phase_record(
    case_dir: Path,
    records: list[dict[str, Any]],
    *,
    phase_name: str,
    start_time: float,
    end_time: float,
    controls: dict[str, Any],
    observed_checkpoint: float,
) -> dict[str, Any]:
    candidates = [
        record
        for record in records
        if record.get("phase") == phase_name
        and math.isclose(
            float(record.get("start_time_s", math.nan)), start_time, abs_tol=1.0e-10
        )
        and math.isclose(
            float(record.get("end_time_s", math.nan)), end_time, abs_tol=1.0e-10
        )
    ]
    for record in reversed(candidates):
        validate_phase_record_semantics(
            case_dir,
            record,
            phase_name=phase_name,
            start_time=start_time,
            end_time=end_time,
            controls=controls,
            require_complete=False,
        )
        log_path = phase_log_path(case_dir, record)
        if record.get("status") == "running" and log_path.is_file() and math.isclose(
            observed_checkpoint, end_time, abs_tol=1.0e-8
        ):
            log_text = read_text(log_path)
            flux_scheme = str(
                controls.get("fluxScheme", "baseline_default_Kurganov")
            )
            flux_attested = (
                flux_scheme == "baseline_default_Kurganov"
                or re.search(
                    rf"(?m)^fluxScheme:\s+{re.escape(flux_scheme)}\s*$",
                    log_text,
                )
            )
            if not solver_log_completion_errors(log_text) and flux_attested:
                record["status"] = "complete"
                record["completion_recovered_from_clean_log"] = True
                record["completed_utc"] = utc_now()
                record["completed_common_checkpoint_s"] = end_time
                record["log_sha256"] = sha256(log_path)
                write_phase_provenance(case_dir, records)
        if record.get("status") == "complete":
            validate_phase_record_semantics(
                case_dir,
                record,
                phase_name=phase_name,
                start_time=start_time,
                end_time=end_time,
                controls=controls,
                require_complete=True,
            )
            return record
    fail(f"no completed, configuration-bound record proves phase {phase_name}")


def solver_log_anomalies(text: str) -> list[str]:
    anomalies: list[str] = []
    fatal_pattern = re.compile(
        r"FOAM FATAL|Negative initial temperature|MPI_ABORT|Segmentation fault|"
        r"segfault|\bKilled\b|\bbounding\b|\b(?:nan|inf)\b|Bus error",
        re.IGNORECASE,
    )
    for line in text.splitlines():
        if "trapFpe:" in line and "trapping enabled" in line:
            continue
        if fatal_pattern.search(line) or "Floating point exception" in line:
            anomalies.append(line.strip())
        courant = re.search(
            rf"Mean and max Courant Numbers\s*=\s*({NUMBER})\s+({NUMBER})", line
        )
        if courant:
            mean_co, max_co = float(courant.group(1)), float(courant.group(2))
            if not math.isfinite(mean_co) or not math.isfinite(max_co) or max_co > 1.0:
                anomalies.append(line.strip())
    return anomalies


def solver_log_completion_errors(text: str) -> list[str]:
    """Return every reason a solver log cannot prove a clean phase exit."""
    errors = solver_log_anomalies(text)
    if not re.search(r"(?m)^End\s*$", text):
        errors.insert(0, "solver log has no exact final End line")
    return errors


def fail_phase_on_unclean_log(
    case_dir: Path,
    records: list[dict[str, Any]],
    record: dict[str, Any],
    log_path: Path,
    *,
    phase_label: str,
    checkpoint: float,
    expected_explicit_flux_scheme: str | None = None,
) -> str:
    """Fail closed before a solver phase can be promoted or followed by another."""
    errors = (
        solver_log_completion_errors(read_text(log_path))
        if log_path.is_file()
        else [f"missing solver log: {log_path}"]
    )
    if (
        not errors
        and expected_explicit_flux_scheme is not None
        and not re.search(
            rf"(?m)^fluxScheme:\s+{re.escape(expected_explicit_flux_scheme)}\s*$",
            read_text(log_path),
        )
    ):
        errors.append(
            f"solver log does not attest fluxScheme: {expected_explicit_flux_scheme}"
        )
    if errors:
        record["status"] = "failed"
        record["failed_utc"] = utc_now()
        record["observed_common_checkpoint_s"] = checkpoint
        if log_path.is_file():
            record["log_sha256"] = sha256(log_path)
        record["completion_errors"] = errors
        write_phase_provenance(case_dir, records)
        fail(f"{phase_label} did not exit cleanly: {' | '.join(errors[:8])}")
    return sha256(log_path)


def validate_baseline_resume_chain(
    case_dir: Path,
    records: list[dict[str, Any]],
    checkpoint: float,
) -> dict[str, Any]:
    """Prove that a noninitial production checkpoint came from this configuration."""
    current_control_hash = sha256(case_dir / "system/controlDict")
    current_fv_schemes_hash = sha256(case_dir / "system/fvSchemes")
    candidates = [
        record
        for record in records
        if record.get("phase") == "baseline_production"
        and float(record.get("start_time_s", math.inf)) < checkpoint - 1.0e-9
        and math.isclose(
            float(record.get("end_time_s", math.nan)), END_TIME_S, abs_tol=1.0e-8
        )
        and record.get("status") in ("interrupted", "running")
    ]
    rejection_reasons: list[str] = []
    for record in reversed(candidates):
        try:
            validate_phase_record_semantics(
                case_dir,
                record,
                phase_name="baseline_production",
                start_time=float(record["start_time_s"]),
                end_time=END_TIME_S,
                controls=baseline_controls(),
                require_complete=False,
            )
            if record.get("control_dict_sha256") != current_control_hash:
                raise SweepError("current controlDict does not match the producing record")
            if record.get("fv_schemes_sha256") != current_fv_schemes_hash:
                raise SweepError("current fvSchemes does not match the producing record")
            log_path = phase_log_path(case_dir, record)
            if not log_path.is_file():
                raise SweepError("producing record has no solver log")
            anomalies = solver_log_anomalies(read_text(log_path))
            if anomalies:
                raise SweepError(
                    "producing solver log contains anomalies: " + " | ".join(anomalies[:8])
                )
            log_hash = sha256(log_path)
            if record.get("status") == "interrupted":
                if not math.isclose(
                    float(record.get("observed_common_checkpoint_s", math.nan)),
                    checkpoint,
                    abs_tol=1.0e-8,
                ):
                    raise SweepError("interrupted record checkpoint does not match disk")
                if record.get("log_sha256") != log_hash:
                    raise SweepError("interrupted record log hash does not match disk")
            else:
                recorded_hash = record.get("log_sha256")
                if recorded_hash is not None and recorded_hash != log_hash:
                    raise SweepError("running record log hash does not match disk")
                record["status"] = "interrupted"
                record["interrupted_utc"] = utc_now()
                record["interruption_recovered_from_running_record"] = True
                record["observed_common_checkpoint_s"] = checkpoint
                record["log_sha256"] = log_hash
            record["resume_chain_validated_utc"] = utc_now()
            write_phase_provenance(case_dir, records)
            return record
        except (KeyError, TypeError, ValueError, SweepError) as exc:
            rejection_reasons.append(str(exc))
    detail = " | ".join(rejection_reasons[-4:]) or "no eligible prior record"
    fail(
        f"baseline checkpoint t={checkpoint:g} has no matching configuration-bound "
        f"production chain: {detail}"
    )


def approved_restart_checkpoint(value: float) -> bool:
    allowed = [0.0]
    if STARTUP_RECOVERY_ENABLED:
        allowed.extend(float(phase["end_time_s"]) for phase in STARTUP_RECOVERY_PHASES)
    allowed.extend(index * WRITE_INTERVAL_S for index in range(1, round(END_TIME_S / WRITE_INTERVAL_S) + 1))
    return any(math.isclose(value, item, abs_tol=1.0e-8) for item in allowed)


def verify_baseline_controls(case_dir: Path) -> None:
    text = read_text(case_dir / "system/controlDict")
    expected_text = {"startFrom": "startTime", "adjustTimeStep": "yes"}
    expected_numbers = {
        "endTime": END_TIME_S,
        "deltaT": BASELINE_DELTA_T_S,
        "maxCo": BASELINE_MAX_CO,
        "maxDeltaT": BASELINE_MAX_DELTA_T_S,
        "writeInterval": WRITE_INTERVAL_S,
    }
    for name, expected in expected_text.items():
        if foam_entry(text, name) != expected:
            fail(f"baseline control restoration failed for {name}")
    for name, expected in expected_numbers.items():
        if not math.isclose(
            float(foam_entry(text, name)), expected, rel_tol=0.0, abs_tol=1.0e-14
        ):
            fail(f"baseline control restoration failed for {name}")


def validate_control_phase_provenance(
    case_dir: Path,
    configuration_fingerprint: str,
) -> dict[str, Any]:
    data = read_json(phase_provenance_path(case_dir))
    if data.get("configuration_fingerprint") != configuration_fingerprint:
        fail(f"control-phase provenance is not bound to this configuration: {case_dir}")
    records = read_phase_records(case_dir)
    observed = (
        latest_common_processor_time(case_dir)
        if processor_layout_complete(case_dir)
        else math.nan
    )
    if STARTUP_RECOVERY_ENABLED:
        for phase in STARTUP_RECOVERY_PHASES:
            controls = {
                "deltaT": phase["delta_t_s"],
                "adjustTimeStep": "yes",
                "maxCo": phase["max_co"],
                "maxDeltaT": phase["max_delta_t_s"],
                "writeInterval_s": phase["write_interval_s"],
                "fluxScheme": phase["flux_scheme"],
            }
            completed_phase_record(
                case_dir,
                records,
                phase_name=str(phase["name"]),
                start_time=float(phase["start_time_s"]),
                end_time=float(phase["end_time_s"]),
                controls=controls,
                observed_checkpoint=observed,
            )
    production_candidates = [
        record
        for record in records
        if record.get("phase") == "baseline_production"
        and math.isclose(
            float(record.get("end_time_s", math.nan)), END_TIME_S, abs_tol=1.0e-8
        )
    ]
    for record in reversed(production_candidates):
        try:
            completed_phase_record(
                case_dir,
                records,
                phase_name="baseline_production",
                start_time=float(record["start_time_s"]),
                end_time=END_TIME_S,
                controls=baseline_controls(),
                observed_checkpoint=observed,
            )
        except SweepError:
            continue
        verify_baseline_controls(case_dir)
        verify_baseline_fv_schemes(case_dir)
        return read_json(phase_provenance_path(case_dir))
    fail(f"no completed baseline-production record reaches t={END_TIME_S:g}: {case_dir}")


def assess_relaxed_skew_mesh(case_dir: Path, check_text: str) -> dict[str, Any]:
    """Accept a strict mesh or a checkMesh failure caused only by skewness."""
    if re.search(
        r"FOAM FATAL|Segmentation fault|(?m:^\s*Floating point exception\s*$)|"
        r"(?<![A-Za-z])(?:nan|[-+]?inf)(?![A-Za-z])",
        check_text,
        re.IGNORECASE,
    ):
        fail("checkMesh contains a fatal or non-finite diagnostic")
    if len(re.findall(r"(?m)^\s*End\s*$", check_text)) != 1:
        fail("checkMesh does not contain exactly one clean End marker")

    mesh_ok = re.findall(r"(?m)^\s*Mesh OK\.\s*$", check_text)
    strict_skew = re.search(
        rf"(?m)^\s*Max skewness\s*=\s*({NUMBER})\s+OK\.", check_text
    )
    if len(mesh_ok) == 1 and strict_skew:
        return {
            "policy_id": "c608-relaxed-skewness-only-v1",
            "status": "strict_mesh_ok",
            "check_mesh_reported_mesh_ok": True,
            "max_skewness": float(strict_skew.group(1)),
            "highly_skew_face_count": 0,
            "skew_faces_set_sha256": None,
        }
    if mesh_ok:
        fail("checkMesh contains an ambiguous Mesh OK result")

    failed = re.findall(r"(?m)^\s*Failed\s+(\d+)\s+mesh checks?\.\s*$", check_text)
    skew = re.findall(
        rf"(?m)^\s*\*\*\*Max skewness\s*=\s*({NUMBER}),\s*"
        r"(\d+)\s+highly skew faces? detected",
        check_text,
    )
    warnings = re.findall(r"(?m)^\s*\*\*\*(.+)$", check_text)
    if failed != ["1"] or len(skew) != 1 or len(warnings) != 1:
        fail("checkMesh failure is not exclusively the skewness check")
    max_skewness = float(skew[0][0])
    face_count = int(skew[0][1])
    if not math.isfinite(max_skewness) or face_count < 1:
        fail("checkMesh reported invalid skewness metrics")
    written = re.findall(
        r"(?m)^\s*<<Writing\s+(\d+)\s+skew faces to set skewFaces\s*$",
        check_text,
    )
    skew_set = case_dir / "constant/polyMesh/sets/skewFaces"
    if written != [str(face_count)] or not skew_set.is_file():
        fail("checkMesh did not persist the reported skewFaces set")
    return {
        "policy_id": "c608-relaxed-skewness-only-v1",
        "status": "accepted_skewness_only",
        "check_mesh_reported_mesh_ok": False,
        "max_skewness": max_skewness,
        "highly_skew_face_count": face_count,
        "skew_faces_set_sha256": sha256(skew_set),
    }


def mesh_case(
    case_dir: Path, commands: dict[str, str], environment: dict[str, str]
) -> tuple[dict[str, float], int | None, dict[str, Any]]:
    logs = case_dir / AUTOMATION_DIR / "logs"
    elapsed: dict[str, float] = {}
    elapsed["surfaceCheck"] = run_logged(
        [commands["surfaceCheck"], "constant/triSurface/c608.stl"],
        case_dir, logs / "log.surfaceCheck", environment,
    )
    elapsed["blockMesh"] = run_logged(
        [commands["blockMesh"], "-case", str(case_dir)],
        case_dir, logs / "log.blockMesh", environment,
    )
    elapsed["surfaceFeatureExtract"] = run_logged(
        [commands["surfaceFeatureExtract"], "-case", str(case_dir)],
        case_dir, logs / "log.surfaceFeatureExtract", environment,
    )
    if not (case_dir / "constant/triSurface/c608.eMesh").is_file():
        fail("surfaceFeatureExtract did not create constant/triSurface/c608.eMesh")
    elapsed["snappyHexMesh"] = run_logged(
        [commands["snappyHexMesh"], "-case", str(case_dir), "-overwrite"],
        case_dir, logs / "log.snappyHexMesh", environment,
    )
    elapsed["checkMesh"] = run_logged(
        [commands["checkMesh"], "-case", str(case_dir)],
        case_dir, logs / "log.checkMesh", environment,
    )
    check_text = read_text(logs / "log.checkMesh")
    mesh_quality = assess_relaxed_skew_mesh(case_dir, check_text)
    mesh_quality["check_mesh_log_sha256"] = sha256(logs / "log.checkMesh")
    match = re.search(r"(?m)^\s*cells:\s+(\d+)", check_text)
    cell_count = int(match.group(1)) if match else None
    update_progress(
        case_dir,
        status="mesh_complete",
        mesh_complete=True,
        mesh_cell_count=cell_count,
        mesh_quality_assessment=mesh_quality,
        mesh_wall_seconds=sum(elapsed.values()),
    )
    return elapsed, cell_count, mesh_quality


def solve_case(
    case_dir: Path, commands: dict[str, str], environment: dict[str, str]
) -> tuple[dict[str, float], float]:
    logs = case_dir / AUTOMATION_DIR / "logs"
    elapsed: dict[str, float] = {}
    if not processor_layout_complete(case_dir):
        # A prior interrupted resume may have left startTime at a nonzero
        # checkpoint.  The serial case staged here contains time zero, so pin
        # decomposition explicitly to zero before rebuilding processor data.
        existing_processor_paths = sorted(case_dir.glob("processor*"))
        if existing_processor_paths:
            fail(
                "incomplete processor layout exists; refusing to delete possible "
                f"restart data: {[path.name for path in existing_processor_paths]}"
            )
        patch_restart_time(case_dir, 0.0)
        elapsed["decomposePar"] = run_logged(
            [
                commands["decomposePar"], "-case", str(case_dir),
                "-force", "-time", "0",
            ],
            case_dir, logs / "log.decomposePar", environment,
        )
        if not processor_layout_complete(case_dir):
            fail("decomposePar did not create a complete processor layout")

    checkpoint = latest_common_processor_time(case_dir)
    if not approved_restart_checkpoint(checkpoint):
        fail(f"common processor checkpoint t={checkpoint:g} is outside the approved grid")
    removed = remove_partial_processor_times(case_dir, checkpoint)
    update_progress(
        case_dir,
        status="ready_to_solve",
        decomposed=True,
        restart_time_s=checkpoint,
        removed_partial_processor_times=removed,
    )

    oversubscribe_arguments = (
        ["--oversubscribe"]
        if ALLOW_MPI_OVERSUBSCRIPTION
        and "--oversubscribe" not in MPI_EXTRA_ARGUMENTS
        else []
    )
    mpi_command = [
        commands[MPI_LAUNCHER],
        *MPI_EXTRA_ARGUMENTS,
        *oversubscribe_arguments,
        "-np", str(MPI_RANKS),
        commands["rhoCentralFoam"],
        "-case", str(case_dir),
        "-parallel",
    ]
    phase_records = read_phase_records(case_dir)
    if not phase_provenance_path(case_dir).is_file():
        write_phase_provenance(case_dir, phase_records)

    if STARTUP_RECOVERY_ENABLED:
        for phase_index, phase in enumerate(STARTUP_RECOVERY_PHASES, start=1):
            phase_start = float(phase["start_time_s"])
            phase_end = float(phase["end_time_s"])
            phase_controls = {
                "deltaT": phase["delta_t_s"],
                "adjustTimeStep": "yes",
                "maxCo": phase["max_co"],
                "maxDeltaT": phase["max_delta_t_s"],
                "writeInterval_s": phase["write_interval_s"],
                "fluxScheme": phase["flux_scheme"],
            }
            if checkpoint >= phase_end - 1.0e-9:
                completed_phase_record(
                    case_dir,
                    phase_records,
                    phase_name=str(phase["name"]),
                    start_time=phase_start,
                    end_time=phase_end,
                    controls=phase_controls,
                    observed_checkpoint=checkpoint,
                )
                continue
            if not math.isclose(checkpoint, phase_start, rel_tol=0.0, abs_tol=1.0e-9):
                fail(
                    f"startup phase {phase['name']} requires exact common checkpoint "
                    f"t={phase_start:g}; found t={checkpoint:g}"
                )
            control_hash = patch_solver_phase(
                case_dir,
                start_time=phase_start,
                end_time=phase_end,
                write_interval=float(phase["write_interval_s"]),
                delta_t=float(phase["delta_t_s"]),
                max_co=float(phase["max_co"]),
                max_delta_t=float(phase["max_delta_t_s"]),
            )
            fv_schemes_hash = patch_flux_scheme(
                case_dir, str(phase["flux_scheme"])
            )
            generation = sum(
                1 for prior in phase_records if prior.get("phase") == phase["name"]
            )
            log_path = logs / (
                f"log.rhoCentralFoam.{phase['name']}.g{generation:02d}.parallel"
            )
            record: dict[str, Any] = {
                "phase_index": phase_index,
                "generation": generation,
                "phase": phase["name"],
                "start_time_s": phase_start,
                "end_time_s": phase_end,
                "controls": phase_controls,
                "control_dict_sha256": control_hash,
                "fv_schemes_sha256": fv_schemes_hash,
                "log_relative_path": str(log_path.relative_to(case_dir)),
                "status": "running",
                "started_utc": utc_now(),
            }
            phase_records.append(record)
            write_phase_provenance(case_dir, phase_records)
            update_progress(
                case_dir,
                status=f"solving_{phase['name']}",
                solver_started_utc=record["started_utc"],
                active_control_phase=record,
            )
            elapsed_key = f"rhoCentralFoam_{phase['name']}"
            try:
                elapsed[elapsed_key] = run_logged(
                    mpi_command,
                    case_dir,
                    log_path,
                    environment,
                    solver_progress=True,
                )
            except BaseException as exc:
                record["status"] = (
                    "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
                )
                record[f"{record['status']}_utc"] = utc_now()
                record["observed_common_checkpoint_s"] = latest_common_processor_time(case_dir)
                if log_path.is_file():
                    record["log_sha256"] = sha256(log_path)
                write_phase_provenance(case_dir, phase_records)
                raise
            checkpoint = latest_common_processor_time(case_dir)
            if not math.isclose(checkpoint, phase_end, rel_tol=0.0, abs_tol=1.0e-8):
                record["status"] = "failed"
                record["failed_utc"] = utc_now()
                record["observed_common_checkpoint_s"] = checkpoint
                record["log_sha256"] = sha256(log_path)
                write_phase_provenance(case_dir, phase_records)
                fail(
                    f"startup phase {phase['name']} ended without exact common-rank "
                    f"checkpoint t={phase_end:g}; found t={checkpoint:g}"
                )
            clean_log_hash = fail_phase_on_unclean_log(
                case_dir,
                phase_records,
                record,
                log_path,
                phase_label=f"startup phase {phase['name']}",
                checkpoint=checkpoint,
                expected_explicit_flux_scheme=(
                    str(phase["flux_scheme"])
                    if phase["flux_scheme"] != "baseline_default_Kurganov"
                    else None
                ),
            )
            record["status"] = "complete"
            record["completed_utc"] = utc_now()
            record["completed_common_checkpoint_s"] = checkpoint
            record["wall_seconds"] = elapsed[elapsed_key]
            record["log_sha256"] = clean_log_hash
            write_phase_provenance(case_dir, phase_records)

    production_floor = (
        float(STARTUP_RECOVERY_PHASES[-1]["end_time_s"])
        if STARTUP_RECOVERY_ENABLED
        else 0.0
    )
    if production_floor + 1.0e-9 < checkpoint < END_TIME_S - 1.0e-9:
        validate_baseline_resume_chain(case_dir, phase_records, checkpoint)

    if checkpoint < END_TIME_S - 1.0e-9:
        baseline_fv_schemes_hash = patch_flux_scheme(
            case_dir, "baseline_default_Kurganov"
        )
        verify_baseline_fv_schemes(case_dir)
        baseline_hash = patch_restart_time(case_dir, checkpoint)
        verify_baseline_controls(case_dir)
        production_generation = sum(
            1 for prior in phase_records if prior.get("phase") == "baseline_production"
        )
        production_log = logs / (
            f"log.rhoCentralFoam.baseline_production.g{production_generation:02d}.parallel"
        )
        production_record: dict[str, Any] = {
            "phase_index": len(phase_records) + 1,
            "generation": production_generation,
            "phase": "baseline_production",
            "start_time_s": checkpoint,
            "end_time_s": END_TIME_S,
            "controls": baseline_controls(),
            "control_dict_sha256": baseline_hash,
            "fv_schemes_sha256": baseline_fv_schemes_hash,
            "log_relative_path": str(production_log.relative_to(case_dir)),
            "status": "running",
            "started_utc": utc_now(),
        }
        phase_records.append(production_record)
        write_phase_provenance(case_dir, phase_records)
        update_progress(
            case_dir,
            status="solving",
            solver_started_utc=production_record["started_utc"],
            active_control_phase=production_record,
        )
        try:
            elapsed["rhoCentralFoam"] = run_logged(
                mpi_command,
                case_dir,
                production_log,
                environment,
                solver_progress=True,
            )
        except BaseException as exc:
            production_record["status"] = (
                "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
            )
            production_record[f"{production_record['status']}_utc"] = utc_now()
            production_record["observed_common_checkpoint_s"] = (
                latest_common_processor_time(case_dir)
            )
            if production_log.is_file():
                production_record["log_sha256"] = sha256(production_log)
            write_phase_provenance(case_dir, phase_records)
            raise
        checkpoint = latest_common_processor_time(case_dir)
        if not math.isclose(checkpoint, END_TIME_S, rel_tol=0.0, abs_tol=1.0e-8):
            production_record["status"] = "failed"
            production_record["failed_utc"] = utc_now()
            production_record["observed_common_checkpoint_s"] = checkpoint
            production_record["log_sha256"] = sha256(production_log)
            write_phase_provenance(case_dir, phase_records)
            fail(
                f"baseline production ended at common checkpoint t={checkpoint:g}; "
                f"expected t={END_TIME_S:g}"
            )
        clean_log_hash = fail_phase_on_unclean_log(
            case_dir,
            phase_records,
            production_record,
            production_log,
            phase_label="baseline production",
            checkpoint=checkpoint,
        )
        production_record["status"] = "complete"
        production_record["completed_utc"] = utc_now()
        production_record["completed_common_checkpoint_s"] = checkpoint
        production_record["wall_seconds"] = elapsed["rhoCentralFoam"]
        production_record["log_sha256"] = clean_log_hash
        write_phase_provenance(case_dir, phase_records)
    else:
        production_candidates = [
            record for record in phase_records if record.get("phase") == "baseline_production"
        ]
        proven_record: dict[str, Any] | None = None
        for candidate in reversed(production_candidates):
            try:
                proven_record = completed_phase_record(
                    case_dir,
                    phase_records,
                    phase_name="baseline_production",
                    start_time=float(candidate["start_time_s"]),
                    end_time=END_TIME_S,
                    controls=baseline_controls(),
                    observed_checkpoint=END_TIME_S,
                )
            except (KeyError, TypeError, ValueError, SweepError):
                continue
            break
        if proven_record is None:
            fail("t=1 checkpoint exists without a completed baseline-production record")
        patch_restart_time(case_dir, float(proven_record["start_time_s"]))
        patch_flux_scheme(case_dir, "baseline_default_Kurganov")
        verify_baseline_controls(case_dir)
        verify_baseline_fv_schemes(case_dir)
        print(f"  complete checkpoint t={checkpoint:g} already exists; solver skipped")

    final_time = latest_common_processor_time(case_dir)
    if not math.isclose(final_time, END_TIME_S, rel_tol=0.0, abs_tol=1.0e-8):
        fail(f"incomplete solve: latest complete common time is {final_time:g}, expected {END_TIME_S:g}")
    verify_baseline_controls(case_dir)
    verify_baseline_fv_schemes(case_dir)
    validate_control_phase_provenance(
        case_dir, case_configuration_fingerprint(case_dir)
    )
    update_progress(
        case_dir,
        status="solve_complete",
        solve_complete=True,
        final_common_processor_time_s=final_time,
        solver_wall_seconds=sum(
            value for key, value in elapsed.items() if key.startswith("rhoCentralFoam")
        ),
    )
    return elapsed, final_time


def reconstruct_case(
    case_dir: Path, commands: dict[str, str], environment: dict[str, str]
) -> dict[str, float]:
    logs = case_dir / AUTOMATION_DIR / "logs"
    elapsed: dict[str, float] = {}
    # Remove only reconstructed nonzero times in this script-owned case.  This
    # makes reconstruction deterministic after an interrupted prior attempt.
    for value, directory in numeric_directories(case_dir):
        if value > 0:
            shutil.rmtree(directory)
    elapsed["reconstruct_final_all_fields"] = run_logged(
        [
            commands["reconstructPar"], "-case", str(case_dir),
            "-latestTime", "-noFunctionObjects",
        ],
        case_dir, logs / "log.reconstructPar.final", environment,
    )
    earlier = [value for value in DIAGNOSTIC_TIMES_S if value < END_TIME_S - 1.0e-9]
    if earlier:
        time_range = f"{min(earlier):.12g}:{max(earlier):.12g}"
        elapsed["reconstruct_diagnostic_pressure"] = run_logged(
            [
                commands["reconstructPar"], "-case", str(case_dir),
                "-fields", "(p)", "-time", time_range, "-noFunctionObjects",
            ],
            case_dir, logs / "log.reconstructPar.diagnostic_p", environment,
        )
    final_dir = next(
        (directory for value, directory in numeric_directories(case_dir)
         if math.isclose(value, END_TIME_S, abs_tol=1.0e-8)),
        None,
    )
    if final_dir is None or not all(
        (final_dir / field).is_file() for field in ("p", "U", "T", "rho", "Ma")
    ):
        fail(f"final reconstruction at t={END_TIME_S:g} is missing p/U/T/rho/Ma")
    for target in DIAGNOSTIC_TIMES_S:
        directory = next(
            (item for value, item in numeric_directories(case_dir)
             if math.isclose(value, target, abs_tol=1.0e-8)),
            None,
        )
        if directory is None or not (directory / "p").is_file():
            fail(f"missing reconstructed diagnostic pressure at t={target:g}")
    (case_dir / "case.Foam").touch()
    update_progress(case_dir, status="reconstruction_complete", reconstruction_complete=True)
    return elapsed


def line_geometry() -> dict[str, Any]:
    beta = math.sqrt(MACH_NUMBER * MACH_NUMBER - 1.0)
    shift = R_OVER_L * beta
    start = (
        REFERENCE_LENGTH_M * (EQUIVALENT_X_OVER_L_MIN + shift),
        LINE_Y_M,
        -R_OVER_L * REFERENCE_LENGTH_M,
    )
    end = (
        REFERENCE_LENGTH_M * (EQUIVALENT_X_OVER_L_MAX + shift),
        LINE_Y_M,
        -R_OVER_L * REFERENCE_LENGTH_M,
    )
    # A tiny deterministic locator offset avoids PlotOverLine edge ambiguity.
    return {
        "reference_length_m": REFERENCE_LENGTH_M,
        "mach": MACH_NUMBER,
        "R_over_L": R_OVER_L,
        "phi_deg": 0.0,
        "equivalent_x_over_L_range": [EQUIVALENT_X_OVER_L_MIN, EQUIVALENT_X_OVER_L_MAX],
        "requested_start_m": list(start),
        "requested_end_m": list(end),
        "sampled_start_m": [start[0] + 1.0e-6, start[1], start[2] - 1.0e-6],
        "sampled_end_m": [end[0] + 1.0e-6, end[1], end[2] - 1.0e-6],
        "point_count": LINE_SAMPLE_POINTS,
        "frame": "fixed global/freestream frame; identical for every geometry pitch",
    }


def sample_case(
    case_dir: Path,
    pvpython: Path | None,
    environment: dict[str, str],
    target_angle: float,
    applied_rotation: float,
) -> dict[str, Any]:
    if pvpython is None:
        # ParaView not available on this machine - user requested a headless
        # run without it. Skip the R/L=1 sonic-boom-signature extraction
        # entirely; mesh/solve/reconstruct still run normally.
        print("  pvpython unavailable - skipping R/L=1 sampling for this case", flush=True)
        return {
            "status": "skipped_no_pvpython",
            "candidate_stationary_window_onset_time_s": None,
            "stationarity_confirmed_at_time_s": None,
            "final_features": None,
        }
    output_dir = case_dir / AUTOMATION_DIR / "RL1"
    raw_dir = output_dir / "raw_traces"
    raw_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve()
    for time_value in DIAGNOSTIC_TIMES_S:
        output = raw_dir / f"RL1_t_{time_tag(time_value)}.csv"
        command = [
            str(pvpython), str(script), "_pv_extract",
            "--case", str(case_dir),
            "--time", f"{time_value:.12g}",
            "--output", str(output),
            "--target-angle", f"{target_angle:.12g}",
            "--applied-rotation", f"{applied_rotation:.12g}",
        ]
        last_error = ""
        for attempt in range(1, 4):
            timeout = None
            if ACTIVE_DEADLINE_MONOTONIC is not None:
                remaining = ACTIVE_DEADLINE_MONOTONIC - time.monotonic()
                if remaining <= 0:
                    fail("absolute batch deadline reached during ParaView extraction")
                # macOS subprocess selectors reject very large timeout values
                # even though the controller's intentionally generous batch
                # budget is valid.  A pvpython extraction normally takes only
                # seconds; cap a single wait to one day while preserving any
                # shorter absolute deadline exactly.
                timeout = min(remaining, 86400.0)
            try:
                completed = subprocess.run(
                    command,
                    cwd=str(case_dir),
                    env=environment,
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired:
                deadline_reached = (
                    ACTIVE_DEADLINE_MONOTONIC is not None
                    and ACTIVE_DEADLINE_MONOTONIC <= time.monotonic()
                )
                if deadline_reached:
                    fail(
                        "absolute batch deadline reached; ParaView worker was "
                        "terminated; resume this case later"
                    )
                fail("ParaView worker exceeded the one-day safety timeout")
            if completed.returncode == 0:
                break
            last_error = (completed.stdout or "") + (completed.stderr or "")
            print(
                f"  ParaView extraction attempt {attempt}/3 failed at t={time_value:g}",
                flush=True,
            )
        else:
            fail(
                f"ParaView R/L=1 extraction failed at t={time_value:g}:\n"
                + last_error
            )
        print(f"  sampled R/L=1 at t={time_value:g} -> {output.name}")
    summary = analyze_traces(raw_dir, output_dir)
    update_progress(
        case_dir,
        status="sampling_complete",
        sampling_complete=True,
        waveform_stationarity_status=summary["status"],
    )
    return summary


def read_trace(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open(newline="") as stream:
        for raw in csv.DictReader(stream):
            rows.append({key: float(value) for key, value in raw.items() if value is not None})
    if len(rows) != LINE_SAMPLE_POINTS:
        fail(f"{path} has {len(rows)} rows; expected {LINE_SAMPLE_POINTS}")
    indices = [int(row.get("sample_index", -1)) for row in rows]
    if indices != list(range(LINE_SAMPLE_POINTS)):
        fail(f"{path} has reordered, duplicated, or missing sample indices")
    if any(int(row["valid_sample"]) != 1 for row in rows):
        fail(f"{path} contains invalid PlotOverLine samples")
    required_finite = ("x_m", "y_m", "z_m", "p_Pa", "delta_p_over_p_inf")
    if any(
        not math.isfinite(row.get(name, math.nan))
        for row in rows
        for name in required_finite
    ):
        fail(f"{path} contains non-finite coordinates or pressure values")
    x = [row["x_m"] for row in rows]
    if any(right <= left for left, right in zip(x, x[1:])):
        fail(f"{path} coordinates are not strictly increasing")
    line = line_geometry()
    expected_start = line["sampled_start_m"]
    expected_end = line["sampled_end_m"]
    actual_start = [rows[0][name] for name in ("x_m", "y_m", "z_m")]
    actual_end = [rows[-1][name] for name in ("x_m", "y_m", "z_m")]
    endpoint_error = max(
        abs(actual - expected)
        for actual, expected in zip(actual_start + actual_end, expected_start + expected_end)
    )
    if endpoint_error > MAX_SAMPLE_COORDINATE_DIFFERENCE_M:
        fail(f"{path} line endpoints differ from the requested R/L=1 line by {endpoint_error:g} m")
    expected_y = float(expected_start[1])
    expected_z = float(expected_start[2])
    transverse_error = max(
        max(abs(row["y_m"] - expected_y), abs(row["z_m"] - expected_z))
        for row in rows
    )
    if transverse_error > MAX_SAMPLE_COORDINATE_DIFFERENCE_M:
        fail(f"{path} leaves the requested R/L=1 line by {transverse_error:g} m")
    return rows


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def rms(values: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in values) / len(values))


def pearson(left: Sequence[float], right: Sequence[float]) -> float:
    left_mean, right_mean = mean(left), mean(right)
    a = [value - left_mean for value in left]
    b = [value - right_mean for value in right]
    denominator = math.sqrt(sum(value * value for value in a) * sum(value * value for value in b))
    return sum(x * y for x, y in zip(a, b)) / denominator if denominator else float("nan")


def best_lag(left: Sequence[float], right: Sequence[float], limit: int = 20) -> tuple[int, float]:
    best = (0, -math.inf)
    for lag in range(-limit, limit + 1):
        if lag < 0:
            a, b = left[-lag:], right[:lag]
        elif lag > 0:
            a, b = left[:-lag], right[lag:]
        else:
            a, b = left, right
        correlation = pearson(a, b)
        if math.isfinite(correlation) and correlation > best[1]:
            best = lag, correlation
    return best


def trace_features(time_value: float, rows: Sequence[dict[str, float]]) -> dict[str, Any]:
    q = [row["delta_p_over_p_inf"] for row in rows]
    x = [row["x_equivalent_over_L"] for row in rows]
    max_index = max(range(len(q)), key=q.__getitem__)
    min_index = min(range(len(q)), key=q.__getitem__)
    integral_abs = sum(
        0.5 * (abs(q[i]) + abs(q[i + 1])) * (x[i + 1] - x[i])
        for i in range(len(q) - 1)
    )
    return {
        "time_s": time_value,
        "sample_count": len(rows),
        "valid_fraction": 1.0,
        "max_delta_p_over_p_inf": q[max_index],
        "min_delta_p_over_p_inf": q[min_index],
        "peak_to_peak_delta_p_over_p_inf": q[max_index] - q[min_index],
        "rms_delta_p_over_p_inf": rms(q),
        "mean_delta_p_over_p_inf": mean(q),
        "integral_abs_delta_p_over_p_inf_dx_over_L": integral_abs,
        "x_over_L_at_max": x[max_index],
        "x_over_L_at_min": x[min_index],
        "first_endpoint_delta_p_over_p_inf": q[0],
        "last_endpoint_delta_p_over_p_inf": q[-1],
    }


def compare_traces(
    old_time: float,
    new_time: float,
    old_rows: Sequence[dict[str, float]],
    new_rows: Sequence[dict[str, float]],
) -> dict[str, Any]:
    coordinate_difference = max(
        abs(old_row[name] - new_row[name])
        for old_row, new_row in zip(old_rows, new_rows)
        for name in ("x_m", "y_m", "z_m")
    )
    if coordinate_difference > MAX_SAMPLE_COORDINATE_DIFFERENCE_M:
        fail(
            f"R/L=1 sample grid changed by {coordinate_difference:g} m "
            f"between t={old_time:g} and {new_time:g}"
        )
    old_q = [row["delta_p_over_p_inf"] for row in old_rows]
    new_q = [row["delta_p_over_p_inf"] for row in new_rows]
    old_p2p = max(old_q) - min(old_q)
    new_p2p = max(new_q) - min(new_q)
    delta = [new - old for old, new in zip(old_q, new_q)]
    lag, lag_corr = best_lag(old_q, new_q)
    row: dict[str, Any] = {
        "old_time_s": old_time,
        "new_time_s": new_time,
        "correlation": pearson(old_q, new_q),
        "peak_to_peak_drift_fraction": abs(new_p2p - old_p2p) / max(old_p2p, 1.0e-15),
        "normalized_rmse": rms(delta) / max(new_p2p, 1.0e-15),
        "normalized_max_difference": max(abs(value) for value in delta) / max(new_p2p, 1.0e-15),
        "best_lag_samples": lag,
        "best_lag_correlation": lag_corr,
        "max_coordinate_difference_m": coordinate_difference,
    }
    row["passed"] = (
        math.isfinite(row["correlation"])
        and row["correlation"] > STATIONARITY_CORRELATION_MIN
        and row["peak_to_peak_drift_fraction"] < STATIONARITY_P2P_DRIFT_MAX
        and row["normalized_rmse"] < STATIONARITY_NORMALIZED_RMSE_MAX
        and row["normalized_max_difference"] < STATIONARITY_NORMALIZED_MAX_DIFFERENCE_MAX
        and abs(lag) <= STATIONARITY_MAX_SHIFT_SAMPLES
    )
    return row


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze_traces(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    times = list(DIAGNOSTIC_TIMES_S)
    traces = {
        value: read_trace(raw_dir / f"RL1_t_{time_tag(value)}.csv") for value in times
    }
    features = [trace_features(value, traces[value]) for value in times]
    adjacent = [
        compare_traces(old, new, traces[old], traces[new])
        for old, new in zip(times, times[1:])
    ]
    candidate = None
    confirmed = None
    anchor_rows: list[dict[str, Any]] = []
    for index, candidate_time in enumerate(times[:-1]):
        later = times[index + 1:]
        if len(later) < STATIONARITY_REQUIRED_LATER_TRACES:
            continue
        anchors = [compare_traces(candidate_time, value, traces[candidate_time], traces[value]) for value in later]
        if all(bool(row["passed"]) for row in anchors) and all(
            bool(row["passed"]) for row in adjacent[index:]
        ):
            candidate = candidate_time
            confirmed = times[index + STATIONARITY_REQUIRED_LATER_TRACES]
            anchor_rows = anchors
            break
    summary = {
        "status": "waveform_stationary_at_RL1" if candidate is not None else "not_stationary_by_0p8s",
        "candidate_stationary_window_onset_time_s": candidate,
        "stationarity_confirmed_at_time_s": confirmed,
        "endpoint_s": times[-1],
        "line": line_geometry(),
        "criteria": {
            "correlation_gt": STATIONARITY_CORRELATION_MIN,
            "peak_to_peak_drift_lt": STATIONARITY_P2P_DRIFT_MAX,
            "normalized_rmse_lt": STATIONARITY_NORMALIZED_RMSE_MAX,
            "normalized_max_difference_lt": STATIONARITY_NORMALIZED_MAX_DIFFERENCE_MAX,
            "max_abs_shift_samples": STATIONARITY_MAX_SHIFT_SAMPLES,
            "required_later_traces": STATIONARITY_REQUIRED_LATER_TRACES,
            "candidate_compared_to_every_later_trace": True,
            "provenance": "heuristic temporal-waveform thresholds; not a mesh/physics convergence claim",
        },
        "final_features": features[-1],
        "limitations": [
            "R/L=1 is outside the baseline pressureLineRefinement box and is sampled on the coarse base mesh.",
            "The dense PlotOverLine points interpolate the CFD field and are not independent resolved cells.",
            "This baseline is laminar with a slip aircraft wall; it is not RANS or boundary-layer-resolved.",
            "The verdict is one-line temporal waveform stationarity, not residual, mesh, or physical convergence.",
        ],
        "adjacent_comparisons": adjacent,
        "selected_candidate_anchor_comparisons": anchor_rows,
    }
    write_csv(output_dir / "RL1_features_by_time.csv", features)
    write_csv(output_dir / "RL1_adjacent_comparisons.csv", adjacent)
    atomic_json(output_dir / "RL1_summary.json", summary)
    return summary


def clean_processors(case_dir: Path) -> None:
    if KEEP_PROCESSOR_DIRECTORIES:
        return
    for rank in range(MPI_RANKS):
        processor = case_dir / f"processor{rank}"
        if processor.is_dir():
            shutil.rmtree(processor)


def validate_complete_case(
    case_dir: Path,
    result: dict[str, Any],
    trial_index: int,
    target_angle: float,
    configuration_fingerprint: str,
) -> None:
    if result.get("configuration_fingerprint") != configuration_fingerprint:
        fail(f"completed result has an incompatible configuration: {case_dir}")
    if int(result.get("trial_index", -1)) != trial_index:
        fail(f"completed result has the wrong trial index: {case_dir}")
    if not math.isclose(
        float(result.get("target_absolute_angle_deg", math.nan)),
        target_angle,
        abs_tol=1.0e-12,
    ):
        fail(f"completed result has the wrong target angle: {case_dir}")
    if not math.isclose(
        float(result.get("end_time_s", math.nan)), END_TIME_S, abs_tol=1.0e-8
    ):
        fail(f"completed result does not reach t={END_TIME_S:g}: {case_dir}")
    final_directory = next(
        (
            directory
            for value, directory in numeric_directories(case_dir)
            if math.isclose(value, END_TIME_S, abs_tol=1.0e-8)
        ),
        None,
    )
    if final_directory is None or not all(
        (final_directory / field).is_file() for field in ("p", "U", "T", "rho", "Ma")
    ):
        fail(f"completed result is missing reconstructed p/U/T/rho/Ma: {case_dir}")
    if not (case_dir / "case.Foam").is_file():
        fail(f"completed result is missing case.Foam: {case_dir}")
    rl1 = case_dir / AUTOMATION_DIR / "RL1"
    if not (rl1 / "RL1_summary.json").is_file():
        fail(f"completed result is missing the R/L=1 summary: {case_dir}")
    for value in DIAGNOSTIC_TIMES_S:
        read_trace(rl1 / "raw_traces" / f"RL1_t_{time_tag(value)}.csv")
    validate_control_phase_provenance(case_dir, configuration_fingerprint)
    provenance_path = phase_provenance_path(case_dir)
    if result.get("control_phase_provenance_sha256") != sha256(provenance_path):
        fail(f"completed result has a mismatched control-phase provenance hash: {case_dir}")
    if result.get("baseline_controls_verified") is not True:
        fail(f"completed result does not attest baseline-control restoration: {case_dir}")
    if result.get("baseline_fv_schemes_verified") is not True:
        fail(f"completed result does not attest baseline fvSchemes restoration: {case_dir}")
    if KEEP_PROCESSOR_DIRECTORIES:
        checkpoint = latest_common_processor_time(case_dir)
        if not math.isclose(checkpoint, END_TIME_S, abs_tol=1.0e-8):
            fail(f"retained processor data is not complete at t={END_TIME_S:g}: {case_dir}")


def run_one_case(
    template: Path,
    run_root: Path,
    trial_index: int,
    target_angle: float,
    hashes: dict[str, str],
    template_fingerprint: str,
    configuration_fingerprint: str,
    refinement_min: Sequence[float],
    refinement_max: Sequence[float],
    commands: dict[str, str],
    environment: dict[str, str],
    pvpython: Path | None,
) -> dict[str, Any]:
    applied = target_angle - SOURCE_STL_EMBEDDED_PITCH_DEG
    case_dir = run_root / f"trial_{trial_index:03d}_AOA_{angle_tag(target_angle)}"
    result_path = case_dir / AUTOMATION_DIR / "case_result.json"
    if case_dir.exists():
        marker = safe_owned_case(
            case_dir, template, template_fingerprint, configuration_fingerprint
        )
        if int(marker.get("trial_index", -1)) != trial_index:
            fail(f"trial-index mismatch in {case_dir}")
        if not math.isclose(float(marker.get("target_absolute_angle_deg")), target_angle, abs_tol=1e-12):
            fail(f"target-angle mismatch in {case_dir}")
        if result_path.is_file():
            result = read_json(result_path)
            if result.get("status") == "complete":
                validate_complete_case(
                    case_dir, result, trial_index, target_angle, configuration_fingerprint
                )
                print(f"SKIP trial {trial_index}: already complete at {target_angle:.2f} deg")
                return result
        progress_path = case_dir / AUTOMATION_DIR / "case_progress.json"
        progress = read_json(progress_path) if progress_path.is_file() else {}
        if not progress.get("mesh_complete"):
            if REBUILD_INCOMPLETE_PREMESH_CASES:
                shutil.rmtree(case_dir)
            else:
                fail(
                    f"{case_dir} stopped before Mesh OK; inspect logs or set "
                    "REBUILD_INCOMPLETE_PREMESH_CASES=True"
                )
        elif not RESUME_INCOMPLETE_CASES:
            fail(f"incomplete case exists and RESUME_INCOMPLETE_CASES=False: {case_dir}")

    case_started = time.monotonic()
    stage_elapsed: dict[str, float] = {}
    cell_count: int | None = None
    mesh_quality: dict[str, Any] | None = None
    try:
        if not case_dir.exists():
            stage_case(
                template, case_dir, trial_index, target_angle, applied,
                hashes, template_fingerprint, configuration_fingerprint,
                refinement_min, refinement_max,
            )
            mesh_elapsed, cell_count, mesh_quality = mesh_case(
                case_dir, commands, environment
            )
            stage_elapsed.update(mesh_elapsed)
        else:
            progress = read_json(case_dir / AUTOMATION_DIR / "case_progress.json")
            cell_count = progress.get("mesh_cell_count")
            stored_mesh_quality = progress.get("mesh_quality_assessment")
            if isinstance(stored_mesh_quality, dict):
                mesh_quality = stored_mesh_quality
        if mesh_quality is None:
            fail(f"missing mesh-quality provenance for {case_dir}")
        solve_elapsed, final_time = solve_case(case_dir, commands, environment)
        stage_elapsed.update(solve_elapsed)
        reconstruction_elapsed = reconstruct_case(case_dir, commands, environment)
        stage_elapsed.update(reconstruction_elapsed)
        rl1_summary = sample_case(case_dir, pvpython, environment, target_angle, applied)
        validate_control_phase_provenance(case_dir, configuration_fingerprint)
        control_provenance_path = phase_provenance_path(case_dir)
        result = {
            "status": "complete",
            "completed_utc": utc_now(),
            "script_version": SCRIPT_VERSION,
            "configuration_fingerprint": configuration_fingerprint,
            "trial_index": trial_index,
            "target_absolute_angle_deg": target_angle,
            "source_embedded_pitch_deg": SOURCE_STL_EMBEDDED_PITCH_DEG,
            "applied_stl_rotation_deg": applied,
            "case_directory": str(case_dir),
            "mpi_ranks": MPI_RANKS,
            "end_time_s": final_time,
            "mesh_cell_count": cell_count,
            "mesh_quality_assessment": mesh_quality,
            "result_quality_flag": (
                "strict_mesh_ok_tadmor_startup_to_0p01"
                if mesh_quality.get("status") == "strict_mesh_ok"
                else "accepted_skewness_only_tadmor_startup_to_0p01"
            ),
            "stage_wall_seconds": stage_elapsed,
            "solver_wall_seconds": sum(
                value
                for key, value in stage_elapsed.items()
                if key.startswith("rhoCentralFoam")
            ),
            "total_case_wall_seconds": time.monotonic() - case_started,
            "startup_recovery": {
                "enabled": STARTUP_RECOVERY_ENABLED,
                "phases": (
                    list(STARTUP_RECOVERY_PHASES) if STARTUP_RECOVERY_ENABLED else []
                ),
                "baseline_timestep_and_courant_controls_restored_at_s": (
                    STARTUP_RECOVERY_PHASES[-1]["start_time_s"]
                    if STARTUP_RECOVERY_ENABLED
                    else 0.0
                ),
                "full_baseline_controlDict_restored_at_s": (
                    STARTUP_RECOVERY_PHASES[-1]["end_time_s"]
                    if STARTUP_RECOVERY_ENABLED
                    else 0.0
                ),
                "baseline_flux_scheme_restored_at_s": (
                    BASELINE_FLUX_SCHEME_RESTORED_AT_S
                    if STARTUP_RECOVERY_ENABLED
                    else 0.0
                ),
                "control_phase_provenance": str(
                    control_provenance_path
                ),
            },
            "control_phase_provenance_sha256": sha256(control_provenance_path),
            "baseline_controls_verified": True,
            "baseline_fv_schemes_verified": True,
            "waveform_stationarity_status": rl1_summary["status"],
            "candidate_stationary_window_onset_time_s": rl1_summary[
                "candidate_stationary_window_onset_time_s"
            ],
            "stationarity_confirmed_at_time_s": rl1_summary[
                "stationarity_confirmed_at_time_s"
            ],
            "final_RL1_features": rl1_summary["final_features"],
            "processor_directories_retained": KEEP_PROCESSOR_DIRECTORIES,
        }
        atomic_json(result_path, result)
        update_progress(case_dir, status="complete", complete=True)
        # Write the durable completion record before deleting restart data.  If
        # cleanup is interrupted, a rerun safely skips the finished solution.
        try:
            clean_processors(case_dir)
        except OSError as exc:
            # The expensive solve and reconstructed outputs are already
            # complete.  Retain a warning instead of invalidating the case.
            result["processor_cleanup_warning"] = str(exc)
            result["processor_directories_retained"] = True
            atomic_json(result_path, result)
            update_progress(case_dir, processor_cleanup_warning=str(exc))
        return result
    except Exception as exc:
        failure = {
            "status": "failed",
            "failed_utc": utc_now(),
            "trial_index": trial_index,
            "target_absolute_angle_deg": target_angle,
            "applied_stl_rotation_deg": applied,
            "case_directory": str(case_dir),
            "error": str(exc),
            "total_case_wall_seconds": time.monotonic() - case_started,
        }
        atomic_json(case_dir / AUTOMATION_DIR / "case_failure.json", failure)
        update_progress(case_dir, status="failed", last_error=str(exc))
        raise


def rebuild_sweep_csv(run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    expected_configuration = read_json(run_root / ROOT_MARKER).get(
        "configuration_fingerprint"
    )
    for result_path in sorted(run_root.glob(f"trial_*/{AUTOMATION_DIR}/case_result.json")):
        result = read_json(result_path)
        if result.get("configuration_fingerprint") != expected_configuration:
            fail(f"incompatible completed result under run root: {result_path}")
        features = result.get("final_RL1_features", {})
        rows.append(
            {
                "trial_index": result.get("trial_index"),
                "target_absolute_angle_deg": result.get("target_absolute_angle_deg"),
                "applied_stl_rotation_deg": result.get("applied_stl_rotation_deg"),
                "status": result.get("status"),
                "mesh_cell_count": result.get("mesh_cell_count"),
                "mesh_quality_status": result.get("mesh_quality_assessment", {}).get(
                    "status"
                ),
                "mesh_max_skewness": result.get("mesh_quality_assessment", {}).get(
                    "max_skewness"
                ),
                "highly_skew_face_count": result.get(
                    "mesh_quality_assessment", {}
                ).get("highly_skew_face_count"),
                "result_quality_flag": result.get("result_quality_flag"),
                "solver_wall_seconds": result.get("solver_wall_seconds"),
                "total_case_wall_seconds": result.get("total_case_wall_seconds"),
                "waveform_stationarity_status": result.get("waveform_stationarity_status"),
                "candidate_stationary_window_onset_time_s": result.get(
                    "candidate_stationary_window_onset_time_s"
                ),
                "stationarity_confirmed_at_time_s": result.get(
                    "stationarity_confirmed_at_time_s"
                ),
                "max_delta_p_over_p_inf": features.get("max_delta_p_over_p_inf"),
                "min_delta_p_over_p_inf": features.get("min_delta_p_over_p_inf"),
                "peak_to_peak_delta_p_over_p_inf": features.get(
                    "peak_to_peak_delta_p_over_p_inf"
                ),
                "rms_delta_p_over_p_inf": features.get("rms_delta_p_over_p_inf"),
                "x_over_L_at_max": features.get("x_over_L_at_max"),
                "x_over_L_at_min": features.get("x_over_L_at_min"),
                "case_directory": result.get("case_directory"),
            }
        )
    write_csv(run_root / "C608_AOA_sweep_status.csv", rows)
    return rows


def validate_refinement(
    original_min: Sequence[float],
    original_max: Sequence[float],
    union_min: Sequence[float],
    union_max: Sequence[float],
) -> tuple[list[float], list[float]]:
    # Rotation is about y, so preserve the half-model y limits exactly.  Expand
    # x/z only and use one identical box for all cases to keep mesh policy fixed.
    new_min = list(original_min)
    new_max = list(original_max)
    for axis in (0, 2):
        new_min[axis] = min(original_min[axis], union_min[axis] - AIRCRAFT_REFINEMENT_MARGIN_M)
        new_max[axis] = max(original_max[axis], union_max[axis] + AIRCRAFT_REFINEMENT_MARGIN_M)
    enclosed = all(
        union_min[i] >= new_min[i] - 1.0e-9 and union_max[i] <= new_max[i] + 1.0e-9
        for i in range(3)
    )
    # The source STL has a pre-existing ~0.25 micrometre y>0 tolerance at the
    # symmetry plane.  Treat only that documented numerical tolerance specially.
    y_tolerance_ok = union_max[1] <= original_max[1] + 1.0e-6
    enclosed = enclosed or (
        y_tolerance_ok
        and union_min[0] >= new_min[0] and union_max[0] <= new_max[0]
        and union_min[1] >= new_min[1]
        and union_min[2] >= new_min[2] and union_max[2] <= new_max[2]
    )
    if not enclosed:
        fail("computed aircraftRefinement box does not enclose the rotated STL union")
    if not AUTO_EXPAND_AIRCRAFT_REFINEMENT and (
        new_min != list(original_min) or new_max != list(original_max)
    ):
        fail(
            "rotated geometry exceeds the original aircraftRefinement box; "
            "enable AUTO_EXPAND_AIRCRAFT_REFINEMENT"
        )
    return (new_min, new_max) if AUTO_EXPAND_AIRCRAFT_REFINEMENT else (
        list(original_min), list(original_max)
    )


def sweep_configuration(
    refinement_min: Sequence[float], refinement_max: Sequence[float]
) -> dict[str, Any]:
    """Configuration that must remain identical when a run root is resumed."""
    return {
        "script_version": SCRIPT_VERSION,
        "angle_grid": {
            "absolute_min_deg": ABSOLUTE_AOA_MIN_DEG,
            "absolute_max_deg": ABSOLUTE_AOA_MAX_DEG,
            "increment_deg": AOA_INCREMENT_DEG,
        },
        "geometry_transform": {
            "source_embedded_pitch_deg": SOURCE_STL_EMBEDDED_PITCH_DEG,
            "rotation_pivot_m": list(ROTATION_PIVOT_M),
            "rotation_axis_and_sign": "+y right-hand; positive lowers tail",
        },
        "mesh_policy": {
            "auto_expand_aircraft_refinement": AUTO_EXPAND_AIRCRAFT_REFINEMENT,
            "aircraft_refinement_margin_m": AIRCRAFT_REFINEMENT_MARGIN_M,
            "generated_aircraft_refinement_min_m": list(refinement_min),
            "generated_aircraft_refinement_max_m": list(refinement_max),
            "requires_literal_checkMesh_Mesh_OK": False,
            "accepts_skewness_only_checkMesh_failure": True,
            "all_other_checkMesh_failures_are_fatal": True,
            "policy_id": "c608-relaxed-skewness-only-v1",
        },
        "solver": {
            "application": "rhoCentralFoam",
            "end_time_s": END_TIME_S,
            "write_interval_s": WRITE_INTERVAL_S,
            "baseline_controls": {
                "deltaT": BASELINE_DELTA_T_S,
                "adjustTimeStep": "yes",
                "maxCo": BASELINE_MAX_CO,
                "maxDeltaT": BASELINE_MAX_DELTA_T_S,
                "fluxScheme": "baseline_default_Kurganov",
            },
            "startup_recovery": {
                "enabled": STARTUP_RECOVERY_ENABLED,
                "phases": (
                    list(STARTUP_RECOVERY_PHASES) if STARTUP_RECOVERY_ENABLED else []
                ),
                "baseline_timestep_and_courant_controls_restored_at_s": (
                    STARTUP_RECOVERY_PHASES[-1]["start_time_s"]
                    if STARTUP_RECOVERY_ENABLED
                    else 0.0
                ),
                "full_baseline_controlDict_restored_at_s": (
                    STARTUP_RECOVERY_PHASES[-1]["end_time_s"]
                    if STARTUP_RECOVERY_ENABLED
                    else 0.0
                ),
                "baseline_flux_scheme_restored_at_s": (
                    BASELINE_FLUX_SCHEME_RESTORED_AT_S
                    if STARTUP_RECOVERY_ENABLED
                    else 0.0
                ),
            },
            "mpi_ranks": MPI_RANKS,
            "mpi_launcher": MPI_LAUNCHER,
            "mpi_extra_arguments": list(MPI_EXTRA_ARGUMENTS),
            "allow_mpi_oversubscription": ALLOW_MPI_OVERSUBSCRIPTION,
        },
        "retention": {
            "keep_processor_directories": KEEP_PROCESSOR_DIRECTORIES,
        },
        "RL1_diagnostic": {
            "line": line_geometry(),
            "times_s": list(DIAGNOSTIC_TIMES_S),
            "p_inf_Pa": P_INF_PA,
            "thresholds": {
                "correlation_min": STATIONARITY_CORRELATION_MIN,
                "p2p_drift_max": STATIONARITY_P2P_DRIFT_MAX,
                "normalized_rmse_max": STATIONARITY_NORMALIZED_RMSE_MAX,
                "normalized_max_difference_max": STATIONARITY_NORMALIZED_MAX_DIFFERENCE_MAX,
                "max_shift_samples": STATIONARITY_MAX_SHIFT_SAMPLES,
                "required_later_traces": STATIONARITY_REQUIRED_LATER_TRACES,
            },
        },
    }


def validate_user_settings(template: Path) -> None:
    if STARTUP_RECOVERY_RAW not in ("0", "1"):
        fail("C608_STARTUP_RECOVERY must be exactly 0 or 1")
    if MPI_RANKS < 1:
        fail("MPI_RANKS must be positive")
    if END_TIME_S <= 0 or WRITE_INTERVAL_S <= 0:
        fail("END_TIME_S and WRITE_INTERVAL_S must be positive")
    control = read_text(template / "system/controlDict")
    expected_baseline_text = {"adjustTimeStep": "yes"}
    expected_baseline_numbers = {
        "deltaT": BASELINE_DELTA_T_S,
        "maxCo": BASELINE_MAX_CO,
        "maxDeltaT": BASELINE_MAX_DELTA_T_S,
        "writeInterval": WRITE_INTERVAL_S,
    }
    for name, expected in expected_baseline_text.items():
        if foam_entry(control, name) != expected:
            fail(f"template {name}={foam_entry(control, name)}; expected {expected}")
    for name, expected in expected_baseline_numbers.items():
        actual = float(foam_entry(control, name))
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1.0e-14):
            fail(f"template {name}={actual:g}; expected baseline {expected:g}")
    fv_schemes = read_text(template / "system/fvSchemes")
    explicit_flux = re.search(r"(?m)^\s*fluxScheme\s+([^;]+);", fv_schemes)
    if explicit_flux and explicit_flux.group(1).strip() != "Kurganov":
        fail("template fluxScheme must be absent (default Kurganov) or Kurganov")
    if STARTUP_RECOVERY_ENABLED:
        expected_start = 0.0
        for phase in STARTUP_RECOVERY_PHASES:
            start = float(phase["start_time_s"])
            end = float(phase["end_time_s"])
            if not math.isclose(start, expected_start, rel_tol=0.0, abs_tol=1.0e-12):
                fail("STARTUP_RECOVERY_PHASES must be contiguous from t=0")
            if end <= start or not math.isclose(
                float(phase["write_interval_s"]),
                end - start,
                rel_tol=0.0,
                abs_tol=1.0e-14,
            ):
                fail(f"startup phase {phase['name']} must write exactly at its endpoint")
            if phase.get("flux_scheme") not in (
                "Tadmor", "Kurganov", "baseline_default_Kurganov"
            ):
                fail(f"startup phase {phase['name']} has an invalid flux scheme")
            expected_start = end
        if STARTUP_RECOVERY_PHASES[0].get("flux_scheme") != "Tadmor":
            fail("the first recovery phase must explicitly use Tadmor")
        baseline_phase_indices = [
            index
            for index, phase in enumerate(STARTUP_RECOVERY_PHASES)
            if phase.get("flux_scheme") == "baseline_default_Kurganov"
        ]
        if not baseline_phase_indices:
            fail("startup recovery never restores baseline default Kurganov")
        first_baseline_index = baseline_phase_indices[0]
        if any(
            phase.get("flux_scheme") != "Tadmor"
            for phase in STARTUP_RECOVERY_PHASES[:first_baseline_index]
        ) or any(
            phase.get("flux_scheme") != "baseline_default_Kurganov"
            for phase in STARTUP_RECOVERY_PHASES[first_baseline_index:]
        ):
            fail("startup flux schedule must contain one Tadmor-to-Kurganov transition")
        observed_restore_time = float(
            STARTUP_RECOVERY_PHASES[first_baseline_index]["start_time_s"]
        )
        if not math.isclose(
            observed_restore_time,
            BASELINE_FLUX_SCHEME_RESTORED_AT_S,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            fail("baseline flux restoration time does not match the phase schedule")
        if expected_start >= END_TIME_S:
            fail("startup recovery must restore baseline controls before END_TIME_S")
    if WALL_BUDGET_HOURS <= 0:
        fail("WALL_BUDGET_HOURS must be positive")
    if not 0 <= BATCH_SHUTDOWN_MARGIN_SECONDS < WALL_BUDGET_HOURS * 3600.0:
        fail("BATCH_SHUTDOWN_MARGIN_SECONDS must be inside the wall budget")
    if len(ROTATION_PIVOT_M) != 3:
        fail("ROTATION_PIVOT_M must contain x/y/z")
    if LINE_SAMPLE_POINTS < 3:
        fail("LINE_SAMPLE_POINTS must be at least 3")
    times = list(DIAGNOSTIC_TIMES_S)
    if times[0] < 0.0:
        fail("C608_END_TIME_S must retain five nonnegative diagnostic writes")
    if len(times) < STATIONARITY_REQUIRED_LATER_TRACES + 1:
        fail("DIAGNOSTIC_TIMES_S does not contain enough stationarity snapshots")
    if times != sorted(set(times)):
        fail("DIAGNOSTIC_TIMES_S must be strictly increasing and unique")
    if not math.isclose(times[-1], END_TIME_S, abs_tol=1.0e-10):
        fail("the final DIAGNOSTIC_TIMES_S value must equal END_TIME_S")
    for value in times:
        write_index = value / WRITE_INTERVAL_S
        if not math.isclose(write_index, round(write_index), abs_tol=1.0e-8):
            fail(f"diagnostic time {value:g} is not aligned with WRITE_INTERVAL_S")
    try:
        purge_count = int(foam_entry(control, "purgeWrite"))
    except ValueError:
        fail("controlDict purgeWrite must be an integer")
    required_retained = round((END_TIME_S - times[0]) / WRITE_INTERVAL_S) + 1
    if purge_count and purge_count < required_retained:
        fail(
            f"purgeWrite={purge_count} cannot retain all diagnostic times; "
            f"at least {required_retained} writes are required"
        )
    actual_p_inf = float(foam_entry(read_text(template / "0/p"), "pInf"))
    if not math.isclose(actual_p_inf, P_INF_PA, rel_tol=0.0, abs_tol=1.0e-9):
        fail(f"P_INF_PA={P_INF_PA:g} does not match 0/p pInf={actual_p_inf:g}")


def main() -> None:
    global ACTIVE_DEADLINE_MONOTONIC
    template = (
        Path(TEMPLATE_CASE_DIRECTORY).expanduser().resolve()
        if TEMPLATE_CASE_DIRECTORY
        else Path(__file__).resolve().parents[1] / "case_template"
    )
    validate_user_settings(template)
    angles = build_angle_grid()
    if FIRST_TRIAL_INDEX < 0 or LAST_TRIAL_INDEX < FIRST_TRIAL_INDEX:
        fail("invalid FIRST_TRIAL_INDEX/LAST_TRIAL_INDEX")
    if LAST_TRIAL_INDEX >= len(angles):
        fail(f"LAST_TRIAL_INDEX must be <= {len(angles) - 1}")
    if TRIAL_INDICES_RAW.strip():
        try:
            requested_indices = [
                int(token)
                for token in re.split(r"[,\s]+", TRIAL_INDICES_RAW.strip())
                if token
            ]
        except ValueError as exc:
            fail(f"invalid C608_TRIAL_INDICES={TRIAL_INDICES_RAW!r}: {exc}")
        if not requested_indices or len(requested_indices) != len(set(requested_indices)):
            fail("C608_TRIAL_INDICES must contain unique trial indices")
        if any(index < 0 or index >= len(angles) for index in requested_indices):
            fail(f"C608_TRIAL_INDICES must be within 0..{len(angles) - 1}")
        selected = [(index, angles[index]) for index in requested_indices]
    else:
        selected = list(enumerate(angles))[FIRST_TRIAL_INDEX:LAST_TRIAL_INDEX + 1]

    hashes = template_hashes(template)
    fingerprint = combined_fingerprint(hashes)
    source_stl = template / "constant/triSurface/c608.stl"
    vertices = stl_vertices(source_stl)
    applied_grid = [value - SOURCE_STL_EMBEDDED_PITCH_DEG for value in angles]
    union_min, union_max = rotation_union_bounds(vertices, applied_grid)
    snappy = template / "system/snappyHexMeshDict"
    original_min, original_max = parse_searchable_box(snappy, "aircraftRefinement")
    refinement_min, refinement_max = validate_refinement(
        original_min, original_max, union_min, union_max
    )
    configuration = sweep_configuration(refinement_min, refinement_max)
    configuration_fingerprint = object_fingerprint(configuration)

    run_root = (
        Path(RUN_ROOT_DIRECTORY).expanduser().resolve()
        if RUN_ROOT_DIRECTORY
        else (template.parent / RUN_DIRECTORY_NAME).resolve()
    )
    template_resolved = template.resolve()
    if (
        run_root == template_resolved
        or template_resolved in run_root.parents
        or run_root in template_resolved.parents
    ):
        fail("run directory must not contain, or be contained by, the template")
    run_root_existed = run_root.exists()
    if run_root_existed and not run_root.is_dir():
        fail(f"RUN_DIRECTORY_NAME resolves to a non-directory: {run_root}")
    run_root.mkdir(parents=True, exist_ok=True)
    lock_path = run_root / ".active_sweep.lock"
    acquire_root_lock(lock_path)
    root_marker = run_root / ROOT_MARKER
    if root_marker.is_file():
        root_data = read_json(root_marker)
        if Path(str(root_data.get("template_case", ""))).resolve() != template:
            fail(f"run root {run_root} belongs to a different template")
        if root_data.get("template_fingerprint") != fingerprint:
            fail("template changed since this sweep root was created; use a new RUN_DIRECTORY_NAME")
        if root_data.get("configuration_fingerprint") != configuration_fingerprint:
            fail(
                "sweep settings changed since this run root was created; "
                "use a new RUN_DIRECTORY_NAME"
            )
    else:
        unexpected_entries = [item for item in run_root.iterdir() if item != lock_path]
        if run_root_existed and unexpected_entries:
            fail(
                f"refusing to adopt nonempty unrecognized run directory {run_root}; "
                f"choose another RUN_DIRECTORY_NAME or provide {ROOT_MARKER}"
            )
        atomic_json(
            root_marker,
            {
                "created_utc": utc_now(),
                "script_version": SCRIPT_VERSION,
                "template_case": str(template),
                "template_fingerprint": fingerprint,
                "configuration_fingerprint": configuration_fingerprint,
            },
        )

    budget_seconds = WALL_BUDGET_HOURS * 3600.0
    command_budget_seconds = max(0.0, budget_seconds - BATCH_SHUTDOWN_MARGIN_SECONDS)
    estimated_case_seconds = (
        MEASURED_SOLVER_SECONDS_PER_CASE + RESERVED_NON_SOLVER_SECONDS_PER_CASE
    )
    solver_only_capacity = math.floor(budget_seconds / MEASURED_SOLVER_SECONDS_PER_CASE)
    practical_capacity = math.floor(command_budget_seconds / estimated_case_seconds)
    plan = {
        "created_utc": utc_now(),
        "script_version": SCRIPT_VERSION,
        "template_case": str(template),
        "run_root": str(run_root),
        "configuration_fingerprint": configuration_fingerprint,
        "configuration": configuration,
        "angle_interpretation": "absolute geometric pitch requested by user",
        "full_grid": {
            "target_min_deg": angles[0],
            "target_max_deg": angles[-1],
            "increment_deg": AOA_INCREMENT_DEG,
            "trial_count": len(angles),
            "applied_rotation_min_deg": min(applied_grid),
            "applied_rotation_max_deg": max(applied_grid),
        },
        "selected_batch": {
            "trial_indices": [index for index, _ in selected],
            "first_trial_index": selected[0][0],
            "last_trial_index": selected[-1][0],
            "trial_count": len(selected),
            "first_target_deg": selected[0][1],
            "last_target_deg": selected[-1][1],
        },
        "timing": {
            "wall_budget_hours": WALL_BUDGET_HOURS,
            "batch_shutdown_margin_seconds": BATCH_SHUTDOWN_MARGIN_SECONDS,
            "measured_solver_seconds_per_case": MEASURED_SOLVER_SECONDS_PER_CASE,
            "reserved_non_solver_seconds_per_case": RESERVED_NON_SOLVER_SECONDS_PER_CASE,
            "solver_only_capacity": solver_only_capacity,
            "practical_capacity": practical_capacity,
            "selected_batch_estimated_hours": len(selected) * estimated_case_seconds / 3600.0,
        },
        "mpi": {
            "ranks": MPI_RANKS,
            "launcher": MPI_LAUNCHER,
            "extra_arguments": list(MPI_EXTRA_ARGUMENTS),
            "rank_threads": 1,
        },
        "geometry": {
            "source_stl": str(source_stl),
            "source_stl_sha256": hashes["constant/triSurface/c608.stl"],
            "embedded_pitch_deg": SOURCE_STL_EMBEDDED_PITCH_DEG,
            "pivot_m": list(ROTATION_PIVOT_M),
            "full_grid_rotated_union_bounds_m": {"min": union_min, "max": union_max},
        },
        "aircraft_refinement_box_m": {
            "original_min": original_min,
            "original_max": original_max,
            "generated_case_min": refinement_min,
            "generated_case_max": refinement_max,
        },
        "R_over_L_1_line": line_geometry(),
        "plan_only": PLAN_ONLY,
    }
    atomic_json(run_root / "sweep_plan.json", plan)
    print(json.dumps(plan, indent=2), flush=True)

    if len(selected) > practical_capacity:
        print(
            f"WARNING: selected {len(selected)} trials but the conservative 28-hour capacity is "
            f"{practical_capacity}; the wall-budget guard will stop before starting an unsafe case.",
            flush=True,
        )
    if PLAN_ONLY:
        print("PLAN_ONLY=True: no OpenFOAM command was invoked.")
        return

    logical_cpus = os.cpu_count()
    if (
        logical_cpus is not None
        and MPI_RANKS > logical_cpus
        and not ALLOW_MPI_OVERSUBSCRIPTION
    ):
        fail(
            f"MPI_RANKS={MPI_RANKS} exceeds {logical_cpus} logical CPUs; "
            "reduce MPI_RANKS or explicitly allow oversubscription"
        )
    environment, sourced_bashrc = source_environment(OPENFOAM_BASHRC)
    environment = tune_environment(environment)
    commands = executable_map(environment)
    try:
        pvpython = find_pvpython(environment)
    except SweepError:
        # ParaView not required for this run - headless, no R/L=1 sampling.
        print("WARNING: pvpython not found - running without R/L=1 sampling "
              "(mesh/solve/reconstruct are unaffected).", flush=True)
        pvpython = None
    runtime_identity = {
        "controller_script": str(Path(__file__).resolve()),
        "controller_script_sha256": sha256(Path(__file__).resolve()),
        "openfoam_bashrc": sourced_bashrc,
        "openfoam_version": environment.get("WM_PROJECT_VERSION"),
        "openfoam_options": environment.get("WM_OPTIONS"),
        "commands": {
            name: str(Path(path).resolve()) for name, path in commands.items()
        },
        "rhoCentralFoam_binary_sha256": sha256(
            Path(commands["rhoCentralFoam"]).resolve()
        ),
        "pvpython": str(pvpython.resolve()) if pvpython else None,
    }
    runtime_fingerprint = object_fingerprint(runtime_identity)
    root_data = read_json(root_marker)
    bound_runtime = root_data.get("runtime_identity_fingerprint")
    if bound_runtime is None:
        if any(run_root.glob("trial_*")):
            fail(
                "run root contains cases but has no bound runtime identity; "
                "use a new RUN_DIRECTORY_NAME"
            )
        root_data["runtime_identity"] = runtime_identity
        root_data["runtime_identity_fingerprint"] = runtime_fingerprint
        atomic_json(root_marker, root_data)
    elif bound_runtime != runtime_fingerprint or root_data.get("runtime_identity") != runtime_identity:
        fail("OpenFOAM/MPI/ParaView runtime differs from the run-root binding")

    runtime_record = {
        "runtime_identity": runtime_identity,
        "runtime_identity_fingerprint": runtime_fingerprint,
        "openfoam_bashrc": sourced_bashrc,
        "openfoam_version": environment.get("WM_PROJECT_VERSION"),
        "openfoam_options": environment.get("WM_OPTIONS"),
        "commands": commands,
        "pvpython": str(pvpython) if pvpython else None,
        "logical_cpus": logical_cpus,
        "single_thread_environment": {
            key: environment[key]
            for key in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VTK_SMP_MAX_THREADS",
            )
        },
    }
    runtime_path = run_root / "runtime_environment.json"
    if runtime_path.is_file():
        existing_runtime = read_json(runtime_path)
        if existing_runtime.get("runtime_identity_fingerprint") != runtime_fingerprint:
            fail("runtime_environment.json conflicts with the run-root runtime binding")
    atomic_json(runtime_path, runtime_record)

    batch_started = time.monotonic()
    ACTIVE_DEADLINE_MONOTONIC = batch_started + command_budget_seconds
    failures: list[dict[str, Any]] = []
    for position, (trial_index, target_angle) in enumerate(selected, start=1):
        result_path = (
            run_root / f"trial_{trial_index:03d}_AOA_{angle_tag(target_angle)}"
            / AUTOMATION_DIR / "case_result.json"
        )
        already_complete = result_path.is_file() and read_json(result_path).get("status") == "complete"
        remaining_budget = ACTIVE_DEADLINE_MONOTONIC - time.monotonic()
        if not already_complete and remaining_budget < estimated_case_seconds:
            print(
                f"BUDGET STOP before trial {trial_index}: {remaining_budget / 60:.1f} min remain, "
                f"but {estimated_case_seconds / 60:.1f} min are reserved for a full case.",
                flush=True,
            )
            break
        print(
            f"\n=== Batch {position}/{len(selected)} | trial {trial_index}/{len(angles)-1} | "
            f"target {target_angle:.2f} deg | STL rotation "
            f"{target_angle - SOURCE_STL_EMBEDDED_PITCH_DEG:+.2f} deg ===",
            flush=True,
        )
        try:
            run_one_case(
                template, run_root, trial_index, target_angle, hashes, fingerprint,
                configuration_fingerprint, refinement_min, refinement_max,
                commands, environment, pvpython,
            )
        except Exception as exc:
            failure = {
                "trial_index": trial_index,
                "target_absolute_angle_deg": target_angle,
                "error": str(exc),
            }
            failures.append(failure)
            print(f"CASE FAILED: {failure}", file=sys.stderr, flush=True)
            rebuild_sweep_csv(run_root)
            if STOP_ON_CASE_FAILURE:
                raise
        rebuild_sweep_csv(run_root)

    rows = rebuild_sweep_csv(run_root)
    final_summary = {
        "finished_utc": utc_now(),
        "batch_wall_seconds": time.monotonic() - batch_started,
        "selected_trial_count": len(selected),
        "completed_trial_count_in_run_root": len(rows),
        "failures_this_invocation": failures,
        "status_csv": str(run_root / "C608_AOA_sweep_status.csv"),
    }
    atomic_json(run_root / "last_batch_summary.json", final_summary)
    print("\n" + json.dumps(final_summary, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Hidden ParaView worker.  The controller invokes this file with pvpython in a
# fresh process for each timestamp, preventing VTK state leakage between cases.
# ---------------------------------------------------------------------------


def _pv_scalar(arrays: dict[str, Any], names: Sequence[str], index: int) -> float:
    for name in names:
        if name in arrays:
            value = arrays[name][index]
            try:
                return float(value)
            except (TypeError, ValueError):
                return float(value[0])
    return float("nan")


def _pv_arrays(data_object: Any) -> dict[str, Any]:
    from vtk.util.numpy_support import vtk_to_numpy

    arrays: dict[str, Any] = {}
    if hasattr(data_object, "GetNumberOfColumns"):
        for index in range(data_object.GetNumberOfColumns()):
            array = data_object.GetColumn(index)
            if array is not None:
                arrays[array.GetName() or f"column_{index}"] = vtk_to_numpy(array)
        return arrays
    points = data_object.GetPoints() if hasattr(data_object, "GetPoints") else None
    if points is not None:
        arrays["Points"] = vtk_to_numpy(points.GetData())
    point_data = data_object.GetPointData() if hasattr(data_object, "GetPointData") else None
    if point_data is not None:
        for index in range(point_data.GetNumberOfArrays()):
            array = point_data.GetArray(index)
            if array is not None:
                arrays[array.GetName() or f"array_{index}"] = vtk_to_numpy(array)
    return arrays


def _pv_point(arrays: dict[str, Any], index: int) -> tuple[float, float, float]:
    if "Points" in arrays:
        point = arrays["Points"][index]
        return float(point[0]), float(point[1]), float(point[2])
    return (
        _pv_scalar(arrays, ("Points_X", "Points:0", "coordsX", "X"), index),
        _pv_scalar(arrays, ("Points_Y", "Points:1", "coordsY", "Y"), index),
        _pv_scalar(arrays, ("Points_Z", "Points:2", "coordsZ", "Z"), index),
    )


def _pv_main(arguments: Sequence[str]) -> None:
    import argparse
    from paraview import servermanager
    from paraview.simple import Delete, OpenFOAMReader, PlotOverLine

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--time", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-angle", type=float, required=True)
    parser.add_argument("--applied-rotation", type=float, required=True)
    args = parser.parse_args(list(arguments))

    marker = args.case.resolve() / "case.Foam"
    if not marker.is_file():
        fail(f"missing ParaView marker {marker}")
    line = line_geometry()
    reader = OpenFOAMReader(FileName=str(marker))
    for property_name, value in (
        ("MeshRegions", ["internalMesh"]),
        ("CellArrays", ["p"]),
        ("PointArrays", ["p"]),
        ("SkipZeroTime", 0),
    ):
        try:
            setattr(reader, property_name, value)
        except Exception:
            pass
    reader.UpdatePipelineInformation()
    available = sorted(float(value) for value in getattr(reader, "TimestepValues", []))
    if not any(math.isclose(args.time, value, abs_tol=1.0e-9) for value in available):
        Delete(reader)
        fail(f"requested reconstructed time {args.time:g} unavailable; have {available}")
    reader.UpdatePipeline(time=args.time)

    sampler = PlotOverLine(Input=reader)
    sampler.Point1 = list(line["sampled_start_m"])
    sampler.Point2 = list(line["sampled_end_m"])
    sampler.Resolution = LINE_SAMPLE_POINTS - 1
    sampler.ComputeTolerance = 0
    sampler.Tolerance = 1.0e-6
    sampler.UpdatePipeline(time=args.time)
    arrays = _pv_arrays(servermanager.Fetch(sampler))
    if not arrays:
        Delete(sampler)
        Delete(reader)
        fail("PlotOverLine returned no arrays")
    row_count = len(next(iter(arrays.values())))
    if row_count != LINE_SAMPLE_POINTS:
        fail(f"PlotOverLine returned {row_count} points; expected {LINE_SAMPLE_POINTS}")

    shift = R_OVER_L * math.sqrt(MACH_NUMBER * MACH_NUMBER - 1.0)
    rows: list[dict[str, Any]] = []
    for index in range(row_count):
        x, y, z = _pv_point(arrays, index)
        pressure = _pv_scalar(arrays, ("p", "p_0"), index)
        mask = _pv_scalar(arrays, ("vtkValidPointMask",), index)
        if not math.isfinite(mask):
            mask = 1.0 if math.isfinite(pressure) else 0.0
        valid = int(mask > 0.5 and math.isfinite(pressure))
        rows.append(
            {
                "trial_target_absolute_angle_deg": args.target_angle,
                "applied_stl_rotation_deg": args.applied_rotation,
                "time_s": args.time,
                "R_over_L": R_OVER_L,
                "sample_index": index,
                "x_m": x,
                "y_m": y,
                "z_m": z,
                "x_over_L_raw": x / REFERENCE_LENGTH_M,
                "x_equivalent_over_L": x / REFERENCE_LENGTH_M - shift,
                "p_Pa": pressure,
                "p_inf_Pa": P_INF_PA,
                "delta_p_Pa": pressure - P_INF_PA,
                "delta_p_over_p_inf": (pressure - P_INF_PA) / P_INF_PA,
                "valid_sample": valid,
            }
        )
    valid_count = sum(int(row["valid_sample"]) for row in rows)
    if valid_count != LINE_SAMPLE_POINTS:
        fail(f"only {valid_count}/{LINE_SAMPLE_POINTS} R/L=1 samples are valid")
    values = [float(row["delta_p_over_p_inf"]) for row in rows]
    amplitude = max(values) - min(values)
    if amplitude > 0:
        isolated_artifacts: list[int] = []
        for index in range(1, len(values) - 1):
            neighbor_difference = abs(values[index + 1] - values[index - 1])
            isolated_deviation = abs(
                values[index]
                - 0.5 * (values[index - 1] + values[index + 1])
            )
            if (
                isolated_deviation > 0.30 * amplitude
                and neighbor_difference < 0.02 * amplitude
            ):
                isolated_artifacts.append(index)
        if isolated_artifacts:
            fail(
                "isolated PlotOverLine artifacts at sample indices "
                f"{isolated_artifacts}"
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    Delete(sampler)
    Delete(reader)


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "_pv_extract":
            _pv_main(sys.argv[2:])
        else:
            main()
    except SweepError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
