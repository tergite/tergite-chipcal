"""The sandbox: the process the agent's code runs in, seen from the trusted side.

The agent's Python, qblox-scheduler, QCoDeS and the dummy Cluster run in an interpreter that shares nothing
with this process but two pipes. The boundary is the operating system's: a bubblewrap sandbox (new user, pid,
network, ipc and uts namespaces, a file tree that holds the client's Python environment read-only and an empty
scratch directory) or a docker container (no network, read-only image). Nothing here filters, parses or
restricts the code itself.

With ``guidance="full"`` the tree also holds reference material, read-only at /opt/reference: documentation of the
instrument software and the public source of a calibration suite, fetched from pinned public sources when the
client environment is set up (``client/reference.json``, ``client/fetch_reference.py``). It is reading material
about the software and the method, never about the chip. With ``guidance="none"`` the folder is not there.

What crosses the pipes is one JSON object per line:

    to the sandbox      {"t": "hello", "state": {...}}                 once per interpreter: the public lab state
                        {"t": "exec", "n": 3, "code": "..."}           run this code
                        {"t": "reply", "body": {...}}                  the answer to a request
    from the sandbox    {"t": "ready"}                                 the interpreter is up
                        {"t": "request", "body": {...}}                a protocol request (chipcal.schedule.session)
                        {"t": "done", "n": 3, "ok": true, "output": "..."}

Every line from the sandbox is read as untrusted text: bounded in length, parsed by the strict JSON reader of
``chipcal.schedule.events``, checked key by key. Nothing from it is imported, unpickled or evaluated.

One ``Sandbox`` belongs to one episode. It keeps one interpreter alive between the turns; an execution that
runs out of CPU time, wall time or protocol, or kills its interpreter, ends with the interpreter destroyed and
a new, empty one started in its place. ``close`` destroys it on every exit path.
"""
from __future__ import annotations

import functools
import glob
import hashlib
import importlib.util
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from chipcal.schedule import events as ev

CLIENT_DIR = Path(__file__).resolve().parent / "client"
CLIENT_FILE = CLIENT_DIR / "chiplab.py"
CLIENT_HOME = "/opt/chiplab"                      # where the client file sits inside the sandbox
PYTHON_HOME = "/opt/python"                       # the Python installation, inside a bubblewrap sandbox
VENV_HOME = "/opt/venv"                           # the client's packages, inside a bubblewrap sandbox
WORK_DIR = "/lab"                                 # the sandbox's scratch directory
REFERENCE_HOME = "/opt/reference"                 # the reference material, inside a sandbox that is given it
GUIDANCE = ("full", "none")                       # with the reference material, or without it
BOOT = ("-B", "-s", "-c", "import chiplab; chiplab.main()")
DEFAULT_PYTHON = Path.home() / ".cache" / "chipcal-client" / "venv" / "bin" / "python"
DOCKER_IMAGE = "chipcal-client:2"
STATUSES = ("ok", "error", "timeout", "crashed", "lost")

RESTARTED = ("The Python interpreter was restarted: variables, imports and files from earlier code are gone. "
             "The lab itself is unchanged.")
NO_OUTPUT = "(the code printed nothing)"


def pins() -> dict:
    """The pinned versions of the client's instrument stack, from the client's requirements files. A package
    taken from one commit of its repository is listed with that commit."""
    found = {}
    for line in (CLIENT_DIR / "requirements.txt").read_text().splitlines():
        match = re.fullmatch(r"\s*([A-Za-z0-9_.-]+)==([A-Za-z0-9_.-]+)\s*", line)
        if match:
            found[match.group(1).lower()] = match.group(2)
    for line in (CLIENT_DIR / "requirements-nodeps.txt").read_text().splitlines():
        match = re.match(r"\s*([A-Za-z0-9_.-]+)\s*@\s*\S*?/archive/([0-9a-f]{40})/", line)
        if match:
            found[match.group(1).lower()] = match.group(2)
    return found


class SandboxUnavailable(RuntimeError):
    """No sandbox can be started on this machine as configured. The message says what is missing."""


@functools.lru_cache(maxsize=None)
def _fetcher():
    """``client/fetch_reference.py`` as a module. It is this project's own file and needs the standard library
    only; it sits in the client directory because the image build needs it there."""
    spec = importlib.util.spec_from_file_location("chipcal_fetch_reference", CLIENT_DIR / "fetch_reference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_pins() -> dict:
    """What the reference material is made of: every pinned source with its version and the hash of the files
    kept from it, and one hash over this project's own files in it."""
    fetch = _fetcher()
    wanted = fetch.expected(json.loads(fetch.PINS.read_text()))
    own = hashlib.sha256("".join(f"{name}\0{digest}\n" for name, digest in sorted(wanted["own"].items())).encode())
    return {**wanted["sources"], "chipcal": {"files": len(wanted["own"]), "tree_sha256": own.hexdigest()}}


def _current(manifest) -> bool:
    """Whether a reference folder with this manifest is the one this package describes."""
    fetch = _fetcher()
    wanted = fetch.expected(json.loads(fetch.PINS.read_text()))
    if type(manifest) is not dict or manifest.get("own") != wanted["own"]:
        return False
    held = manifest.get("sources")
    return type(held) is dict and {name: {"version": entry.get("version"), "tree_sha256": entry.get("tree_sha256")}
                                   for name, entry in held.items() if type(entry) is dict} == wanted["sources"]


def _guidance(level: str) -> str:
    if level not in GUIDANCE:
        raise ValueError(f"guidance is one of {list(GUIDANCE)}, not {level!r}")
    return level


@dataclass(frozen=True)
class Limits:
    """What one sandbox may use. An execution over a limit is stopped, and the agent is told which limit."""
    start_s: float = 180.0            # wall time for a new interpreter to come up
    cpu_s: float = 120.0              # CPU time of one execution, all of the sandbox's processes together
    wall_s: float = 600.0             # wall time of one execution, not counting the time the lab takes to answer
    memory_bytes: int = 6 << 30       # address space of each process in the sandbox
    file_bytes: int = 64 << 20        # largest file the sandbox may write into its scratch space
    output_chars: int = 20_000        # printed output returned from one execution
    line_bytes: int = ev.CAPS.request_bytes + 65_536      # one protocol line from the sandbox
    messages: int = 512               # protocol lines one execution may send
    flood_bytes: int = 64 << 20       # bytes of over-long lines one execution may send before it is stopped
    starts: int = 3                   # attempts to start an interpreter before the sandbox counts as lost

    def message(self, status: str, detail: str = "") -> str:
        if status == "timeout":
            return (f"The code was stopped: it ran past a limit of this sandbox ({self.cpu_s:g} s of CPU time or "
                    f"{self.wall_s:g} s of wall time for one execution).")
        if status == "crashed":
            return "The code was stopped: the Python interpreter exited or stopped answering" + (f" ({detail})." if detail else ".")
        return "The sandbox could not be restarted. The episode ends here and the chip is scored as it stands."


@dataclass(frozen=True)
class Execution:
    """The outcome of one execution. ``status`` is ok (ran to the end), error (the code raised), timeout or
    crashed (the interpreter was destroyed and replaced), or lost (it could not be replaced)."""
    status: str
    output: str
    truncated: bool = False
    restarted: bool = False


# ---------------------------------------------------------------------------------------------------------------
# Providers: how the interpreter is started behind an operating-system boundary.
def client_python(python=None) -> Path:
    """The client interpreter: ``python``, else $CHIPCAL_CLIENT_PYTHON, else the default location."""
    chosen = Path(python or os.environ.get("CHIPCAL_CLIENT_PYTHON") or DEFAULT_PYTHON).expanduser()
    if not chosen.exists():
        raise SandboxUnavailable(
            f"no client interpreter at {chosen}: create a virtual environment with the packages of "
            f"{CLIENT_DIR / 'requirements.txt'} (python -m chipcal.schedule.sandbox setup) or set CHIPCAL_CLIENT_PYTHON")
    return chosen


def _holds_chipcal(root: Path) -> bool:
    patterns = ("lib/python*/site-packages/chipcal", "lib/python*/site-packages/tergite_chipcal*",
                "lib/python*/site-packages/__editable__*chipcal*", "lib/python*/dist-packages/chipcal")
    return any(glob.glob(str(root / pattern)) for pattern in patterns)


class Bubblewrap:
    """A bubblewrap sandbox: its own user, pid, network, ipc and uts namespaces and its own file tree.

    The tree holds, read-only and at fixed paths, the Python installation the client's virtual environment was
    made from (/opt/python), that environment's packages (/opt/venv), the system's shared libraries and the
    client file; and an empty scratch directory. No home directory, no repository, no network device but an
    unconfigured loopback, and no /proc: a mount table would name the host directories those trees come from.
    With guidance the reference material that ``setup`` put next to the packages is at /opt/reference."""
    name = "bubblewrap"
    counts_cpu = True

    def __init__(self, python=None, bwrap: str = "bwrap"):
        self.bwrap = shutil.which(bwrap)
        if self.bwrap is None:
            raise SandboxUnavailable("bubblewrap (bwrap) is not installed")
        self.python = client_python(python)
        self.venv = self.python.parent.parent
        self.reference = self.venv / "reference"
        if not (self.venv / "pyvenv.cfg").exists():
            raise SandboxUnavailable(f"{self.python} is not the interpreter of a virtual environment")
        self.interpreter = self.python.resolve()
        self.base = self.interpreter.parent.parent
        if str(self.base) in ("/", "/usr", "/usr/local"):
            raise SandboxUnavailable("the client environment is made from the system's Python; make it from a "
                                     "self-contained one (python -m chipcal.schedule.sandbox setup)")
        for root in {self.venv, self.base}:
            if _holds_chipcal(root):
                raise SandboxUnavailable(f"{root} has chipcal installed; the client environment must not hold the "
                                         "environment's own package")

        self.check()

    def check(self) -> None:
        """Start the sandbox once with an empty program; raises ``SandboxUnavailable`` with the reason it fails."""
        argv = self.command(Limits(), program=("-B", "-s", "-c", "import chiplab"))
        try:
            done = subprocess.run(argv, capture_output=True, timeout=300, cwd="/", env={"PATH": os.defpath})
        except (OSError, subprocess.TimeoutExpired) as problem:
            raise SandboxUnavailable(f"bubblewrap could not be run: {problem}") from problem
        if done.returncode != 0:
            reason = done.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["no message"]
            raise SandboxUnavailable(f"the client does not start under bubblewrap: {reason[0][:300]}")

    def material(self, guidance: str) -> None:
        """Raise ``SandboxUnavailable`` when the reference material this level of guidance needs is not there."""
        if _guidance(guidance) == "none":
            return
        try:
            manifest = json.loads((self.reference / "MANIFEST.json").read_text())
        except (OSError, ValueError):
            manifest = None
        if not _current(manifest):
            raise SandboxUnavailable(f"the reference material at {self.reference} is missing or not this version's: "
                                     f"python -m chipcal.schedule.sandbox reference --target {self.venv}")

    def environment(self) -> dict:
        return {"PATH": f"{VENV_HOME}/bin", "HOME": WORK_DIR, "TMPDIR": "/tmp", "LANG": "C.UTF-8",
                "TZ": "UTC", "PYTHONPATH": CLIENT_HOME, "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": "/tmp/matplotlib",
                "QT_QPA_PLATFORM": "offscreen"}

    def command(self, limits: Limits, program=BOOT, guidance: str = "none") -> list[str]:
        argv = [self.bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--hostname", "lab",
                "--dev", "/dev", "--tmpfs", "/tmp", "--dir", WORK_DIR, "--dir", CLIENT_HOME]
        if _guidance(guidance) == "full":
            argv += ["--ro-bind", str(self.reference), REFERENCE_HOME]
        for directory in ("/usr/lib", "/usr/lib64", "/usr/lib32"):
            if os.path.isdir(directory):
                argv += ["--ro-bind", directory, directory]
                for hidden in sorted(glob.glob(directory + "/python*")):      # the system's own Python packages
                    argv += ["--tmpfs", hidden]
        for link in ("/lib", "/lib64", "/lib32"):
            if os.path.islink(link):
                argv += ["--symlink", os.readlink(link), link]
            elif os.path.isdir(link):
                argv += ["--ro-bind", link, link]
        # A shell and nothing else of /bin: the dummy Cluster starts its Q1ASM assembler through one.
        argv += ["--ro-bind", os.path.realpath("/bin/sh"), "/bin/sh"]
        argv += ["--ro-bind", str(self.base), PYTHON_HOME,
                 "--ro-bind", str(self.venv / "lib"), f"{VENV_HOME}/lib",
                 "--ro-bind", str(CLIENT_DIR / "pyvenv.cfg"), f"{VENV_HOME}/pyvenv.cfg",
                 "--dir", f"{VENV_HOME}/bin",
                 "--symlink", f"{PYTHON_HOME}/bin/{self.interpreter.name}", f"{VENV_HOME}/bin/python",
                 "--ro-bind", str(CLIENT_FILE), f"{CLIENT_HOME}/{CLIENT_FILE.name}", "--chdir", WORK_DIR]
        for key, value in self.environment().items():
            argv += ["--setenv", key, value]
        return argv + [f"{VENV_HOME}/bin/python", *program]

    def rlimits(self, limits: Limits) -> dict:
        """Resource limits set before bubblewrap starts; they are inherited and cannot be raised inside."""
        return {"RLIMIT_AS": limits.memory_bytes, "RLIMIT_FSIZE": limits.file_bytes, "RLIMIT_CORE": 0}

    def kill(self, process) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)       # bubblewrap; the namespace dies with its first process
        except (ProcessLookupError, PermissionError):
            pass


class Docker:
    """A docker container from an image that holds the client's packages, the client file and nothing else of
    the environment: no network, a read-only root, an in-memory scratch directory, every capability dropped, and
    no mount from the host.

    Build the image from ``chipcal/schedule/client/Dockerfile``, and again whenever the client file changes: an
    image with another client file is refused. One execution is bounded by wall time only: the container's CPU
    time is not read. The image holds the reference material at /opt/reference; without guidance an empty
    read-only file system is mounted over it."""
    name = "docker"
    counts_cpu = False

    def __init__(self, image: str = DOCKER_IMAGE, docker: str = "docker"):
        self.docker = shutil.which(docker)
        if self.docker is None:
            raise SandboxUnavailable("docker is not installed")
        self.image = image
        found = subprocess.run([self.docker, "image", "inspect", image], capture_output=True, timeout=60)
        if found.returncode != 0:
            raise SandboxUnavailable(f"docker image {image} is not built: docker build -t {image} {CLIENT_DIR}")
        self.check()

    def check(self) -> None:
        """Start a container once; raises ``SandboxUnavailable`` when the client does not start in it or the
        image's client file is not this package's."""
        inside, listed = f"{CLIENT_HOME}/{CLIENT_FILE.name}", f"{REFERENCE_HOME}/MANIFEST.json"
        digest = ("import hashlib, os\n"
                  f"print(hashlib.sha256(open({inside!r}, 'rb').read()).hexdigest() if os.path.exists({inside!r}) else 'none')\n"
                  f"print(open({listed!r}).read().replace(chr(10), ' ') if os.path.exists({listed!r}) else 'null')\n"
                  "import chiplab")
        argv = self.command(Limits(), program=("-B", "-s", "-c", digest), guidance="full")
        argv.remove("-i")
        try:
            done = subprocess.run(argv, capture_output=True, timeout=600)
        except (OSError, subprocess.TimeoutExpired) as problem:
            raise SandboxUnavailable(f"docker could not be run: {problem}") from problem
        held, _, manifest = done.stdout.decode(errors="replace").strip().partition("\n")
        try:
            self.manifest = ev.loads(manifest.encode(), limit=1 << 20) if manifest else None
        except ev.Rejected:
            self.manifest = None
        if held and held != hashlib.sha256(CLIENT_FILE.read_bytes()).hexdigest():
            raise SandboxUnavailable(f"the docker image {self.image} holds "
                                     + ("no client file" if held == "none" else "another version of the client file")
                                     + f"; build it again: docker build -t {self.image} {CLIENT_DIR}")
        if done.returncode != 0 or not held:
            reason = done.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["no message"]
            raise SandboxUnavailable(f"the client does not start in the docker image {self.image}: {reason[0][:300]}")

    def material(self, guidance: str) -> None:
        """Raise ``SandboxUnavailable`` when the image does not hold the reference material this guidance needs."""
        if _guidance(guidance) == "full" and not _current(self.manifest):
            raise SandboxUnavailable(f"the docker image {self.image} holds no reference material, or another "
                                     f"version's; build it again: docker build -t {self.image} {CLIENT_DIR}")

    def command(self, limits: Limits, program=BOOT, guidance: str = "none") -> list[str]:
        # A name of our own, so the container can be killed; it never reaches the agent or a log.
        name = "chipcal-" + os.urandom(8).hex()
        hidden = [] if _guidance(guidance) == "full" else ["--tmpfs", f"{REFERENCE_HOME}:ro,size=1m,mode=0555"]
        megabytes = max(limits.memory_bytes >> 20, 256)
        # Two memory limits: the container's, which kills, and each process's data size, which makes an
        # allocation fail first, so that code asking for too much gets a MemoryError and keeps its interpreter
        # (docker cannot set the address-space limit the bubblewrap provider uses).
        data = megabytes << 20
        return [self.docker, "run", "--rm", "-i", "--name", name, "--hostname", "lab", "--network", "none",
                "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "256",
                "--cpus", "1", "--memory", f"{megabytes}m", "--memory-swap", f"{megabytes}m",
                "--ulimit", f"data={data}:{data}", "--ulimit", "core=0:0", "--user", "65534:65534",
                "--tmpfs", f"{WORK_DIR}:rw,size=256m,mode=1777", "--tmpfs", "/tmp:rw,size=64m,mode=1777", *hidden,
                "--workdir", WORK_DIR, "--env", f"HOME={WORK_DIR}", "--env", f"PYTHONPATH={CLIENT_HOME}",
                "--env", "PYTHONHASHSEED=0", "--env", "OMP_NUM_THREADS=1", "--env", "OPENBLAS_NUM_THREADS=1",
                "--env", "MPLBACKEND=Agg", "--env", "MPLCONFIGDIR=/tmp/matplotlib", "--env", "TZ=UTC",
                self.image, "python", *program]

    def rlimits(self, limits: Limits) -> dict:
        return {}                                # the container's limits are docker's own (see ``command``)

    def kill(self, process) -> None:
        """Stop the container, then the docker client that was attached to it. Never raises: this runs on every
        exit path, also for a process that never became a container."""
        argv = list(process.args)
        if "--name" in argv[:-1]:
            try:
                subprocess.run([self.docker, "kill", argv[argv.index("--name") + 1]], capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def provider(name: str | None = None, **options):
    """The sandbox provider called ``name`` (bubblewrap or docker); without a name, $CHIPCAL_SANDBOX, else the first
    that works here. Raises ``SandboxUnavailable`` with every reason when none does."""
    name = name or os.environ.get("CHIPCAL_SANDBOX")
    kinds = {"bubblewrap": Bubblewrap, "docker": Docker}
    if name is not None:
        if name not in kinds:
            raise SandboxUnavailable(f"unknown sandbox {name!r}; there are {sorted(kinds)}")
        return kinds[name](**options)
    reasons = []
    for kind in (Bubblewrap, Docker):
        try:
            return kind(**options)
        except SandboxUnavailable as problem:
            reasons.append(f"{kind.name}: {problem}")
        except TypeError:
            continue
    raise SandboxUnavailable("; ".join(reasons))


# ---------------------------------------------------------------------------------------------------------------
def _tree_cpu_seconds(root: int) -> float:
    """CPU time used so far by a process and everything below it, running or finished."""
    total, stack, seen = 0, [root], set()
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            with open(f"/proc/{pid}/stat") as handle:
                stat = handle.read()
            fields = stat[stat.rindex(")") + 2:].split()
            total += int(fields[11]) + int(fields[12]) + int(fields[13]) + int(fields[14])
            for task in os.listdir(f"/proc/{pid}/task"):
                with open(f"/proc/{pid}/task/{task}/children") as handle:
                    stack += [int(child) for child in handle.read().split()]
        except (OSError, ValueError, IndexError):
            continue
    return total/os.sysconf("SC_CLK_TCK")


class _Stopped(Exception):
    def __init__(self, status, detail=""):
        self.status, self.detail = status, detail


# Sets resource limits and becomes the sandbox command. A program of its own in place of ``preexec_fn``, which
# is not safe in a process that has other threads; every episode of a parallel run starts its sandbox from one.
_LAUNCH = ("import json, os, resource, sys\n"
           "for name, value in json.loads(sys.argv[1]).items():\n"
           "    resource.setrlimit(getattr(resource, name), (value, value))\n"
           "os.execv(sys.argv[2], sys.argv[2:])\n")


def _launch(provider, limits: Limits, guidance: str = "none") -> list[str]:
    command = provider.command(limits) if guidance == "none" else provider.command(limits, guidance=guidance)
    rlimits = provider.rlimits(limits)
    if not rlimits:
        return command
    return [sys.executable, "-I", "-S", "-c", _LAUNCH, ev.dumps(rlimits), *command]


class _Interpreter:
    """One interpreter process and its two pipes."""

    def __init__(self, provider, limits: Limits, guidance: str = "none"):
        self.provider, self.limits = provider, limits
        self.process = subprocess.Popen(
            _launch(provider, limits, guidance), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            start_new_session=True, close_fds=True, cwd="/", env={"PATH": os.defpath})
        self._fd = self.process.stdout.fileno()
        os.set_blocking(self._fd, False)
        self._buffer, self._skipping = bytearray(), False
        self.dropped = 0                          # bytes of over-long lines thrown away in this execution

    def cpu(self) -> float:
        return _tree_cpu_seconds(self.process.pid) if self.provider.counts_cpu else 0.0

    def send(self, message) -> None:
        try:
            self.process.stdin.write(ev.dumps(message).encode() + b"\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as problem:
            raise _Stopped("crashed", "its input is closed") from problem

    def receive(self, wall_s: float, cpu_until: float | None):
        """The next line from the interpreter: (JSON value, None), or (None, why it is not one). A line longer
        than the protocol allows is read to its end and dropped. Raises ``_Stopped`` when the time runs out, the
        interpreter is gone, or it sends more than a request could ever hold."""
        deadline = time.monotonic() + wall_s
        limit = self.limits.line_bytes
        while True:
            end = self._buffer.find(b"\n")
            if end >= 0:
                line = bytes(self._buffer[:end])
                del self._buffer[:end + 1]
                if self._skipping or len(line) > limit:
                    self._skipping = False
                    self.dropped += len(line)
                    return None, f"request larger than {ev.CAPS.request_bytes} bytes"
                try:
                    return ev.loads(line, limit=limit), None
                except ev.Rejected as problem:
                    return None, str(problem)
            if self._skipping or len(self._buffer) > limit:
                self._skipping = True
                self.dropped += len(self._buffer)
                self._buffer.clear()
                if self.dropped > self.limits.flood_bytes:
                    raise _Stopped("crashed", "it sent more data than the protocol allows")
            left = deadline - time.monotonic()
            if left <= 0 or (cpu_until is not None and self.cpu() > cpu_until):
                raise _Stopped("timeout")
            ready, _, _ = select.select([self._fd], [], [], min(left, 0.25))
            if not ready:
                continue
            try:
                chunk = os.read(self._fd, 1 << 16)
            except BlockingIOError:
                continue
            except OSError as problem:
                raise _Stopped("crashed", "its output is closed") from problem
            if not chunk:
                raise _Stopped("crashed", "it exited")
            self._buffer += chunk

    def destroy(self) -> None:
        self.provider.kill(self.process)
        for stream in (self.process.stdin, self.process.stdout):
            try:
                stream.close()
            except OSError:
                pass
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=30)


class Sandbox:
    """The sandbox of one episode. ``guidance`` says whether it holds the reference material ("full") or not
    ("none"); a provider that has no current copy of the material refuses "full" with ``SandboxUnavailable``."""

    def __init__(self, provider, limits: Limits = Limits(), guidance: str = "none"):
        self.provider, self.limits, self.guidance = provider, limits, _guidance(guidance)
        if self.guidance != "none":
            provider.material(self.guidance)
        self._interpreter = None
        self._executions = 0
        self.lost = False
        self.starts = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        """Destroy the interpreter. Safe to call more than once."""
        interpreter, self._interpreter = self._interpreter, None
        if interpreter is not None:
            interpreter.destroy()

    def start(self, state: dict) -> bool:
        """Start a new, empty interpreter that knows the public lab ``state``. False when it cannot be started
        after ``limits.starts`` attempts; the sandbox is then lost."""
        self.close()
        for _ in range(self.limits.starts):
            interpreter = None
            try:
                interpreter = _Interpreter(self.provider, self.limits, self.guidance)
                self.starts += 1
                interpreter.send({"t": "hello", "state": state})
                answer, _ = interpreter.receive(self.limits.start_s, None)
                if type(answer) is dict and answer.get("t") == "ready":
                    self._interpreter = interpreter
                    return True
            except (_Stopped, OSError):
                pass
            if interpreter is not None:
                interpreter.destroy()
        self.lost = True
        return False

    def execute(self, code: str, handle, state) -> Execution:
        """Run ``code`` in the episode's interpreter.

        ``handle(request, problem) -> reply`` answers the code's protocol requests (``Session.handle``); for a
        line that is not a request it is given ``None`` and the reason. ``state()`` returns the public lab state
        a replacement interpreter starts from."""
        if self.lost:
            return Execution("lost", self.limits.message("lost"))
        if self._interpreter is None and not self.start(state()):
            return Execution("lost", self.limits.message("lost"))
        interpreter, limits = self._interpreter, self.limits
        self._executions += 1
        number = self._executions
        try:
            interpreter.send({"t": "exec", "n": number, "code": code, "output_chars": limits.output_chars})
            interpreter.dropped = 0
            wall_left = limits.wall_s
            cpu_until = interpreter.cpu() + limits.cpu_s if self.provider.counts_cpu else None
            for _ in range(limits.messages):
                waited = time.monotonic()
                message, problem = interpreter.receive(wall_left, cpu_until)
                wall_left -= time.monotonic() - waited
                if type(message) is dict and message.get("t") == "done":
                    if message.get("n") != number:
                        continue                              # the end of an execution that is not this one
                    return self._finished(message)
                if type(message) is dict and message.get("t") == "request":
                    reply = handle(message.get("body"), None)
                else:
                    reply = handle(None, problem or "a line from the code is not a protocol message")
                interpreter.send({"t": "reply", "body": reply})
            raise _Stopped("crashed", "it sent more protocol lines than one execution may")
        except _Stopped as stopped:
            self.close()
            restarted = self.start(state())
            text = limits.message(stopped.status, stopped.detail)
            if not restarted:
                return Execution("lost", text + "\n" + limits.message("lost"))
            return Execution(stopped.status, text + "\n" + RESTARTED, restarted=True)

    def _finished(self, message) -> Execution:
        output = message.get("output")
        if type(output) is not str or type(message.get("ok")) is not bool:
            return Execution("error", "(the output of the code could not be read)")
        limit = self.limits.output_chars
        truncated = bool(message.get("truncated")) or len(output) > limit
        return Execution("ok" if message["ok"] else "error", output[:limit], truncated=truncated)


# ---------------------------------------------------------------------------------------------------------------
def fetch_reference(target=None) -> Path:
    """Download the reference material into the client environment at ``target`` and return its folder.

    The sources are pinned by URL and hash in ``client/reference.json``; nothing of them is kept in this
    repository. The downloads are kept next to the folder, so building it again needs no network."""
    target = Path(target or DEFAULT_PYTHON.parent.parent).expanduser()
    fetch = _fetcher()
    try:
        fetch.build(target / "reference", json.loads(fetch.PINS.read_text()), target / "reference-downloads")
    except fetch.FetchError as problem:
        raise SandboxUnavailable(f"the reference material could not be fetched: {problem}") from problem
    return target / "reference"


def setup(target=None, python: str = "3.12", reference: bool = True) -> Path:
    """Create the client's virtual environment with the pinned packages and return its interpreter.

    ``requirements.txt`` holds the releases; ``requirements-nodeps.txt`` holds what is installed from one commit's
    archive, by hash and without its own dependency list. With ``reference`` the reference material is fetched
    into the environment as well (``fetch_reference``)."""
    target = Path(target or DEFAULT_PYTHON.parent.parent).expanduser()
    requirements, alone = CLIENT_DIR / "requirements.txt", CLIENT_DIR / "requirements-nodeps.txt"
    # An environment made earlier (other pins, after an upgrade) is replaced whole, so that nothing of the old
    # stack stays importable. A folder that is not a virtual environment is not cleared: the tools refuse it.
    clear = ["--clear"] if (target / "pyvenv.cfg").is_file() else []
    uv = shutil.which("uv")
    if uv is not None:
        interpreter = str(target / "bin" / "python")
        subprocess.run([uv, "venv", "--python", python, "--python-preference", "only-managed", *clear, str(target)], check=True)
        subprocess.run([uv, "pip", "install", "--python", interpreter, "-r", str(requirements)], check=True)
        subprocess.run([uv, "pip", "install", "--python", interpreter, "--no-deps", "-r", str(alone)], check=True)
    else:
        subprocess.run([sys.executable, "-m", "venv", *clear, str(target)], check=True)
        subprocess.run([str(target / "bin" / "python"), "-m", "pip", "install", "-r", str(requirements)], check=True)
        subprocess.run([str(target / "bin" / "python"), "-m", "pip", "install", "--no-deps", "-r", str(alone)], check=True)
    if reference:
        fetch_reference(target)
    return target / "bin" / "python"


def main():
    import argparse
    parser = argparse.ArgumentParser(description="The sandbox of the schedule protocol.")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("setup", help="create the client's virtual environment with the pinned packages "
                                             "and fetch the reference material into it")
    make.add_argument("--target", type=Path, default=None, help=f"default {DEFAULT_PYTHON.parent.parent}")
    make.add_argument("--python", default="3.12")
    make.add_argument("--no-reference", action="store_true", help="leave the reference material out (guidance none only)")
    again = commands.add_parser("reference", help="fetch the reference material into an existing client environment")
    again.add_argument("--target", type=Path, default=None, help=f"default {DEFAULT_PYTHON.parent.parent}")
    commands.add_parser("check", help="say which sandbox would be used here, and whether it holds the reference material")
    args = parser.parse_args()
    if args.command == "setup":
        print(setup(args.target, args.python, reference=not args.no_reference))
        return
    if args.command == "reference":
        try:
            print(fetch_reference(args.target))
        except SandboxUnavailable as problem:
            raise SystemExit(str(problem))
        return
    try:
        chosen = provider()
    except SandboxUnavailable as problem:
        raise SystemExit(f"no sandbox: {problem}")
    try:
        chosen.material("full")
        print(chosen.name, "with the reference material")
    except SandboxUnavailable as problem:
        print(chosen.name, f"without the reference material ({problem})")


if __name__ == "__main__":
    main()
