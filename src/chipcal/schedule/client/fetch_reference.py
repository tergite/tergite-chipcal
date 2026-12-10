"""Fetch the reference material of the code track into a folder, from pinned public sources.

    python -I fetch_reference.py --target DIR

The material is what an agent may read in its sandbox (see reference/README.md): the documentation of the pinned
qblox-scheduler, and the source text and documentation of one public release of tergite-autocalibration. None of
it is kept in this repository: ``reference.json`` names each source by URL, size and SHA-256, and this script
downloads it, checks it, and writes the text files it keeps. The files written by this project (the README, the
worked examples, the notes on tergite-autocalibration) are copied from ``reference/`` next to this script.

Everything downloaded is data: it is hashed before it is read, archive members are taken one by one by name
(regular files only, inside the target, of the listed kinds, below a size limit), and nothing of it is executed.

It needs only the Python standard library, so that it runs in the image build as well as on the host.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
PINS = HERE / "reference.json"
OWN = HERE / "reference"
MANIFEST = "MANIFEST.json"
FILE_LIMIT = 2 << 20                  # one kept file
AGENT = "chipcal-reference-fetch"


class FetchError(RuntimeError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str, size: int, digest: str, cache: Path | None) -> bytes:
    """The bytes at ``url``, checked against the pinned size and hash. A file in ``cache`` named by the hash is
    used in place of the network when it matches."""
    held = cache / digest if cache is not None else None
    if held is not None and held.is_file():
        data = held.read_bytes()
        if len(data) == size and sha256(data) == digest:
            return data
    if not url.startswith("https://"):
        raise FetchError(f"{url}: only https sources are fetched")
    problem = None
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(request, timeout=120) as reply:
                data = reply.read(size + 1)
            break
        except OSError as error:                                   # URLError and timeouts are OSErrors
            problem = error
            time.sleep(2 + 3*attempt)
    else:
        raise FetchError(f"{url}: {problem}")
    if len(data) != size or sha256(data) != digest:
        raise FetchError(f"{url}: got {len(data)} bytes with SHA-256 {sha256(data)}, pinned are {size} bytes with {digest}")
    if held is not None:
        cache.mkdir(parents=True, exist_ok=True)
        held.write_bytes(data)
    return data


def _relative(name: str) -> PurePosixPath | None:
    """A member name as a relative path that stays below the folder it is written to, or None."""
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        return None
    if any("\\" in part or "\x00" in part for part in path.parts):
        return None
    return path


def _kept(path: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)


def from_archive(data: bytes, strip: str, keep, into: Path) -> int:
    """Write the kept text files of a tar archive below ``into``; returns how many."""
    count = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        for member in archive:
            if not member.isfile() or not member.name.startswith(strip):
                continue
            path = _relative(member.name[len(strip):])
            if path is None or not _kept(str(path), keep) or member.size > FILE_LIMIT:
                continue
            content = archive.extractfile(member).read(FILE_LIMIT + 1)
            if len(content) != member.size:
                raise FetchError(f"{member.name}: the archive member is not the size it states")
            write(into / path, content)
            count += 1
    return count


def write(path: Path, content: bytes) -> None:
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        raise FetchError(f"{path.name}: not a text file") from None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    path.chmod(0o644)


def tree_digest(root: Path) -> tuple[str, int, int]:
    """One hash over the names and contents of every file below ``root``; and how many files and bytes."""
    lines, size = [], 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        data = path.read_bytes()
        size += len(data)
        lines.append(f"{path.relative_to(root).as_posix()}\0{sha256(data)}\n")
    return sha256("".join(lines).encode()), len(lines), size


def own_files() -> dict:
    """The files this project writes itself, by their path in the reference folder."""
    found = {}
    for path in sorted(p for p in OWN.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        relative = path.relative_to(OWN)
        if relative.parts[0] == "notes":                           # notes/<source>.md -> <source>/READ_FIRST.md
            relative = Path(path.stem) / "READ_FIRST.md"
        found[relative.as_posix()] = path
    return found


def build(target: Path, pins: dict, cache: Path | None, say=print) -> dict:
    """Build the reference folder at ``target`` (replacing it) and return its manifest."""
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".reference-", dir=target.parent))
    try:
        manifest = {"sources": {}, "own": {}}
        for name, source in pins["sources"].items():
            folder = work / name
            archive = source["archive"]
            data = download(archive["url"], archive["bytes"], archive["sha256"], cache)
            count = from_archive(data, source["strip"], source["keep"], folder)
            listed = source.get("files")
            if listed:
                for entry in listed["list"]:
                    path = _relative(entry["path"])
                    if path is None:
                        raise FetchError(f"{name}: bad file name {entry['path']!r} in the pins")
                    write(folder / path, download(listed["base"] + entry["path"], entry["bytes"], entry["sha256"], cache))
                    count += 1
            digest, files, size = tree_digest(folder)
            if files != count:
                raise FetchError(f"{name}: {count} files were written but {files} are there")
            if source.get("tree_sha256") not in (None, digest):
                raise FetchError(f"{name}: the files kept have the tree hash {digest}, pinned is {source['tree_sha256']}")
            manifest["sources"][name] = {"version": source["version"], "license": source["license"],
                                         "files": files, "bytes": size, "tree_sha256": digest}
            say(f"{name} {source['version']}: {files} files, {size} bytes")
        for relative, path in own_files().items():
            write(work / relative, path.read_bytes())
            manifest["own"][relative] = sha256(path.read_bytes())
        (work / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
        for path in work.rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)
        work.chmod(0o755)
        old = None
        if target.exists():
            old = Path(tempfile.mkdtemp(prefix=".reference-old-", dir=target.parent))
            os.replace(target, old / "old")
        os.replace(work, target)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
        return manifest
    finally:
        shutil.rmtree(work, ignore_errors=True)


def expected(pins: dict) -> dict:
    """What the manifest of a current reference folder says: the pinned sources and this project's own files."""
    return {"sources": {name: {"version": source["version"], "tree_sha256": source.get("tree_sha256")}
                        for name, source in pins["sources"].items()},
            "own": {relative: sha256(path.read_bytes()) for relative, path in own_files().items()}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", type=Path, required=True, help="the folder to build (replaced when it exists)")
    parser.add_argument("--pins", type=Path, default=PINS)
    parser.add_argument("--cache", type=Path, default=None, help="keep the downloads here and use them again")
    parser.add_argument("--write-pins", action="store_true",
                        help="for maintainers: write the tree hashes of what was kept into the pins file")
    args = parser.parse_args(argv)
    pins = json.loads(args.pins.read_text())
    if args.write_pins:
        for source in pins["sources"].values():
            source.pop("tree_sha256", None)
    try:
        manifest = build(args.target, pins, args.cache)
    except FetchError as problem:
        print(f"reference material: {problem}", file=sys.stderr)
        return 1
    if args.write_pins:
        for name, source in pins["sources"].items():
            source["tree_sha256"] = manifest["sources"][name]["tree_sha256"]
        args.pins.write_text(json.dumps(pins, indent=1) + "\n")
    print(args.target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
