"""The guidance of the code interface: the reference material a sandbox holds at guidance "full".

Three things are checked. What is fetched: the material is described by pins (URL, size, SHA-256) and built by
``client/fetch_reference.py``; nothing downloaded is kept in the repository, and nothing that is not the pinned
bytes gets into the folder. Where it is: in the sandbox at /opt/reference at guidance "full" and not at "none",
with the reader ``ref``. And that the worked examples run in the lab as they stand.

The tests of the fetch script need no network and no sandbox; the others are skipped where no sandbox with the
material can be started."""
import hashlib
import io
import json
import re
import tarfile

import pytest

from chipcal.schedule import sandbox as sandboxmod
from chipcal.schedule.sandbox import CLIENT_DIR, REFERENCE_HOME, Sandbox

from schedule_episodes import commit_gate, discover, session
from schedule_sandboxes import PROVIDERS, QUICK, ROOMY, guided, provider, run

SEED = 3_000_000
OWN = CLIENT_DIR / "reference"
EXAMPLES = sorted(path.name for path in (OWN / "examples").glob("*.py"))
fetch = sandboxmod._fetcher()


def archive(members) -> bytes:
    """A gzipped tar of (name, bytes or None for a symbolic link) members."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        for name, content in members:
            info = tarfile.TarInfo(name)
            if content is None:
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return raw.getvalue()


def pinned(data: bytes) -> dict:
    return {"url": "https://example.invalid/pkg-1.0.tar.gz", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def tree(root):
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


# ------------------------------------------------------------------ what is fetched
def test_the_repository_holds_pins_and_its_own_files_and_nothing_downloaded():
    """Third-party material is named, not stored: the folder next to the client holds only what this project
    wrote, and every source is a public https address with a size and a SHA-256."""
    assert tree(OWN) == ["README.md", *(f"examples/{name}" for name in EXAMPLES), "notes/tergite-autocalibration.md"]
    assert len(EXAMPLES) == 7
    pins = json.loads((CLIENT_DIR / "reference.json").read_text())
    assert sorted(pins["sources"]) == ["qblox-scheduler", "tergite-autocalibration"]
    for name, source in pins["sources"].items():
        entries = [source["archive"]] + [{**entry, "url": source["files"]["base"] + entry["path"]}
                                         for entry in source.get("files", {}).get("list", [])]
        for entry in entries:
            assert entry["url"].startswith("https://") and entry["bytes"] > 0, entry
            assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry
        assert re.fullmatch(r"[0-9a-f]{64}", source["tree_sha256"]) and source["version"] and source["license"]
    # The loose files of a source come from one commit of its public repository, never from a branch.
    listed = pins["sources"]["tergite-autocalibration"]["files"]
    assert re.fullmatch(r"[0-9a-f]{40}", listed["commit"]) and listed["commit"] in listed["base"]
    assert sandboxmod.pins()["qblox-scheduler"] == pins["sources"]["qblox-scheduler"]["version"]
    material = sandboxmod.reference_pins()
    assert set(material) == {"qblox-scheduler", "tergite-autocalibration", "chipcal"}
    assert material["chipcal"]["files"] == len(tree(OWN))
    assert material["tergite-autocalibration"] == {"version": pins["sources"]["tergite-autocalibration"]["version"],
                                                   "tree_sha256": pins["sources"]["tergite-autocalibration"]["tree_sha256"]}


def test_a_download_that_is_not_the_pinned_bytes_is_refused(tmp_path, monkeypatch):
    data = b"the pinned bytes"
    digest = hashlib.sha256(data).hexdigest()

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False
    asked = []

    def urlopen(request, timeout=None):
        asked.append(request.full_url)
        return Reply(b"other bytes of some size")
    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    with pytest.raises(fetch.FetchError, match="pinned are"):
        fetch.download("https://example.invalid/a", len(data), digest, tmp_path)
    assert asked == ["https://example.invalid/a"] and not list(tmp_path.iterdir())      # nothing unchecked is kept
    with pytest.raises(fetch.FetchError, match="only https"):
        fetch.download("http://example.invalid/a", len(data), digest, tmp_path)
    with pytest.raises(fetch.FetchError, match="only https"):
        fetch.download("file:///etc/passwd", len(data), digest, None)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda request, timeout=None: Reply(data))
    assert fetch.download("https://example.invalid/a", len(data), digest, tmp_path) == data
    # A kept download stands in for the network while it is the pinned bytes, and only then.
    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    assert fetch.download("https://example.invalid/a", len(data), digest, tmp_path) == data and len(asked) == 1
    (tmp_path / digest).write_bytes(b"changed on disk")
    with pytest.raises(fetch.FetchError, match="pinned are"):
        fetch.download("https://example.invalid/a", len(data), digest, tmp_path)


def test_only_the_listed_text_files_leave_an_archive(tmp_path):
    members = [("pkg-1.0/docs/a.md", b"# a\n"), ("pkg-1.0/docs/deep/b.md", b"# b\n"), ("pkg-1.0/docs/plot.png", b"\x89PNG"),
               ("pkg-1.0/setup.py", b"raise SystemExit\n"), ("pkg-1.0/docs/../../up.md", b"# up\n"),
               ("/pkg-1.0/docs/absolute.md", b"# abs\n"), ("other/docs/c.md", b"# c\n"), ("pkg-1.0/docs/link.md", None),
               ("pkg-1.0/docs/huge.md", b"x"*(fetch.FILE_LIMIT + 1))]
    assert fetch.from_archive(archive(members), "pkg-1.0/", ["docs/*.md"], tmp_path / "out") == 2
    assert tree(tmp_path / "out") == ["docs/a.md", "docs/deep/b.md"] and tree(tmp_path) == ["out/docs/a.md", "out/docs/deep/b.md"]
    with pytest.raises(fetch.FetchError, match="not a text file"):
        fetch.from_archive(archive([("pkg-1.0/docs/binary.md", b"\xff\xfe\x00")]), "pkg-1.0/", ["docs/*.md"], tmp_path / "two")
    for name in ("/etc/passwd", "../x", "a/../../x", "a\\b", "", "."):
        assert fetch._relative(name) is None, name
    assert str(fetch._relative("docs/a.md")) == "docs/a.md"


def test_a_folder_is_built_whole_or_not_at_all(tmp_path, monkeypatch):
    """The files kept from a source are checked against one pinned hash, and a folder that fails the check does
    not replace the one that is there."""
    data = archive([("pkg-1.0/docs/a.md", b"# a\n"), ("pkg-1.0/README.md", b"readme\n"), ("pkg-1.0/pkg/code.py", b"x = 1\n")])
    extra = b"# from the repository\n"
    served = {"https://example.invalid/pkg-1.0.tar.gz": data, "https://example.invalid/raw/docs/more.md": extra}
    monkeypatch.setattr(fetch, "download", lambda url, size, digest, cache: served[url])
    source = {"version": "1.0", "license": "Apache-2.0", "archive": pinned(data), "strip": "pkg-1.0/",
              "keep": ["docs/*.md", "README.md"],
              "files": {"base": "https://example.invalid/raw/", "list": [{"path": "docs/more.md", "bytes": len(extra),
                                                                          "sha256": hashlib.sha256(extra).hexdigest()}]}}
    said = []
    manifest = fetch.build(tmp_path / "reference", {"sources": {"pkg": source}}, None, say=said.append)
    assert tree(tmp_path / "reference") == sorted(["MANIFEST.json", "pkg/README.md", "pkg/docs/a.md", "pkg/docs/more.md",
                                                   *fetch.own_files()])
    assert manifest == json.loads((tmp_path / "reference" / "MANIFEST.json").read_text())
    assert manifest["sources"]["pkg"]["files"] == 3 and said == [f"pkg 1.0: 3 files, {len(b'# a' + b'readme' + extra) + 2} bytes"]
    assert manifest["own"] == fetch.expected({"sources": {}})["own"]
    # The notes on a source sit in its folder, and the examples are the repository's files.
    assert "tergite-autocalibration/READ_FIRST.md" in manifest["own"] and "notes" not in " ".join(manifest["own"])
    assert (tmp_path / "reference" / "examples" / EXAMPLES[0]).read_bytes() == (OWN / "examples" / EXAMPLES[0]).read_bytes()
    assert [p.name for p in tmp_path.iterdir()] == ["reference"]                         # no work folder is left
    # The same content pinned by its tree hash builds again; anything else is refused and the folder stays.
    pin = manifest["sources"]["pkg"]["tree_sha256"]
    assert fetch.build(tmp_path / "reference", {"sources": {"pkg": {**source, "tree_sha256": pin}}}, None, say=said.append) == manifest
    served["https://example.invalid/raw/docs/more.md"] = b"# something else\n"
    before = {name: (tmp_path / "reference" / name).read_bytes() for name in tree(tmp_path / "reference")}
    with pytest.raises(fetch.FetchError, match="tree hash"):
        fetch.build(tmp_path / "reference", {"sources": {"pkg": {**source, "tree_sha256": pin}}}, None, say=said.append)
    assert {name: (tmp_path / "reference" / name).read_bytes() for name in tree(tmp_path / "reference")} == before
    assert [p.name for p in tmp_path.iterdir()] == ["reference"]
    with pytest.raises(fetch.FetchError, match="bad file name"):
        bad = {**source, "files": {"base": "https://example.invalid/raw/", "list": [{"path": "../x.md", "bytes": 1, "sha256": "0"*64}]}}
        fetch.build(tmp_path / "reference", {"sources": {"pkg": bad}}, None, say=said.append)


def test_a_sandbox_takes_only_the_material_this_version_describes(tmp_path):
    wanted = fetch.expected(json.loads(fetch.PINS.read_text()))
    current = {"sources": {name: {**entry, "license": "x", "files": 1, "bytes": 1} for name, entry in wanted["sources"].items()},
               "own": dict(wanted["own"])}
    assert sandboxmod._current(current)
    name = sorted(wanted["own"])[0]
    assert not sandboxmod._current({**current, "own": {**current["own"], name: "0"*64}})
    assert not sandboxmod._current({**current, "own": {k: v for k, v in current["own"].items() if k != name}})
    source = sorted(wanted["sources"])[0]
    stale = {**current["sources"], source: {**current["sources"][source], "tree_sha256": "0"*64}}
    assert not sandboxmod._current({**current, "sources": stale})
    assert not sandboxmod._current({**current, "sources": {**current["sources"], "one-more": {"version": "1", "tree_sha256": "0"*64}}})
    for other in (None, [], "text", {}, {"own": wanted["own"]}, {"own": wanted["own"], "sources": []}):
        assert not sandboxmod._current(other)
    # The bubblewrap provider reads the manifest of the folder next to the client's packages.
    box = object.__new__(sandboxmod.Bubblewrap)
    box.venv, box.reference = tmp_path, tmp_path / "reference"
    box.material("none")
    with pytest.raises(sandboxmod.SandboxUnavailable, match="sandbox reference --target"):
        box.material("full")
    box.reference.mkdir()
    (box.reference / "MANIFEST.json").write_text(json.dumps(current))
    box.material("full")
    (box.reference / "MANIFEST.json").write_text("not json")
    with pytest.raises(sandboxmod.SandboxUnavailable):
        box.material("full")
    with pytest.raises(ValueError, match="guidance is one of"):
        box.material("some")
    with pytest.raises(ValueError, match="guidance is one of"):
        Sandbox(box, guidance="some")


# ------------------------------------------------------------------ in the sandbox
LOOK = """
import os
print(sorted(os.listdir("/opt/reference")) if os.path.isdir("/opt/reference") else None, "ref" in dir())
"""


@pytest.mark.parametrize("name", PROVIDERS)
def test_the_material_is_in_the_sandbox_at_full_guidance_only(name):
    current = session("2q1c", SEED)
    with Sandbox(provider(name), QUICK) as bare:
        assert bare.start(current.state())
        assert run(bare, current, LOOK).output.strip() in ("None False", "[] False")
    with Sandbox(guided(name), QUICK, "full") as box:
        assert box.guidance == "full" and box.start(current.state())
        assert run(box, current, LOOK).output.strip() == (
            "['MANIFEST.json', 'README.md', 'examples', 'qblox-scheduler', 'tergite-autocalibration'] True")
        # It is the folder this package describes, it cannot be written to, and it survives a restart.
        held = run(box, current, "import json\nprint(json.dumps(json.load(open('/opt/reference/MANIFEST.json'))))")
        assert sandboxmod._current(json.loads(held.output))
        tried = run(box, current, "open('/opt/reference/README.md', 'a').write('x')")
        assert tried.status == "error" and ("Read-only file system" in tried.output or "Permission denied" in tried.output)
        assert run(box, current, "import os\nos._exit(1)").status == "crashed"
        assert run(box, current, LOOK).output.strip().endswith("True")
        # It is reading material: neither chipcal nor the calibration suite nor its old scheduler can be imported.
        clean = run(box, current, "import importlib.util\nprint([importlib.util.find_spec(name) for name in "
                                  "('chipcal', 'tergite_autocalibration', 'quantify_scheduler')])")
        assert clean.output.strip() == "[None, None, None]"


READER = """
ref.ls()
print("--")
ref.find("cz_chevron/measurement")
print("--")
ref.grep(r"^from quantify_scheduler", "tergite-autocalibration", files="measurement.py", limit=2)
print("--")
ref.grep("coords", "examples", context=1, limit=1)
print("--")
ref.read("examples/01_readout_scan.py", start=1, lines=1)
print("--")
print(type(ref.text("tergite-autocalibration/READ_FIRST.md")).__name__, "quantify-scheduler 0.21" in ref.text("tergite-autocalibration/READ_FIRST.md"))
print(len(ref.text("installed/qblox_scheduler/__init__.py")) > 0, ref)
"""


def test_ref_reads_the_material_and_nothing_else():
    current = session("2q1c", SEED)
    with Sandbox(guided(), QUICK, "full") as box:
        assert box.start(current.state())
        done = run(box, current, READER)
        assert done.status == "ok", done.output
        listing, found, source, context, head, last = [part.strip("\n") for part in done.output.split("--\n")]
        assert [line.split()[0] for line in listing.splitlines()] == ["MANIFEST.json", "README.md", "examples/",
                                                                      "qblox-scheduler/", "tergite-autocalibration/", "installed/"]
        assert found == "tergite-autocalibration/tergite_autocalibration/lib/nodes/coupler/cz_chevron/measurement.py"
        lines = source.splitlines()
        assert all(re.match(r"tergite-autocalibration/.*measurement\.py:\d+: from quantify_scheduler", line) for line in lines[:2])
        assert len(lines) == 3 and lines[2].startswith("... and ") and "more matching lines" in lines[2]
        assert sum(re.match(r"examples/\S+\.py:\d+: ", line) is not None for line in context.splitlines()) == 1
        assert sum(re.match(r"examples/\S+\.py-\d+- ", line) is not None for line in context.splitlines()) == 2
        assert head.splitlines()[0].startswith("examples/01_readout_scan.py: lines 1 to 1 of ")
        assert last.splitlines()[0] == "str True" and last.splitlines()[1].startswith("True Reference('/opt/reference')")
        for outside in ("../../etc/passwd", "/etc/passwd", "examples/../../opt/chiplab/chiplab.py", "installed/os"):
            refused = run(box, current, f"ref.text({outside!r})")
            assert refused.status == "error" and "LabError" in refused.output, outside
        assert "is a folder" in run(box, current, "ref.text('examples')").output
        assert current.counters["requests"] == 0                 # reading is not a lab request


def test_every_worked_example_runs_in_the_lab_as_it_stands():
    """The examples are what the prompt points to and partly shows: each one, run as a cell on a chip whose
    frequencies and gate are committed, sends one request that the lab accepts, and prints its data."""
    current = session("2q1c", SEED)
    discover(current)
    commit_gate(current)
    with Sandbox(guided(), ROOMY, "full") as box:
        assert box.start(current.state())
        for name in EXAMPLES:
            source = (OWN / "examples" / name).read_text()
            same = run(box, current, f"import hashlib\nprint(hashlib.sha256(open({REFERENCE_HOME!r} + '/examples/{name}', 'rb').read()).hexdigest())")
            assert same.output.strip() == hashlib.sha256(source.encode()).hexdigest(), name
            before = dict(current.counters)
            done = run(box, current, source)
            assert done.status == "ok" and done.output.strip() and "Traceback" not in done.output, (name, done.output)
            changed = {key: value - before[key] for key, value in current.counters.items() if value != before[key]}
            assert changed == {"requests": 1}, (name, changed)
