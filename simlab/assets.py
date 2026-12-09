"""Fetch and verify pinned public robot assets into ~/.cache/g1-sim-bench/<name>-<sha7>/.

Each file is listed from the pinned commit's git tree and checked against its git blob
SHA-1 and size before it is written. No repository code is run. Usage:

    python -m simlab.assets fetch g1_menagerie g1_urdf
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

CACHE = Path("~/.cache/g1-sim-bench").expanduser()

# name -> (GitHub repo, pinned commit, folder inside the repo, licence note)
ASSETS = {
    "g1_menagerie": ("google-deepmind/mujoco_menagerie", "526cc497b73413ecd990200b926be9357c6e6b26",
                     "unitree_g1", "BSD-3-Clause (Unitree), MuJoCo Menagerie"),
    "g1_urdf": ("unitreerobotics/unitree_ros", "de7f712acbe0b9dde77ca4e1c35183396c2a9b82",
                "robots/g1_description", "BSD-3-Clause (Unitree)"),
}


def _get(url, timeout=60):
    request = Request(url, headers={"User-Agent": "robotics-asset-fetch"})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def cache_dir(name):
    _, commit, _, _ = ASSETS[name]
    return CACHE / f"{name}-{commit[:7]}"


def _asset_path(destination, relative):
    target = destination / relative
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"invalid asset path {relative}")
    if not target.resolve().is_relative_to(destination.resolve()):
        raise ValueError(f"invalid asset path {relative}")
    return target


def _write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _verify_manifest(destination, manifest_path, metadata):
    record = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(record.get(field) != value for field, value in metadata.items()):
        raise ValueError(f"asset manifest does not match the pinned source: {manifest_path}")
    files = record.get("sha256")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"asset manifest has no file hashes: {manifest_path}")
    for relative, expected in files.items():
        target = _asset_path(destination, PurePosixPath(relative))
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f"asset verification failed for {relative}")


def _download(destination, repo, commit, folder, item):
    relative = PurePosixPath(item["path"]).relative_to(folder)
    target = _asset_path(destination, relative)
    existed = target.is_file()
    content = target.read_bytes() if existed else _get(
        f"https://raw.githubusercontent.com/{repo}/{commit}/{item['path']}")
    blob = b"blob " + str(len(content)).encode() + b"\0" + content
    if len(content) != item["size"] or hashlib.sha1(blob).hexdigest() != item["sha"]:
        raise ValueError(f"asset verification failed for {relative}")
    if not existed:
        _write_atomic(target, content)
    return str(relative), hashlib.sha256(content).hexdigest()


def fetch(name):
    """Return the verified cache folder for a pinned asset, downloading what is missing."""
    repo, commit, folder, licence = ASSETS[name]
    destination = cache_dir(name)
    manifest_path = destination / "MANIFEST.json"
    metadata = {"name": name, "repo": repo, "commit": commit, "folder": folder, "licence": licence}
    if manifest_path.is_file():
        _verify_manifest(destination, manifest_path, metadata)
        return destination
    tree = json.loads(_get(f"https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1"))
    if tree.get("truncated"):
        raise ValueError(f"git tree listing for {repo} is truncated")
    items = [item for item in tree["tree"]
             if item["type"] == "blob" and item["path"].startswith(folder + "/")]
    if not items:
        raise ValueError(f"no files under {folder} at {commit}")
    with ThreadPoolExecutor(max_workers=8) as workers:
        files = dict(workers.map(lambda item: _download(destination, repo, commit, folder, item), items))
    record = {**metadata, "sha256": dict(sorted(files.items()))}
    _write_atomic(manifest_path, json.dumps(record, indent=1).encode())
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("names", nargs="+", choices=sorted(ASSETS))
    args = parser.parse_args()
    for name in args.names:
        path = fetch(name)
        count = len(json.loads((path / "MANIFEST.json").read_text(encoding="utf-8"))["sha256"])
        print(f"verified {name}: {count} files at {path}")


if __name__ == "__main__":
    main()
