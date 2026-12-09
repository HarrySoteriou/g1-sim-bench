"""Offline checks for the pinned G1 asset cache."""

import hashlib
import json

import pytest

from simlab import assets


def test_fetch_verifies_cached_manifest_offline(tmp_path, monkeypatch):
    def no_network(*args):
        pytest.fail("A cached asset must be verified offline")

    monkeypatch.setattr(assets, "CACHE", tmp_path)
    monkeypatch.setattr(assets, "_get", no_network)
    name = "g1_menagerie"
    repo, commit, folder, licence = assets.ASSETS[name]
    cache = assets.cache_dir(name)
    asset = cache / "assets" / "link.stl"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"fixture")
    manifest = {
        "name": name, "repo": repo, "commit": commit, "folder": folder, "licence": licence,
        "sha256": {"assets/link.stl": hashlib.sha256(b"fixture").hexdigest()},
    }
    (cache / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")

    assert assets.fetch(name) == cache

    asset.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="asset verification failed for assets/link.stl"):
        assets.fetch(name)
