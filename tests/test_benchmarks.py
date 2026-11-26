# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import io
import os
import zipfile

import pytest
from helpers import FakeApi, sha256

from unidroid_subnet.clients.api import ApiError, BenchmarkRef
from unidroid_subnet.errors import Deferred
from unidroid_subnet.storage import caches as benchmarks
from unidroid_subnet.storage.caches import bundle_root, ensure_benchmark, evict_inactive_private

URL = "https://files.example/bench.zip"


def make_zip(files, *, raw_names=(), symlinks=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
        for name in raw_names:  # names ZipInfo would normalize are set after construction
            info = zipfile.ZipInfo("placeholder")
            info.filename = name
            zf.writestr(info, b"x")
        for name in symlinks:
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o120777 << 16
            zf.writestr(info, b"/etc/passwd")
    return buf.getvalue()


GOOD = {"manifest.yaml": b"id: franka-tabletop-v13\n", "targets/a.json": b'{"secret": 1}'}


class Rig:
    def __init__(self, tmp_path, archive=None, *, grant_sha=None, size=None):
        self.cache = tmp_path / "cache"
        self.archive = archive if archive is not None else make_zip(GOOD)
        self.digest = sha256(self.archive)
        self.api = FakeApi({URL: self.archive})
        self.grants = 0
        self.grant_sha = grant_sha or self.digest

        def grant(benchmark_id):
            self.grants += 1
            return {"url": URL, "sha256": self.grant_sha, "size_bytes": len(self.archive), "benchmark_id": benchmark_id}

        self.api.benchmark_download = grant
        self.ref = BenchmarkRef("franka-tabletop-v13", self.digest, len(self.archive) if size is None else size,
                                "hosted")

    def ensure(self):
        return ensure_benchmark(self.api, self.ref, self.cache)

    def litter(self):
        root = self.cache / "benchmarks"
        return [p.name for p in root.iterdir() if p.name.startswith(".tmp")] if root.exists() else []


def test_a_benchmark_is_downloaded_verified_and_extracted(tmp_path):
    rig = Rig(tmp_path)
    root = rig.ensure()
    assert (root / "manifest.yaml").read_bytes() == GOOD["manifest.yaml"]
    assert (root / "targets" / "a.json").exists()
    assert (root.parent if root.name != rig.digest else root).name == rig.digest, "cached under its sha256"
    assert rig.litter() == []


def test_a_verified_benchmark_is_reused_without_asking_the_api(tmp_path):
    rig = Rig(tmp_path)
    rig.ensure()
    rig.ensure()
    assert rig.grants == 1


def test_a_cache_entry_without_the_marker_is_downloaded_again(tmp_path):
    rig = Rig(tmp_path)
    root = rig.ensure()
    (root / ".unidroid-verified").unlink()
    rig.ensure()
    assert rig.grants == 2


def test_a_single_top_level_folder_is_unwrapped(tmp_path):
    rig = Rig(tmp_path, make_zip({"franka/manifest.yaml": b"id: x\n", "franka/t.json": b"{}"}))
    assert rig.ensure().name == "franka"


def test_a_directory_entry_is_accepted(tmp_path):
    archive = make_zip({"manifest.yaml": b"id: x\n", "targets/": b""})
    assert (Rig(tmp_path, archive).ensure() / "targets").is_dir()


def test_extracted_files_are_readable_by_a_container_whatever_the_umask(tmp_path):
    root = Rig(tmp_path).ensure()
    if os.name == "posix":
        assert (root / "manifest.yaml").stat().st_mode & 0o777 == 0o644
        assert (root / "targets").stat().st_mode & 0o777 == 0o755


@pytest.mark.parametrize("raw", [
    "../escape.txt", "a/../../escape.txt", "/abs.txt",
    # zipfile rewrites a backslash to '/' when it reads an archive on Windows, so this guard only applies on POSIX
    pytest.param("dir\\evil.txt", marks=pytest.mark.skipif(os.name == "nt", reason="zipfile normalizes it on Windows")),
])
def test_unsafe_paths_are_deferred_and_nothing_escapes(tmp_path, raw):
    rig = Rig(tmp_path, make_zip(GOOD, raw_names=[raw]))
    with pytest.raises(Deferred, match="unsafe path"):
        rig.ensure()
    assert not (tmp_path / "escape.txt").exists() and rig.litter() == []


def test_a_symlink_is_deferred(tmp_path):
    with pytest.raises(Deferred, match="symlink"):
        Rig(tmp_path, make_zip(GOOD, symlinks=["targets/link"])).ensure()


def test_an_archive_that_expands_past_the_limit_is_deferred(tmp_path, monkeypatch):
    # a zip bomb: tiny to download (zeros compress ~1000:1), far over the limit once expanded
    monkeypatch.setattr(benchmarks, "MAX_BENCHMARK_BYTES", 5_000)
    rig = Rig(tmp_path, make_zip({"manifest.yaml": b"id: x\n", "big.bin": b"0" * 1_000_000}), size=0)
    assert len(rig.archive) < 5_000
    with pytest.raises(Deferred, match="size limit"):
        rig.ensure()
    assert rig.litter() == []


def test_too_many_entries_are_deferred(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmarks, "MAX_BENCHMARK_FILES", 1)
    with pytest.raises(Deferred, match="too many entries"):
        Rig(tmp_path).ensure()


def test_a_bundle_without_a_manifest_is_deferred(tmp_path):
    with pytest.raises(Deferred, match="manifest.yaml"):
        Rig(tmp_path, make_zip({"readme.txt": b"x"})).ensure()


def test_not_a_zip_is_deferred(tmp_path):
    with pytest.raises(Deferred, match="not a valid zip"):
        Rig(tmp_path, b"this is not a zip").ensure()


def test_a_grant_for_different_bytes_is_deferred_before_downloading(tmp_path):
    rig = Rig(tmp_path, grant_sha="0" * 64)
    with pytest.raises(Deferred, match="does not match the job's sha256"):
        rig.ensure()


def test_downloaded_bytes_that_do_not_hash_to_the_job_value_are_deferred(tmp_path):
    rig = Rig(tmp_path)
    rig.api.downloads = {URL: rig.archive + b"corrupted"}
    with pytest.raises(Deferred, match="sha256 differs"):
        rig.ensure()
    assert rig.litter() == [] and not (rig.cache / "benchmarks" / rig.digest).exists()


def test_a_refused_grant_is_deferred(tmp_path):
    rig = Rig(tmp_path)

    def refuse(benchmark_id):
        raise ApiError(403, "benchmark not available")

    rig.api.benchmark_download = refuse
    with pytest.raises(Deferred, match="refused: benchmark not available"):
        rig.ensure()


def test_a_failed_download_is_deferred(tmp_path):
    rig = Rig(tmp_path)
    rig.api.downloads = {}
    with pytest.raises(Deferred, match="download failed"):
        rig.ensure()


def test_a_job_without_a_sha256_is_deferred(tmp_path):
    rig = Rig(tmp_path)
    rig.ref = BenchmarkRef("b", "", 1, "hosted")
    with pytest.raises(Deferred, match="no sha256"):
        rig.ensure()


def test_the_download_is_capped_near_the_declared_size(tmp_path):
    rig = Rig(tmp_path)
    seen = {}
    original = rig.api.download_to

    def download_to(url, target, *, max_bytes):
        seen["max"] = max_bytes
        return original(url, target, max_bytes=max_bytes)

    rig.api.download_to = download_to
    rig.ensure()
    assert seen["max"] < benchmarks.MAX_BENCHMARK_BYTES and seen["max"] >= len(rig.archive)


def test_no_benchmark_content_is_in_any_deferral(tmp_path):
    rig = Rig(tmp_path, make_zip({"manifest.yaml": b"id: x\n", "targets/secret_scene_7.json": b"{}"},
                                 symlinks=["targets/link"]))
    with pytest.raises(Deferred) as exc:
        rig.ensure()
    assert "secret_scene_7" not in exc.value.reason


def test_bundle_root_prefers_the_extraction_root(tmp_path):
    (tmp_path / "manifest.yaml").write_text("x")
    (tmp_path / "inner").mkdir()
    (tmp_path / "inner" / "manifest.yaml").write_text("y")
    assert bundle_root(tmp_path) == tmp_path


def test_bundle_root_ignores_macos_resource_folders(tmp_path):
    (tmp_path / "__MACOSX").mkdir()
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "manifest.yaml").write_text("x")
    assert bundle_root(tmp_path).name == "real"


def test_two_candidate_folders_are_ambiguous(tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "manifest.yaml").write_text("x")
    with pytest.raises(Deferred):
        bundle_root(tmp_path)


def test_private_benchmarks_are_evicted_when_no_longer_active(tmp_path):
    cache = tmp_path / "cache"
    archive = make_zip(GOOD)
    priv_sha = sha256(archive)
    pub_archive = make_zip({"manifest.yaml": b"id: pub\n"})
    pub_sha = sha256(pub_archive)
    api = FakeApi({URL: archive, "https://files.example/pub.zip": pub_archive})

    def grant(benchmark_id):
        if benchmark_id == "priv":
            return {"url": URL, "sha256": priv_sha, "size_bytes": len(archive), "visibility": "private"}
        return {"url": "https://files.example/pub.zip", "sha256": pub_sha, "size_bytes": len(pub_archive),
                "visibility": "public"}

    api.benchmark_download = grant
    ensure_benchmark(api, BenchmarkRef("priv", priv_sha, len(archive), "hosted", "private"), cache)
    ensure_benchmark(api, BenchmarkRef("pub", pub_sha, len(pub_archive), "hosted", "public"), cache)

    assert evict_inactive_private(cache, {priv_sha}) == 0
    assert (cache / "benchmarks" / priv_sha).is_dir()
    assert evict_inactive_private(cache, set()) == 1
    assert not (cache / "benchmarks" / priv_sha).exists()
    assert (cache / "benchmarks" / pub_sha).is_dir(), "public benchmarks stay cached"


def test_legacy_untagged_cache_entries_sync_visibility_and_evict_private(tmp_path):
    from unidroid_subnet.storage.caches import sync_benchmark_visibilities

    rig = Rig(tmp_path)
    rig.ensure()
    # Initially visibility was empty; sync from active queue entry marks it private, then eviction removes it.
    sync_benchmark_visibilities(rig.cache, [BenchmarkRef("franka-tabletop-v13", rig.digest, len(rig.archive), "hosted", "private")])
    assert evict_inactive_private(rig.cache, set()) == 1
    assert not (rig.cache / "benchmarks" / rig.digest).exists()

