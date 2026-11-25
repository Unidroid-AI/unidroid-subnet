# Copyright (c) 2026, Unidroid
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import zipfile

import pytest
from helpers import VECTORS, Submission, agent_yaml, sha256, weights_digest, zip_bytes

from unidroid_subnet.engine import submission as bundle
from unidroid_subnet.errors import Failed

GOOD = {
    "agent.yaml": agent_yaml({"m.bin": sha256(b"m")}),
    "brain/policy.py": b"class Brain: ...\n",
    "train/README.md": b"notes\n",
}


def extract(tmp_path, files, **kw):
    archive = tmp_path / "bundle.zip"
    archive.write_bytes(zip_bytes(files, **kw))
    return bundle.extract_bundle(archive, tmp_path / "sub")


def refused(tmp_path, files, fragment, **kw):
    with pytest.raises(Failed) as exc:
        extract(tmp_path, files, **kw)
    assert fragment in str(exc.value), str(exc.value)
    assert not (tmp_path / "sub").exists() or not any((tmp_path / "sub").rglob("*")), "nothing is written on refusal"


# ------------------------------------------------------------ a genuine bundle


def test_the_platform_vector_bundle_is_accepted(tmp_path):
    files = {n: t.encode() for n, t in VECTORS["bundle"]["files_utf8"].items()}
    names = extract(tmp_path, files)
    assert sorted(names) == sorted(files)
    for name, data in files.items():
        assert (tmp_path / "sub" / name).read_bytes() == data


def test_extracted_files_are_plain_readable_files(tmp_path):
    extract(tmp_path, GOOD)
    mode = (tmp_path / "sub" / "brain" / "policy.py").stat().st_mode & 0o777
    assert mode & 0o444 == 0o444 and not mode & 0o111


def test_optional_root_files_and_dirs_are_allowed(tmp_path):
    files = {**GOOD, "README.md": b"x", "LICENSE": b"x", "NOTICE.txt": b"x", "tests/t.py": b"x", "docs/a.md": b"x"}
    assert len(extract(tmp_path, files)) == len(files)


# ------------------------------------------------------------ refusals


@pytest.mark.parametrize(
    "name, fragment",
    [
        ("../evil.py", "'..'"),
        ("brain/../../evil.py", "'..'"),
        ("/etc/passwd", "relative paths"),
        ("C:/x", "relative paths"),
        ("brain//x.py", "path segment"),
        ("brain/./x.py", "path segment"),
        ("brain/.hidden", "dot files"),
        (".env", "dot files"),
        ("brain/__pycache__/x.txt", "__pycache__"),
        ("weights/model.bin", "goes to Hugging Face"),
        ("setup.py", "only agent.yaml"),
        ("other/x.py", "top-level directory"),
        ("brain/x.pyc", "compiled code"),
        ("brain/model.pkl", "compiled code"),
        ("train/data.ZIP", "compiled code"),
        ("brain/lib.so", "compiled code"),
        ("brain/e\u0301.py", "NFC"),
        ("brain/x\x01.py", "control characters"),
    ],
)
def test_bad_entry_names_are_refused(tmp_path, name, fragment):
    refused(tmp_path, {**GOOD, name: b"x"}, fragment)


def test_a_missing_agent_yaml_or_required_dir_is_refused(tmp_path):
    refused(tmp_path, {k: v for k, v in GOOD.items() if k != "agent.yaml"}, "agent.yaml is missing")
    refused(tmp_path, {k: v for k, v in GOOD.items() if not k.startswith("brain/")}, "brain/ must hold")
    refused(tmp_path, {k: v for k, v in GOOD.items() if not k.startswith("train/")}, "train/ must hold")


def test_case_collisions_are_refused(tmp_path):
    refused(tmp_path, {**GOOD, "brain/A.py": b"1", "brain/a.py": b"2"}, "differ only by case")


def test_compressed_entries_are_refused(tmp_path):
    refused(tmp_path, {**GOOD, "brain/big.py": b"a" * 5000}, "stored uncompressed", deflate=True)


def test_symlinks_are_refused(tmp_path):
    files = {**GOOD, "brain/link": b"/etc/passwd"}
    refused(tmp_path, files, "symlinks", extra={"brain/link": {"external_attr": 0o120777 << 16}})


def test_backslash_paths_are_refused():
    """Python's ZipInfo rewrites a backslash on Windows, so a hostile name is checked directly."""
    assert "relative paths" in bundle.entry_problem("brain\\x.py")
    assert "relative paths" in bundle.entry_problem("brain\\..\\x.py")


def test_encrypted_entries_are_refused(tmp_path):
    """``ZipFile.writestr`` resets the flag, so set bit 0 in the raw local and central headers."""
    raw = bytearray(zip_bytes(GOOD))
    for signature, flag_offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        start = 0
        while (at := raw.find(signature, start)) != -1:
            raw[at + flag_offset] |= 0x1
            start = at + 4
    archive = tmp_path / "enc.zip"
    archive.write_bytes(bytes(raw))
    with pytest.raises(Failed, match="encrypted"):
        bundle.extract_bundle(archive, tmp_path / "sub")


def test_directory_entries_are_refused(tmp_path):
    archive = tmp_path / "d.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in GOOD.items():
            zf.writestr(name, data)
        zf.writestr("brain/", b"")
    with pytest.raises(Failed, match="directory entries"):
        bundle.extract_bundle(archive, tmp_path / "sub")


def test_duplicate_entries_are_refused(tmp_path):
    archive = tmp_path / "d.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in GOOD.items():
            zf.writestr(name, data)
        with pytest.warns(UserWarning):
            zf.writestr("brain/policy.py", b"other")
    with pytest.raises(Failed):
        bundle.extract_bundle(archive, tmp_path / "sub")


def test_not_a_zip_is_refused(tmp_path):
    archive = tmp_path / "x.zip"
    archive.write_bytes(b"this is not a zip")
    with pytest.raises(Failed, match="not a valid ZIP"):
        bundle.extract_bundle(archive, tmp_path / "sub")


def test_an_empty_archive_is_refused(tmp_path):
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w"):
        pass
    with pytest.raises(Failed, match="empty"):
        bundle.extract_bundle(archive, tmp_path / "sub")


def test_too_many_entries_and_oversized_files_are_refused():
    infos = [zipfile.ZipInfo(f"brain/{i}.py") for i in range(bundle.BUNDLE_MAX_FILES + 1)]
    assert "exceeds the limit" in bundle.archive_problems(infos)[0]
    big = zipfile.ZipInfo("brain/big.py")
    big.file_size = big.compress_size = bundle.BUNDLE_MAX_FILE_BYTES + 1
    assert any("per-file limit" in p for p in bundle.archive_problems([big]))
    parts = []
    for i in range(9):
        info = zipfile.ZipInfo(f"brain/{i}.py")
        info.file_size = info.compress_size = 31 * 1024 * 1024
        parts.append(info)
    assert any("the limit is" in p for p in bundle.archive_problems(parts))


def test_a_header_that_lies_about_its_size_is_refused(tmp_path):
    archive = tmp_path / "lie.zip"
    archive.write_bytes(zip_bytes(GOOD))
    raw = bytearray(archive.read_bytes())
    marker = b"class Brain: ...\n"
    at = raw.index(marker)
    raw[at : at + len(marker)] = b"X" * len(marker)  # CRC no longer matches: unreadable entry
    archive.write_bytes(bytes(raw))
    with pytest.raises(Failed, match="unreadable entry"):
        bundle.extract_bundle(archive, tmp_path / "sub")


def test_the_problem_list_is_capped():
    files = {f"brain/{i}.pkl": b"x" for i in range(20)}
    message = str(bundle.fail([f"p{i}" for i in range(20)]))
    assert message.endswith("(and 12 more)") and message.count(";") == bundle.MAX_PROBLEMS - 1
    assert len(files) == 20


# ------------------------------------------------------------ agent.yaml


def test_parse_agent_yaml_returns_declared_weights():
    sub = Submission()
    config, declared = bundle.parse_agent_yaml(sub.agent_yaml)
    assert declared == sub.declared and config["entry"] == "policy:Brain"


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("horizon: 1\nweights:\n  a: " + "a" * 64 + "\n", "entry must be"),
        ("entry: a:b:c\nweights:\n  a: " + "a" * 64 + "\n", "entry must be"),
        ("entry: policy:Brain\n", "weights must map"),
        ("entry: policy:Brain\nweights:\n  m.bin: nothex\n", "64 hex"),
        ("entry: policy:Brain\nweights:\n  ../m.bin: " + "a" * 64 + "\n", "'..'"),
        ("entry: policy:Brain\nweights:\n  .hid: " + "a" * 64 + "\n", "dot files"),
        ("entry: policy:Brain\nweights:\n  A.bin: " + "a" * 64 + "\n  a.bin: " + "b" * 64 + "\n", "differ only by case"),
    ],
)
def test_bad_agent_yaml_is_refused(text, fragment):
    with pytest.raises(Failed) as exc:
        bundle.parse_agent_yaml(text.encode())
    assert fragment in str(exc.value)


def test_agent_yaml_must_be_utf8_and_small():
    with pytest.raises(Failed):
        bundle.parse_agent_yaml(b"\xff\xfe")
    with pytest.raises(Failed, match="larger than"):
        bundle.parse_agent_yaml(b"a: " + b"x" * bundle.AGENT_YAML_MAX_BYTES)


def test_verify_agent_yaml_checks_both_signed_hashes(tmp_path):
    sub = Submission()
    (tmp_path / "agent.yaml").write_bytes(sub.agent_yaml)
    ok = bundle.verify_agent_yaml(tmp_path, agent_yaml_sha256=sha256(sub.agent_yaml),
                                  weights_digest=weights_digest(sub.declared))
    assert ok == sub.declared
    with pytest.raises(Failed, match="sha256 differs"):
        bundle.verify_agent_yaml(tmp_path, agent_yaml_sha256="0" * 64, weights_digest=weights_digest(sub.declared))
    with pytest.raises(Failed, match="signed weights_digest"):
        bundle.verify_agent_yaml(tmp_path, agent_yaml_sha256=sha256(sub.agent_yaml), weights_digest="0" * 64)


def test_verify_agent_yaml_when_missing(tmp_path):
    with pytest.raises(Failed, match="missing"):
        bundle.verify_agent_yaml(tmp_path, agent_yaml_sha256="0" * 64, weights_digest="0" * 64)


# ------------------------------------------------------------ weights/


def make_weights(tmp_path, files):
    root = tmp_path / "weights"
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    root.mkdir(exist_ok=True)
    return root


def test_matching_weights_have_no_problems(tmp_path):
    root = make_weights(tmp_path, {"a/m.bin": b"1", "c.json": b"2"})
    declared = {"a/m.bin": sha256(b"1"), "c.json": sha256(b"2")}
    assert bundle.weights_problems(root, declared) == []


def test_weights_problems_report_each_difference(tmp_path):
    root = make_weights(tmp_path, {"extra.bin": b"1", "same.bin": b"2", "bad.bin": b"3"})
    declared = {"same.bin": sha256(b"2"), "bad.bin": sha256(b"other"), "gone.bin": sha256(b"4")}
    problems = bundle.weights_problems(root, declared)
    assert "weights/extra.bin has no hash in agent.yaml" in problems
    assert "weights/gone.bin is listed in agent.yaml but missing at the commit" in problems
    assert "sha256 mismatch for weights/bad.bin" in problems
    assert len(problems) == 3


def test_hidden_files_and_symlinks_are_problems(tmp_path):
    root = make_weights(tmp_path, {"m.bin": b"1", ".secret": b"x", "d/.h": b"y"})
    declared = {"m.bin": sha256(b"1")}
    problems = bundle.weights_problems(root, declared)
    assert sum("hidden files" in p for p in problems) == 2
    link = root / "link.bin"
    try:
        link.symlink_to(root / "m.bin")
    except (OSError, NotImplementedError):
        pytest.skip("cannot create symlinks here")
    assert any("symlinks" in p for p in bundle.weights_problems(root, declared))


def test_a_missing_weights_dir_is_a_problem(tmp_path):
    assert bundle.weights_problems(tmp_path / "nope", {}) == ["weights/ is missing"]


def test_clean_hf_files_removes_only_what_hf_adds(tmp_path):
    root = make_weights(tmp_path, {"m.bin": b"1", ".gitattributes": b"x", ".cache/huggingface/f": b"c",
                                   "README.md": b"readme"})
    bundle.clean_hf_files(root, {"m.bin": sha256(b"1")})
    assert sorted(p.name for p in root.rglob("*") if p.is_file()) == ["m.bin"]


def test_clean_hf_files_keeps_a_declared_readme(tmp_path):
    root = make_weights(tmp_path, {"m.bin": b"1", "README.md": b"readme"})
    bundle.clean_hf_files(root, {"m.bin": sha256(b"1"), "README.md": sha256(b"readme")})
    assert (root / "README.md").exists()


def test_clean_hf_files_does_not_hide_an_undeclared_miner_file(tmp_path):
    root = make_weights(tmp_path, {"m.bin": b"1", "extra.bin": b"x"})
    bundle.clean_hf_files(root, {"m.bin": sha256(b"1")})
    assert any("extra.bin" in p for p in bundle.weights_problems(root, {"m.bin": sha256(b"1")}))
