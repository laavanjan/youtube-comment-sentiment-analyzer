import hashlib
import io

import pytest

from scripts import download_model as dm


def fake_urlopen(content: bytes):
    def urlopen(url, timeout):
        return io.BytesIO(content)
    return urlopen


def test_good_download_is_kept(tmp_path, monkeypatch):
    content = b"model bytes"
    monkeypatch.setattr(dm.urllib.request, "urlopen", fake_urlopen(content))
    target = tmp_path / "model_int8.onnx"
    dm.download("https://example/x", target, hashlib.sha256(content).hexdigest())
    assert target.read_bytes() == content
    assert list(tmp_path.iterdir()) == [target]


def test_bad_download_is_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(dm.urllib.request, "urlopen", fake_urlopen(b"tampered"))
    target = tmp_path / "model_int8.onnx"
    with pytest.raises(dm.ChecksumMismatch):
        dm.download("https://example/x", target, hashlib.sha256(b"original").hexdigest())
    assert list(tmp_path.iterdir()) == []


def test_main_fails_on_wrong_hash_and_skips_good_files(tmp_path, monkeypatch):
    monkeypatch.setattr(dm, "FILES", {"a.bin": hashlib.sha256(b"a").hexdigest(), "b.bin": hashlib.sha256(b"b").hexdigest()})
    (tmp_path / "a.bin").write_bytes(b"a")
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(b"not b")
    monkeypatch.setattr(dm.urllib.request, "urlopen", urlopen)
    assert dm.main(repo="owner/name", revision="abc123", folder=tmp_path) == 1
    assert calls == ["https://huggingface.co/owner/name/resolve/abc123/b.bin"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.bin"]


def test_main_needs_a_repo(tmp_path):
    assert dm.main(repo="", folder=tmp_path) == 1
