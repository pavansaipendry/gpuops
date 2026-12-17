import pytest

from gpuops import artifacts
from gpuops.config import Settings


def test_file_round_trip(tmp_path):
    uri = (tmp_path / "a" / "b.bin").as_uri()
    artifacts.write_bytes(uri, b"hello")
    assert artifacts.read_bytes(uri) == b"hello"
    assert artifacts.sha256(b"hello") == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"


def test_unknown_scheme():
    with pytest.raises(ValueError):
        artifacts.write_bytes("ftp://x/y", b"")


def test_artifact_uri_from_settings(tmp_path):
    local = Settings(artifact_root=str(tmp_path))
    assert local.artifact_uri("runs", "r1") == (tmp_path / "runs" / "r1").as_uri()
    s3 = Settings(artifact_root="s3://bucket/prefix/")
    assert s3.artifact_uri("runs", "r1") == "s3://bucket/prefix/runs/r1"


def test_s3_round_trip(monkeypatch):
    moto = pytest.importorskip("moto")
    boto3 = pytest.importorskip("boto3")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        boto3.client("s3").create_bucket(Bucket="ckpts")
        artifacts.write_bytes("s3://ckpts/runs/r1/ckpt-0000010.pt", b"weights")
        assert artifacts.read_bytes("s3://ckpts/runs/r1/ckpt-0000010.pt") == b"weights"
