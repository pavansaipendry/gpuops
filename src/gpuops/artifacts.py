"""Read and write artifacts (checkpoints, archived logs) by URI.

`file://` is for a laptop or a single node. `s3://` works against MinIO or any
S3-compatible store; set `AWS_ENDPOINT_URL` to point at MinIO.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.parse import unquote, urlparse


def _file_path(uri: str) -> Path:
    parsed = urlparse(uri)
    return Path(unquote(parsed.path))


def _s3_client():
    import boto3

    return boto3.client("s3")


def write_bytes(uri: str, data: bytes) -> None:
    if uri.startswith("file://"):
        path = _file_path(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    elif uri.startswith("s3://"):
        parsed = urlparse(uri)
        _s3_client().put_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"), Body=data)
    else:
        raise ValueError(f"unsupported artifact URI: {uri!r}")


def read_bytes(uri: str) -> bytes:
    if uri.startswith("file://"):
        return _file_path(uri).read_bytes()
    if uri.startswith("s3://"):
        parsed = urlparse(uri)
        return _s3_client().get_object(Bucket=parsed.netloc, Key=parsed.path.lstrip("/"))["Body"].read()
    raise ValueError(f"unsupported artifact URI: {uri!r}")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
