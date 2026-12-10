"""Object-store sinks. S3Sink works against AWS S3 AND MinIO (same API) -> zero code change on-prem."""
from __future__ import annotations
import os
from pathlib import Path
from typing import List, Protocol


class Sink(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def list(self, prefix: str = "") -> List[str]: ...
    def get(self, key: str) -> bytes: ...


class LocalSink:
    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, key, data):
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def list(self, prefix=""):
        base = self.root
        keys = (p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())  # S3-style '/' keys on every OS
        return sorted(k for k in keys if k.startswith(prefix))

    def get(self, key):
        return (self.root / key).read_bytes()


class S3Sink:
    def __init__(self, endpoint: str, access_key: str, secret_key: str, bucket: str):
        import boto3
        from botocore.client import Config
        self.bucket = bucket
        self.s3 = boto3.client("s3", endpoint_url=endpoint or None, aws_access_key_id=access_key,
                               aws_secret_access_key=secret_key, region_name="us-east-1",
                               config=Config(signature_version="s3v4", s3={"addressing_style": "path"}))
        try:
            self.s3.head_bucket(Bucket=bucket)
        except Exception:  # noqa: BLE001
            self.s3.create_bucket(Bucket=bucket)

    def put(self, key, data):
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)

    def list(self, prefix=""):
        keys, token = [], None
        while True:
            kw = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kw["ContinuationToken"] = token
            r = self.s3.list_objects_v2(**kw)
            keys += [o["Key"] for o in r.get("Contents", [])]
            if not r.get("IsTruncated"):
                return keys
            token = r["NextContinuationToken"]

    def get(self, key):
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()


def make_sink(kind: str, local_dir: str = "./lake") -> Sink:
    from .. import config
    if kind == "local":
        return LocalSink(local_dir)
    s = config.settings
    return S3Sink(s.s3_endpoint, s.s3_access_key, s.s3_secret_key, s.s3_bucket)
