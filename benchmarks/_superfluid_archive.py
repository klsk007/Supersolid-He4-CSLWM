"""Integrity checks shared by the five supersolid and superglass studies."""

import hashlib
import json
from pathlib import Path

import numpy as np


def _unique_keys(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("Duplicate JSON keys")
    return result


def load_pair(directory, study, digest_key="sha256"):
    """Bind the canonical report to the NPZ and the NPZ bytes to the report."""
    base = Path(directory)
    report_path = base / f"{study}_benchmark.json"
    data_path = base / f"{study}_snapshots.npz"
    report = json.loads(report_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    digest = report.pop(digest_key)
    canonical = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    with data_path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
        if checksum.hexdigest() != digest:
            raise ValueError("NPZ SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            if len(set(data.files)) != len(data.files):
                raise ValueError("Duplicate NPZ keys")
            arrays = dict(data)
    fingerprint = arrays["report_sha256"]
    if (
        fingerprint.dtype != np.uint8
        or fingerprint.shape != (32,)
        or fingerprint.tobytes() != hashlib.sha256(canonical).digest()
    ):
        raise ValueError("JSON SHA-256 mismatch")
    report[digest_key] = digest
    return report, arrays
