"""Shared input and provenance checks for the thermal-expansion tools."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_alignment(root, aligned, cfg):
    from .align import align

    table = pd.read_csv(
        aligned,
        dtype={"filename": str},
        keep_default_na=False,
        float_precision="round_trip",
    )
    if not len(table) or not np.array_equal(table.frame, np.arange(len(table))):
        raise ValueError(
            "Expected nonempty camera sequence in its original frame order"
        )
    paths = [root / name for name in table.filename]
    if (
        any(
            path.parent != root or path.is_symlink() or not path.is_file()
            for path in paths
        )
        or len(set(paths)) != len(paths)
        or set(paths) != set(root.glob("*.tif"))
        or not np.isfinite(table.temperature_C.to_numpy(float)).all()
    ):
        raise ValueError("Invalid frame-temperature alignment")
    settings = cfg["alignment"]
    if settings.get("clock_confirmed") is not True:
        raise ValueError("Confirm the camera and thermometer clock relationship first")
    if settings.get("clock") == "external":
        if not settings.get("source_note") or settings.get("alignment_sha256") != sha(
            aligned
        ):
            raise ValueError(
                "Require a documented and independently approved alignment digest"
            )
    else:
        expected = align(root, settings)
        try:
            pd.testing.assert_frame_equal(
                table,
                expected,
                check_dtype=False,
                check_exact=False,
                rtol=0,
                atol=1e-10,
            )
        except AssertionError as exc:
            raise ValueError(
                "Alignment does not match the camera index and temperature records"
            ) from exc
    return table, paths


OUTPUTS = ("config.json", "alignment.csv", "gauges.csv", "frames.csv", "fits.csv")


def verify_run(run):
    provenance = json.loads((run / "provenance.json").read_bytes())
    hashes = provenance.get("output_sha256", {})
    for name in OUTPUTS:
        if sha(run / name) != hashes.get(name):
            raise ValueError(f"Missing or changed measured input: {name}")
    first = pd.read_csv(
        run / "alignment.csv", nrows=1, keep_default_na=False
    ).filename.iloc[0]
    if sha(Path(provenance["images"]) / first) != provenance["first_image_sha256"]:
        raise ValueError("Reference image changed after measurement")


def publish_new(pairs):
    """Exclusive creation also covers aliases and races between two exports."""
    created = []
    try:
        for source, target in pairs:
            with open(source, "rb") as src, open(target, "xb") as dst:
                created.append((Path(target), os.fstat(dst.fileno())))
                shutil.copyfileobj(src, dst)
    except BaseException:
        for path, identity in created:
            if path.is_file() and os.path.samestat(path.lstat(), identity):
                path.unlink()
        raise
