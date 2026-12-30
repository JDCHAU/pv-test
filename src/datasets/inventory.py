"""Decode original crops and reconcile the archive contents with the labels."""

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

from src.common import RAW, ROOT, read_json, sha

FRAME = re.compile(r"^(DJI_\d{14}_\d+_T)_(\d+)$")


def measurements(path: Path) -> dict:
    """Decode one image and record content fingerprints and native TIFF metadata."""
    with Image.open(path) as im:
        im.load()
        rgb = np.asarray(im.convert("RGB"))
        thumb = im.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        coeff = dctn(np.asarray(thumb, dtype=float), norm="ortho")[:8, :8]
        bits = np.packbits(coeff > np.median(coeff)).tobytes().hex()
        geo = getattr(im, "tag_v2", {})
        tie = geo.get(33922, ())
        scale = geo.get(33550, ())
        code = tuple(geo.get(34735, ()))
        epsg = next(
            (
                code[i + 3]
                for i in range(4, len(code), 4)
                if code[i] == 3072 and code[i + 1] == 0
            ),
            None,
        )
        h = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        return dict(
            width=im.width,
            height=im.height,
            aspect=im.width / im.height,
            mode=im.mode,
            encoding=im.format,
            bits=str(geo.get(258, (8,))),
            channels=len(im.getbands()),
            colored=bool(np.any(rgb != rgb[:, :, :1])),
            palette=bool(im.palette or 320 in geo),
            file_sha=sha(path),
            pixel_sha=h,
            phash=bits,
            contrast=float(rgb.std()),
            epsg=epsg,
            sx=scale[0] if scale else None,
            sy=scale[1] if scale else None,
            x=tie[3] - tie[0] * scale[0] if scale and tie else None,
            y=tie[4] + tie[1] * scale[1] if scale and tie else None,
            tags=",".join(map(str, sorted(im.getexif().keys()))),
        )


def inventory() -> pd.DataFrame:
    """Return one row per original crop, including invalid or missing records."""
    labels = read_json(ROOT / "configs/labels.json")
    aliases = read_json(ROOT / "configs/pvf_aliases.json")
    candidates = []
    ism = RAW / "ism/InfraredSolarModules"
    if (ism / "module_metadata.json").exists():
        meta = read_json(ism / "module_metadata.json")
        listed = set()
        for key, entry in meta.items():
            path = ism / entry["image_filepath"]
            listed.add(path)
            candidates.append(("ism", path, entry.get("anomaly_class", ""), "", key))
        for path in sorted(set((ism / "images").glob("*.jpg")) - listed):
            candidates.append(("ism", path, "", "", path.stem))
    folder = RAW / "pvf/PVF-10/PVF_10_Ori"
    if folder.exists():
        indices = read_json(RAW / "pvf/class_indices.json")
        assert set(indices.values()) == set(aliases["train"])
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                split, name = path.relative_to(folder).parts[:2]
                candidates.append(("pvf", path, name, split, path.stem))
    rows = []
    for ds, path, raw, split, key in candidates:
        label = aliases.get(split, {}).get(raw, "") if ds == "pvf" else raw
        value, kind = labels[ds].get(label, (-1, "unknown"))
        frame = FRAME.fullmatch(path.stem) if ds == "pvf" else None
        row = dict(
            dataset=ds,
            path=path.relative_to(ROOT).as_posix(),
            native=raw,
            cls=label,
            label=value,
            category=kind,
            official=split,
            frame=frame[1] if frame else "",
            sample=key,
            reason="" if value >= 0 else "unmapped label",
        )
        try:
            row.update(measurements(path))
        except (OSError, ValueError) as exc:
            row["reason"] = f"decode or missing file: {exc}"
        rows.append(row)
    if not rows:
        raise ValueError("No original images available")
    return pd.DataFrame(rows)
