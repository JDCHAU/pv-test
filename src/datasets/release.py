"""Compare archive membership, extracted originals, documentation and resized variants."""

import json
from pathlib import PurePosixPath
from zipfile import ZipFile

import pandas as pd

from src.common import RAW, STATS


def unique_keys(pairs: list) -> dict:
    """Reject a JSON object with repeated keys instead of discarding an annotation."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated metadata key {key}")
        result[key] = value
    return result


def check_layout() -> None:
    """Emit direct release-versus-disk checks and verify crop correspondence."""
    checks = []
    for ds, rel, suffix in (
        ("ism", "InfraredSolarModules/images", ".jpg"),
        ("pvf", "PVF-10/PVF_10_Ori", ".tif"),
    ):
        folder = RAW / ds
        archive = next(folder.glob("*.zip"), None)
        if not archive:
            continue
        with ZipFile(archive) as bundle:
            paths = {
                n
                for n in bundle.namelist()
                if n.startswith(rel + "/") and n.endswith(suffix)
            }
            disk = {
                p.relative_to(folder).as_posix()
                for p in (folder / rel).rglob("*")
                if p.is_file() and p.suffix.lower() == suffix
            }
            checks.append(
                dict(
                    dataset=ds,
                    archive_originals=len(paths),
                    disk_originals=len(disk),
                    missing_from_disk=len(paths - disk),
                    extra_on_disk=len(disk - paths),
                )
            )
            if ds == "ism":
                name = "InfraredSolarModules/module_metadata.json"
                meta = json.loads(bundle.read(name), object_pairs_hook=unique_keys)
                refs = {
                    "InfraredSolarModules/" + v["image_filepath"] for v in meta.values()
                }
                checks[-1].update(
                    metadata_records=len(meta),
                    repeated_paths=len(meta) - len(refs),
                    metadata_missing_images=len(refs - paths),
                    images_missing_labels=len(paths - refs),
                )
            else:
                variants = {}
                for name in bundle.namelist():
                    p = PurePosixPath(name)
                    if len(p.parts) != 5 or name.endswith("/"):
                        continue
                    _, variant, split, cls, _ = p.parts
                    entries = variants.setdefault(variant, {})
                    if p.stem in entries:
                        raise ValueError(f"Repeated crop ID in {variant}: {p.stem}")
                    entries[p.stem] = (split, cls[2:])
                base = variants["PVF_10_Ori"]
                rows = []
                for name, items in variants.items():
                    common = base.keys() & items.keys()
                    rows.append(
                        dict(
                            variant=name,
                            crops=len(items),
                            missing_crop_ids=len(base.keys() - items.keys()),
                            extra_crop_ids=len(items.keys() - base.keys()),
                            different_partition=sum(
                                items[k][0] != base[k][0] for k in common
                            ),
                            different_semantic_class=sum(
                                items[k][1] != base[k][1] for k in common
                            ),
                        )
                    )
                pd.DataFrame(rows).to_csv(STATS / "pvf_variants.csv", index=False)
            if paths != disk:
                raise ValueError(
                    f"Extracted originals differ from {archive.name}. Rerun scripts/fetch.py."
                )
    pd.DataFrame(checks).to_csv(STATS / "release_layout.csv", index=False)
