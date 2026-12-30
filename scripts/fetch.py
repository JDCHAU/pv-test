"""Acquire and verify the two official releases without modifying their contents."""

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
REPOS = {"ism": "RaptorMaps/InfraredSolarModules", "pvf": "wangbobby1026/PVF-Dataset"}
ARCHIVES = {"ism": "2020-02-14_InfraredSolarModules.zip", "pvf": "PVF-10.zip"}
PVF_HASH = "5bbedd95fd99b98198fcea84017c9243af8d4e8aeef307a3bd77200919195189"
DRIVE = "https://drive.usercontent.google.com/download?id=1SQq0hETXi8I3Kdq9tDAEVyZgIsRCbOah&export=download&confirm=t"


def download(url: str, dest: Path) -> None:
    """Stream an HTTP response to disk and publish it atomically."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "DLCV-academic-project"}
    )
    tmp = dest.with_suffix(dest.suffix + ".part")
    with (
        urllib.request.urlopen(request, timeout=120) as response,
        tmp.open("wb") as out,
    ):
        shutil.copyfileobj(response, out)
    tmp.replace(dest)


def digest(path: Path) -> str:
    """Return a SHA-256 fingerprint."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(name: str) -> None:
    """Download a dataset and its provenance, verifying the archive before extraction."""
    folder = RAW / name
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / ARCHIVES[name]
    provenance = folder / "provenance.json"
    revisions = {
        "ism": "88e2d1febbcefe401c17ec80b8973f36a02a1653",
        "pvf": "bcd83ff3b3c0d61d58d3abb36328e9ff3dcc02b6",
    }
    revision = revisions[name]
    base = f"https://raw.githubusercontent.com/{REPOS[name]}/{revision}"
    url = (
        base
        if name == "ism"
        else f"https://media.githubusercontent.com/media/{REPOS[name]}/{revision}"
    )
    url += "/" + archive.name
    if not archive.exists():
        try:
            download(url, archive)
        except OSError:
            if name != "pvf":
                raise
            download(DRIVE, archive)
    if name == "pvf" and (
        not zipfile.is_zipfile(archive) or digest(archive) != PVF_HASH
    ):
        download(DRIVE, archive)
    checksum = digest(archive)
    if name == "pvf" and checksum != PVF_HASH:
        raise ValueError(
            f"Invalid PVF payload. Place the official Drive ZIP at {archive}"
        )
    if (
        name == "ism"
        and checksum
        != "b82c706bc719b045ac4f8930570d81767a8a170d0998ca3e09283b585db05b5e"
    ):
        raise ValueError(f"Invalid ISM payload at {archive}")
    with zipfile.ZipFile(archive) as source:
        if source.testzip():
            raise ValueError(f"CRC failure in {archive}")
        for entry in source.infolist():
            target = (folder / entry.filename).resolve()
            if not target.is_relative_to(folder.resolve()):
                raise ValueError(f"Invalid archive entry {entry.filename}")
            if entry.is_dir():
                continue
            if target.is_file() and target.stat().st_size == entry.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            with source.open(entry) as inp, tmp.open("wb") as output:
                shutil.copyfileobj(inp, output)
            tmp.replace(target)
    docs = (
        ["README.md", "LICENSE"]
        if name == "ism"
        else ["Readme.txt", "LICENSE.md", "class_indices.json"]
    )
    for doc in docs:
        if not (folder / doc).exists():
            download(base + "/" + doc, folder / doc)
    info = dict(
        dataset=name,
        revision=revision,
        url=url,
        sha256=checksum,
        bytes=archive.stat().st_size,
    )
    provenance.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", default=["ism", "pvf"])
    failures = []
    for dataset in parser.parse_args().datasets:
        if dataset not in REPOS:
            parser.error(f"Unrecognized dataset {dataset}")
        try:
            fetch(dataset)
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            url = (
                DRIVE
                if dataset == "pvf"
                else (
                    f"https://github.com/{REPOS[dataset]}/blob/master/{ARCHIVES[dataset]}"
                )
            )
            failures.append(
                f"{dataset}: {exc}. Download {url} to {RAW / dataset / ARCHIVES[dataset]}."
            )
    if failures:
        raise SystemExit("\n".join(failures))
