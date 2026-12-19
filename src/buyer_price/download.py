"""Fetch the pinned Stepik release into an offline cache."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx

DATASET_URL = "https://stepik.org/media/attachments/lesson/2756239/Данные_для_кандидатов.zip"
ARCHIVE_SHA256 = "fd01547316c90b6f57f18a015ae4ba2ca44b72132365900a5c03c6a5cfcd7a73"
CSV_SHA256 = {
    "train.csv": "5a6312e4e1d2df940e194647ea6775b120170caf9e820641b8490e01b34e3d70",
    "val.csv": "19d424038a373db9539ddcbbd61371c309a034bc66d46dbd2610403ff60823e6",
    "test.csv": "65e360217585efa520e1ac7959b6d2a3fab107ea40c38950f76c11f5089b3d4c",
}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}. Check the source or use a clean folder."
        )


def fetch_archive(destination: Path) -> None:
    with httpx.stream("GET", DATASET_URL, follow_redirects=True, timeout=90) as response:
        response.raise_for_status()
        with destination.open("wb") as stream:
            for chunk in response.iter_bytes():
                stream.write(chunk)


def ensure_data(directory: Path) -> None:
    """Verify cached files, then publish only missing files from a verified archive."""
    directory.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, digest in CSV_SHA256.items():
        path = directory / name
        if path.exists():
            verify(path, digest)
        else:
            missing.append(name)
    if not missing:
        return

    with TemporaryDirectory(dir=directory) as staging:
        folder = Path(staging)
        archive = folder / "stepik.zip"
        fetch_archive(archive)
        verify(archive, ARCHIVE_SHA256)
        with ZipFile(archive) as source:
            for name in missing:
                if source.namelist().count(name) != 1:
                    raise ValueError(f"Expected exactly one {name} in the Stepik archive")
                (folder / name).write_bytes(source.read(name))
                verify(folder / name, CSV_SHA256[name])
        for name in missing:
            target = directory / name
            try:
                target.hardlink_to(folder / name)
            except FileExistsError:
                verify(target, CSV_SHA256[name])
