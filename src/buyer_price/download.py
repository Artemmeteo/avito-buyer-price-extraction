import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import httpx

DATASET_URL = "https://stepik.org/media/attachments/lesson/2756239/Данные_для_кандидатов.zip"
SPLITS = ("train", "val", "test")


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
    directory.mkdir(parents=True, exist_ok=True)
    missing = []
    for split in SPLITS:
        path = directory / f"{split}.csv"
        if not path.exists():
            missing.append(path.name)
        elif not path.is_file():
            raise ValueError(f"Expected a CSV file at {path}")
    if not missing:
        return

    with TemporaryDirectory(dir=directory) as staging:
        folder = Path(staging)
        archive = folder / "stepik.zip"
        fetch_archive(archive)
        try:
            with ZipFile(archive) as source:
                names = source.namelist()
                for name in missing:
                    if names.count(name) != 1:
                        raise ValueError(f"Expected exactly one {name} in the Stepik archive")
                    (folder / name).write_bytes(source.read(name))
        except BadZipFile as error:
            raise ValueError("Invalid Stepik ZIP archive") from error
        for name in missing:
            target = directory / name
            try:
                target.hardlink_to(folder / name)
            except FileExistsError:
                if not target.is_file():
                    raise
