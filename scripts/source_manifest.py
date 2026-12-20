import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

MANIFEST = "source_manifest.json"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_digest(files: dict[str, str]) -> str:
    return digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def permitted(name: str) -> bool:
    path = PurePosixPath(name)
    if path.as_posix() != name or path.is_absolute() or ".." in path.parts:
        return False
    if name in {
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".env.example",
        "README.md",
        "Taskfile.yml",
        ".pre-commit-config.yaml",
    }:
        return True
    suffixes = {
        "src": ".py",
        "scripts": ".py",
        "tests": ".py",
        "configs": ".yaml",
        "docs": ".md",
        "notebooks": ".ipynb",
    }
    return (
        len(path.parts) > 1
        and suffixes.get(path.parts[0]) == path.suffix
        and all(not part.startswith(".") for part in path.parts)
    )


def verify_manifest(root: Path) -> dict:
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    files = manifest["files"]
    if not files or manifest["source_sha256"] != source_digest(files):
        raise ValueError("Invalid source fingerprint")
    for name, expected in files.items():
        path = root / name
        if not permitted(name) or path.resolve() != path.absolute() or not path.is_file():
            raise ValueError(f"Invalid source path: {name}")
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Source SHA-256 mismatch: {name}")
    return manifest


def extract_verified(archive_path: Path, root: Path) -> dict:
    with ZipFile(archive_path) as archive:
        names = archive.namelist()
        manifest = json.loads(archive.read(MANIFEST))
        files = manifest["files"]
        if len(names) != len(set(names)) or set(names) != set(files) | {MANIFEST}:
            raise ValueError("Unexpected or duplicate archive entries")
        if not files or manifest["source_sha256"] != source_digest(files):
            raise ValueError("Invalid source fingerprint")
        for name, expected in files.items():
            if not permitted(name) or digest(archive.read(name)) != expected:
                raise ValueError(f"Invalid archive source: {name}")
        root.mkdir(parents=True, exist_ok=False)
        for name in names:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(name))
    return verify_manifest(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    result = (
        extract_verified(args.archive, args.root) if args.archive else verify_manifest(args.root)
    )
    print(result["source_sha256"])


if __name__ == "__main__":
    main()
