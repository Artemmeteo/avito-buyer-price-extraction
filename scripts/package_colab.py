import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from source_manifest import MANIFEST, digest, permitted, source_digest

from buyer_price.config import Settings
from buyer_price.infrastructure.experiments import git_metadata


def main() -> None:
    subprocess.run([shutil.which("python") or "python", "scripts/check_notebooks.py"], check=True)  # noqa: S603
    files = [
        Path(name)
        for name in (
            "pyproject.toml",
            "uv.lock",
            ".python-version",
            ".env.example",
            "README.md",
            "Taskfile.yml",
            ".pre-commit-config.yaml",
            "scripts/check_notebooks.py",
            "scripts/package_colab.py",
            "scripts/package_span_run.py",
            "scripts/source_manifest.py",
            "scripts/colab_data_check.py",
            "scripts/log_saved_experiment.py",
        )
    ]
    for pattern in ("src/**/*.py", "configs/**/*.yaml", "notebooks/*.ipynb", "tests/**/*.py"):
        files.extend(
            path
            for path in sorted(Path().glob(pattern))
            if path.name not in {"test_tracking_env.py", "test_mlflow_tunnel.py"}
        )
    payload = {}
    for path in files:
        if not permitted(path.as_posix()) or path.resolve() != path.absolute():
            raise ValueError(f"Invalid source file: {path}")
        payload[path.as_posix()] = path.read_bytes()
    hashes = {name: digest(data) for name, data in payload.items()}
    commit, dirty = git_metadata()
    manifest = {
        "git_commit": commit,
        "dirty": dirty,
        "files": hashes,
        "source_sha256": source_digest(hashes),
    }
    destination = Settings().artifacts_dir / "buyer-price-colab.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in payload.items():
            archive.writestr(name, data)
        archive.writestr(MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
