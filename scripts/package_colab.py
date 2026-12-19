"""Only package project sources, never the working directory as a whole."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from buyer_price.config import Settings

files = [
    Path(name)
    for name in (
        "pyproject.toml",
        "uv.lock",
        ".python-version",
        ".env.example",
        "README.md",
        "docs/plan.md",
        "docs/catboost.md",
        "docs/mlflow.md",
        "Taskfile.yml",
        ".pre-commit-config.yaml",
        "scripts/check_notebooks.py",
        "scripts/package_colab.py",
        "scripts/smoke_mlflow.py",
    )
]
for pattern in (
    "src/**/*.py",
    "configs/**/*.yaml",
    "notebooks/*.ipynb",
    "tests/**/*.py",
):
    files.extend(
        path for path in sorted(Path().glob(pattern)) if path != Path("tests/test_tracking_env.py")
    )

destination = Settings().artifacts_dir / "buyer-price-colab.zip"
destination.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
    for path in files:
        if path.resolve() != path.absolute():
            raise ValueError(f"Refusing to package a symbolic link: {path}")
        archive.write(path)
print(destination)
