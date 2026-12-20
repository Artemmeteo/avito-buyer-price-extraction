import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from buyer_price.download import verify


def package_run(directory: Path, destination: Path, model: str = "span_ranker") -> None:
    if model == "extractive_qa":
        from buyer_price.infrastructure.models.extractive_qa.bundle import load_manifest
    elif model == "cross_encoder":
        from buyer_price.infrastructure.models.cross_encoder.bundle import load_manifest
    elif model == "span_ranker":
        from buyer_price.infrastructure.models.span_ranker.bundle import load_manifest
    else:
        raise ValueError(f"Unknown ranker: {model}")
    model_dir = directory / "model"
    if model_dir.is_symlink():
        raise ValueError("Expected a local model directory")
    manifest = load_manifest(model_dir)
    for name, digest in manifest.files.items():
        verify(model_dir / name, digest)
    reports = ("metrics.json", "result.json", "training_report.json", "run.json")
    with TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "run.zip"
        with ZipFile(path, "w", compression=ZIP_STORED) as archive:
            for name in reports:
                report = directory / name
                if report.is_symlink() or not report.is_file():
                    raise ValueError(f"Expected a regular report: {name}")
                archive.write(report, name)
            for name in ("manifest.json", *manifest.files):
                archive.write(model_dir / name, f"model/{name}")
        path.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=["span_ranker", "cross_encoder", "extractive_qa"], default="span_ranker"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package_run(args.run_dir, args.output, args.model)
