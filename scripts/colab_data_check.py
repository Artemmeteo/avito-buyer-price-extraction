import hashlib
import json
from pathlib import Path

from buyer_price.config import Settings
from buyer_price.data import PreparationReport, load_split, read_prepared
from buyer_price.download import SPLITS, sha256

EXPECTED_SPLIT = "790bf0b191674d6a03b170081506b4a6f775abc256c24b8f249c49d21a43f49d"


def main() -> None:
    settings = Settings()
    prepared = settings.artifacts_dir / "prepared"
    manifest = PreparationReport.model_validate_json((prepared / "manifest.json").read_bytes())
    inputs = {split: sha256(settings.data_dir / f"{split}.csv") for split in SPLITS}
    if inputs != manifest.input_sha256:
        raise ValueError("CSV files have changed since preparation")
    frame = read_prepared(prepared)
    counts = {split: frame["split"].eq(split).sum() for split in ("train", "holdout")}
    counts["val"] = len(load_split(settings.data_dir / "val.csv"))
    pairs = frame.select("chat_id", "split").sort("chat_id").rows()
    fingerprint = hashlib.sha256(
        json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    if counts != {"train": 15887, "holdout": 3974, "val": 3621} or fingerprint != EXPECTED_SPLIT:
        raise ValueError("Prepared split differs from the reference")
    report = {
        "counts": counts,
        "input_sha256": {f"{split}.csv": digest for split, digest in inputs.items()},
        "split_sha256": fingerprint,
        "prepared_sha256": manifest.prepared_sha256,
    }
    Path(settings.artifacts_dir / "colab_data_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
