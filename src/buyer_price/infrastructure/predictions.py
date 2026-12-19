import csv
from collections.abc import Iterator, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_rows(path: Path, *, submission: bool = False) -> Iterator[dict[str, str]]:
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if submission and reader.fieldnames != ["chat_id", "target_price"]:
            raise ValueError("Expected header chat_id,target_price")
        for row in reader:
            chat_id = row["chat_id"]
            if not chat_id or not chat_id.strip() or chat_id in seen:
                raise ValueError(f"Missing or duplicate chat_id on line {reader.line_num}")
            seen.add(chat_id)
            if submission and (None in row or not (row["target_price"] or "").strip()):
                raise ValueError(f"Empty price or wrong field count on line {reader.line_num}")
            yield row


def write_predictions(path: Path, predictions: Mapping[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.writer(stream)
            writer.writerow(["chat_id", "target_price"])
            for chat_id, price in predictions.items():
                if not isinstance(chat_id, str) or not chat_id.strip():
                    raise ValueError("Expected a non-empty string chat_id")
                if not isinstance(price, str) or not price.strip():
                    raise ValueError("Expected a non-empty string target_price")
                writer.writerow([chat_id, price])
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
