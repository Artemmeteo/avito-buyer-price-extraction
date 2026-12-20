import csv
import json
import sys
from zipfile import ZipFile

import httpx
import polars as pl
import pytest
from pydantic import ValidationError

from buyer_price import download
from buyer_price.cli import main
from buyer_price.data import SplitConfig, assign_split, clean_train, load_split
from buyer_price.domain import Message, PriceCandidate
from buyer_price.download import ensure_data, sha256


def test_candidate_preserves_buyer_text():
    messages = [Message(side=False, text="...12,5к?"), Message(side=True, text="13,5к")]
    span = PriceCandidate(message_index=0, start=3, end=8)
    assert span.extract(messages) == "12,5к"
    with pytest.raises(ValidationError):
        PriceCandidate(message_index=0, start=5, end=5)
    with pytest.raises(ValueError):
        PriceCandidate(message_index=1, start=0, end=5).extract(messages)
    with pytest.raises(ValueError):
        PriceCandidate(message_index=0, start=3, end=12).extract(messages)


@pytest.fixture
def release(tmp_path, monkeypatch):
    folder = tmp_path / "source"
    folder.mkdir()
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as bundle:
        for split, count in (("train", 20), ("val", 4), ("test", 4)):
            path = folder / f"{split}.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                labeled = split != "test"
                writer.writerow(
                    ["chat_id", "vertical", "payload"] + (["target"] if labeled else [])
                )
                for i in range(count):
                    uid = f"{split}-{i:03}"
                    chat = json.dumps([{"side": False, "text": uid}])
                    target = uid if i % 2 else "NONE"
                    writer.writerow([uid, "Goods", chat] + ([target] if labeled else []))
            bundle.write(path, path.name)
    monkeypatch.setattr(
        download, "fetch_archive", lambda path: path.write_bytes(archive.read_bytes())
    )
    data = tmp_path / "data"
    monkeypatch.setenv("BUYER_PRICE_DATA_DIR", str(data))
    monkeypatch.setenv("BUYER_PRICE_ARTIFACTS_DIR", str(tmp_path))
    return data


def test_data_commands_are_reproducible(release, tmp_path, monkeypatch):
    for command in ["download", "validate-data", "prepare"]:
        monkeypatch.setattr(sys, "argv", ["buyer-price", command])
        main()
    out = tmp_path / "prepared"
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["holdout_rows"] == 4
    assert manifest["train_rows"] == 16
    assert manifest["prepared_sha256"] == sha256(out / "train.parquet")
    first = pl.read_parquet(out / "train.parquet")
    monkeypatch.setattr(download, "fetch_archive", lambda path: pytest.fail("unexpected download"))
    main()
    assert first.equals(pl.read_parquet(out / "train.parquet"))


def test_download_recovers_incomplete_cache_and_respects_modified_files(release):
    ensure_data(release)
    (release / "val.csv").unlink()
    ensure_data(release)
    assert (release / "val.csv").is_file()
    train = release / "train.csv"
    train.write_bytes(b"custom")
    (release / "test.csv").unlink()
    ensure_data(release)
    assert train.read_bytes() == b"custom"
    assert (release / "test.csv").is_file()


def test_invalid_release_publishes_nothing(release, monkeypatch):
    def incomplete(path):
        with ZipFile(path, "w") as archive:
            archive.writestr("train.csv", "train")
            archive.writestr("val.csv", "val")

    monkeypatch.setattr(download, "fetch_archive", incomplete)
    with pytest.raises(ValueError, match=r"exactly one test\.csv"):
        ensure_data(release)
    assert not list(release.iterdir())
    monkeypatch.setattr(download, "fetch_archive", lambda path: path.write_bytes(b"invalid"))
    with pytest.raises(ValueError, match="Invalid Stepik ZIP"):
        ensure_data(release)
    assert not list(release.iterdir())


def test_existing_files_do_not_require_original_hashes(release, monkeypatch):
    ensure_data(release)
    (release / "train.csv").write_bytes(b"local")
    monkeypatch.setattr(download, "fetch_archive", lambda _: pytest.fail("unexpected download"))
    ensure_data(release)
    assert (release / "train.csv").read_bytes() == b"local"


def test_stream_download(tmp_path, monkeypatch):
    response = httpx.Response(
        200, content=b"test", request=httpx.Request("GET", "https://stepik.org")
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda request: response))
    monkeypatch.setattr(httpx, "stream", client.stream)
    download.fetch_archive(tmp_path / "archive")
    assert (tmp_path / "archive").read_bytes() == b"test"
    client.close()


def test_cleaning_and_split_are_grouped_and_order_independent(release):
    ensure_data(release)
    frame = load_split(release / "train.csv")
    repeated = frame.head(1)
    conflict = frame.slice(1, 1).with_columns(target=pl.lit("other"))
    mixed = frame.slice(2, 1).with_columns(chat_id=pl.lit("007"), vertical=pl.lit("Services"))
    val = frame.tail(1).with_columns(chat_id=pl.lit("val-id"))
    raw = pl.concat([frame, repeated, conflict, mixed])
    clean, excluded = clean_train(raw, val)
    assert excluded == {"conflicting_rows": 2, "duplicate_rows": 1, "overlapping_rows": 1}
    config = SplitConfig(seed=42, holdout_fraction=0.2)
    result = assign_split(clean, config)
    assert result.equals(assign_split(clean.reverse(), config))
    assert result.group_by("payload").agg(pl.col("split").n_unique())["split"].max() == 1
    assert set(result["payload"]).isdisjoint(val["payload"])
    assert "007" in result["chat_id"]
    assert not result.equals(assign_split(clean, SplitConfig(seed=43, holdout_fraction=0.2)))
    with pytest.raises(ValueError, match="empty"):
        assign_split(repeated, config)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("", "blank"),
        ("[]", "empty dialogue"),
        ('[{"side":"false","text":"private"}]', "invalid payload"),
        ("private", "invalid payload"),
    ],
)
def test_invalid_payloads_do_not_leak_text(tmp_path, payload, message):
    path = tmp_path / "test.csv"
    pl.DataFrame({"chat_id": ["007"], "vertical": ["Goods"], "payload": [payload]}).write_csv(path)
    with pytest.raises(ValueError, match=message) as error:
        load_split(path)
    assert "private" not in str(error.value)


def test_holdout_only_and_mismatched_manifest(release, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["buyer-price", "prepare"])
    main()
    out = tmp_path / "prepared"
    parquet = out / "train.parquet"
    frame = pl.read_parquet(parquet).filter(pl.col("split") == "holdout")
    assert len(frame) == 4
    frame = frame.with_columns(
        vertical=pl.Series(["Goods", "Transport", "Realty", "Services"]),
        target=pl.lit("100"),
    )
    frame.write_parquet(parquet)
    path = tmp_path / "predictions.csv"
    frame.select("chat_id", target_price="target").write_csv(path)
    monkeypatch.setattr(sys, "argv", ["buyer-price", "evaluate", str(path), "--split", "holdout"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "SHA-256" in capsys.readouterr().err
    manifest = out / "manifest.json"
    report = json.loads(manifest.read_text())
    report["prepared_sha256"] = sha256(parquet)
    manifest.write_text(json.dumps(report))
    main()
    assert "Macro-F1 1.000000" in capsys.readouterr().out
