"""Ensure the MLflow artifact bucket is accessible before starting the server."""

import os

import boto3
from botocore.client import BaseClient
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


def ensure_bucket(client: BaseClient, name: str) -> None:
    try:
        client.head_bucket(Bucket=name)
    except ClientError as error:
        status = error.response["ResponseMetadata"]["HTTPStatusCode"]
        code = error.response["Error"]["Code"]
        if status != 404 or code not in {"404", "NotFound", "NoSuchBucket"}:
            raise
    else:
        return

    try:
        client.create_bucket(Bucket=name)
    except ClientError as error:
        # A concurrent initializer may have created the bucket after our HEAD.
        if error.response["ResponseMetadata"]["HTTPStatusCode"] != 409:
            raise
    client.head_bucket(Bucket=name)


def main() -> None:
    try:
        client = boto3.client(
            "s3",
            endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"],
            region_name="us-east-1",
            config=Config(
                s3={"addressing_style": "path"},
                connect_timeout=3,
                read_timeout=5,
                retries={"mode": "standard", "total_max_attempts": 4},
            ),
        )
        ensure_bucket(client, os.environ["MLFLOW_ARTIFACT_BUCKET"])
    except (BotoCoreError, ClientError, KeyError, ValueError):
        raise SystemExit("Artifact bucket initialization failed.") from None
    print("Artifact bucket is ready.")


if __name__ == "__main__":
    main()
