import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from init_bucket import ensure_bucket, main

BUCKET = "test-artifacts"
PARAMS = {"Bucket": BUCKET}


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    client = boto3.Session().client("s3", region_name="us-east-1")
    with Stubber(client) as stub:
        yield client, stub
        stub.assert_no_pending_responses()


def test_create_once_then_reuse(s3):
    client, stub = s3
    stub.add_client_error("head_bucket", "404", http_status_code=404, expected_params=PARAMS)
    stub.add_response("create_bucket", {}, PARAMS)
    stub.add_response("head_bucket", {}, PARAMS)
    stub.add_response("head_bucket", {}, PARAMS)

    ensure_bucket(client, BUCKET)
    ensure_bucket(client, BUCKET)


@pytest.mark.parametrize("status, code", [(403, "AccessDenied"), (500, "InternalError")])
def test_head_error_never_creates_bucket(s3, status, code):
    client, stub = s3
    stub.add_client_error("head_bucket", code, http_status_code=status, expected_params=PARAMS)
    with pytest.raises(ClientError) as error:
        ensure_bucket(client, BUCKET)
    assert error.value.response["ResponseMetadata"]["HTTPStatusCode"] == status


@pytest.mark.parametrize("accessible", [True, False])
def test_concurrent_creation_rechecks_access(s3, accessible):
    client, stub = s3
    stub.add_client_error(
        "head_bucket", "NoSuchBucket", http_status_code=404, expected_params=PARAMS
    )
    stub.add_client_error(
        "create_bucket", "BucketAlreadyOwnedByYou", http_status_code=409, expected_params=PARAMS
    )
    if accessible:
        stub.add_response("head_bucket", {}, PARAMS)
        ensure_bucket(client, BUCKET)
    else:
        stub.add_client_error("head_bucket", "AccessDenied", http_status_code=403)
        with pytest.raises(ClientError, match="AccessDenied"):
            ensure_bucket(client, BUCKET)


@pytest.fixture
def configured_s3(s3, monkeypatch):
    client, stub = s3
    monkeypatch.setenv("MLFLOW_S3_ENDPOINT_URL", "http://rustfs:9000")
    monkeypatch.setenv("MLFLOW_ARTIFACT_BUCKET", BUCKET)

    def create_client(service, *, endpoint_url, region_name, config):
        assert service == "s3"
        assert endpoint_url == "http://rustfs:9000"
        assert region_name == "us-east-1"
        assert config.s3["addressing_style"] == "path"
        assert config.connect_timeout == 3
        assert config.read_timeout == 5
        assert config.retries["total_max_attempts"] == 4
        return client

    monkeypatch.setattr(boto3, "client", create_client)
    return stub


def test_ready_status(configured_s3, capsys):
    configured_s3.add_response("head_bucket", {}, PARAMS)
    main()
    assert capsys.readouterr() == ("Artifact bucket is ready.\n", "")


def test_creation_denied_exits_with_safe_status(configured_s3):
    configured_s3.add_client_error("head_bucket", "404", http_status_code=404)
    configured_s3.add_client_error(
        "create_bucket", "AccessDenied", "private detail", http_status_code=403
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == "Artifact bucket initialization failed."
