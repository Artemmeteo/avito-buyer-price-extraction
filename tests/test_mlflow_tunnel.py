import json
import runpy
import stat
from unittest.mock import Mock

import pytest


def test_single_host():
    allowed = runpy.run_path("infra/mlflow/start.py")["allowed_hosts"]
    local = "127.0.0.1:5001,localhost:5001"
    host = "sample.ngrok-free.dev"
    assert allowed(local, "") == local
    assert allowed(local, host) == f"{local},{host}"
    for invalid in ("*", "*.example.org", "foo.bar,baz.com", "https://foo.bar", "foo.bar:443"):
        with pytest.raises(ValueError):
            allowed(local, invalid)


def test_policy_is_private_and_enforced(tmp_path):
    module = runpy.run_path("scripts/mlflow_tunnel.py")
    path = tmp_path / "policy.json"
    module["init_policy"](path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    first = module["read_credentials"](path)
    module["init_policy"](path)
    assert first == module["read_credentials"](path)
    policy = json.loads(path.read_text())
    policy["on_http_request"][0]["actions"][0]["config"]["enforce"] = False
    path.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="Invalid"):
        module["read_credentials"](path)


@pytest.mark.parametrize("anonymous", [200, 302, 401, 403])
def test_auth_probes(monkeypatch, anonymous):
    check = runpy.run_path("scripts/mlflow_tunnel.py")["check_access"]
    client = Mock()
    client.post.side_effect = [
        Mock(status_code=anonymous),
        Mock(status_code=401),
        Mock(status_code=200, json=lambda: {"experiments": []}),
    ]
    from contextlib import nullcontext

    monkeypatch.setattr("httpx.Client", lambda **kwargs: nullcontext(client))
    if anonymous in (401, 403):
        check("https://example.test", ("sample", "test"))
        assert [c.kwargs["auth"] for c in client.post.call_args_list] == [
            None,
            ("invalid", "invalid"),
            ("sample", "test"),
        ]
    else:
        with pytest.raises(RuntimeError, match="gate"):
            check("https://example.test", ("sample", "test"))
        assert client.post.call_count == 1
