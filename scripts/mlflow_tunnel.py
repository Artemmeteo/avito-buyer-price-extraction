import argparse
import getpass
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
from pathlib import Path

import httpx
from dotenv import dotenv_values

POLICY = Path(".cache/mlflow-ngrok.json")


def policy(credentials: str) -> dict:
    action = {"type": "basic-auth", "config": {"enforce": True, "credentials": [credentials]}}
    return {"on_http_request": [{"actions": [action]}]}


def init_policy(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        read_credentials(path)
        return
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(policy(f"colab-{secrets.token_hex(8)}:{secrets.token_urlsafe(32)}"), stream)


def read_credentials(path: Path) -> tuple[str, str]:
    if path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise ValueError("Expected a private 0600 policy file")
    try:
        data = json.loads(path.read_bytes())
        pair = data["on_http_request"][0]["actions"][0]["config"]["credentials"][0]
    except (ValueError, KeyError, TypeError, IndexError):
        raise ValueError("Invalid Basic Auth policy") from None
    pattern = r"colab-[0-9a-f]{16}:[A-Za-z0-9_-]{43}"
    if not isinstance(pair, str) or not re.fullmatch(pattern, pair) or data != policy(pair):
        raise ValueError("Invalid Basic Auth policy")
    user, password = pair.split(":")
    return user, password


def tunnel_uri() -> str:
    host = dotenv_values(".env.tracking", interpolate=False).get("MLFLOW_TUNNEL_HOST") or ""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.ngrok(?:-free)?\.(?:app|dev)", host):
        raise ValueError("Set MLFLOW_TUNNEL_HOST to the assigned ngrok domain in .env.tracking")
    return f"https://{host}"


def check_access(uri: str, credentials: tuple[str, str]) -> None:
    with httpx.Client(timeout=20, follow_redirects=False, trust_env=False) as client:
        for label, auth in (
            ("anonymous", None),
            ("invalid", ("invalid", "invalid")),
            ("authenticated", credentials),
        ):
            response = client.post(
                f"{uri}/api/2.0/mlflow/experiments/search", auth=auth, json={"max_results": 1}
            )
            print(f"{label} HTTP {response.status_code}")
            if label == "authenticated":
                if response.status_code != 200 or "experiments" not in response.json():
                    raise RuntimeError("Expected a valid MLflow search response")
            elif response.status_code not in (401, 403):
                raise RuntimeError("Basic Auth gate failed. Stop the tunnel")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["init", "start", "check", "copy-uri", "copy-user", "copy-password"]
    )
    action = parser.parse_args().action
    if action == "init":
        init_policy(POLICY)
        print(f"Private policy ready at {POLICY}")
        return
    user, password = read_credentials(POLICY)
    if action == "start":
        agent = shutil.which("ngrok")
        if not agent:
            raise RuntimeError("Install ngrok with brew install --cask ngrok")
        uri = tunnel_uri()
        port = int(dotenv_values(".env.tracking").get("MLFLOW_HOST_PORT") or "5001")
        if not os.isatty(0):
            raise RuntimeError("Start this command in an interactive Mac terminal")
        token = getpass.getpass("ngrok authtoken (hidden): ").strip()
        if not token:
            raise ValueError("Missing ngrok authtoken")
        os.execve(  # noqa: S606
            agent,
            [
                agent,
                "http",
                f"http://127.0.0.1:{port}",
                "--url",
                uri,
                "--traffic-policy-file",
                str(POLICY),
                "--inspect=false",
            ],
            {**os.environ, "NGROK_AUTHTOKEN": token},
        )
    if action == "check":
        check_access(tunnel_uri(), (user, password))
        return
    value = {"copy-user": user, "copy-password": password, "copy-uri": tunnel_uri()}[action]
    subprocess.run(["/usr/bin/pbcopy"], input=value, text=True, check=True)


if __name__ == "__main__":
    main()
