"""Authenticate an AppWorld run with ChatGPT OAuth or an API project key."""

import argparse
import threading
import base64
import hashlib
import json
import os
import re
import secrets
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import jwt


ISSUER = "https://auth.openai.com"
RESOURCE = "https://api.openai.com/v1"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = f"openid profile email offline_access resource.invoke {PLAN_SCOPE}"
STATE = Path(__file__).resolve().parent / ".registration"


class SignInError(RuntimeError):
    pass


class APIKeySession:
    def __init__(self):
        self._key = os.environ.pop("ACON_OPENAI_API_KEY", "").strip()
        if not self._key:
            raise SignInError(
                "ACON_OPENAI_API_KEY is missing. Set it in the environment running this command."
            )

    def headers(self):
        return {"Authorization": f"Bearer {self._key}"}

    def available_models(self):
        response = httpx.get(f"{RESOURCE}/models", headers=self.headers(), timeout=25)
        if not response.is_success:
            raise SignInError(
                f"Cannot list the API project's models (HTTP {response.status_code})."
            )
        return {item["id"] for item in response.json()["data"]}


def connect_retry(fn, *args, **kwargs):
    for i in range(5):
        try:
            return fn(*args, **kwargs)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            if i == 4:
                raise
            time.sleep(3 * 2**i)


def exchange(**fields):
    response = connect_retry(
        httpx.post, TOKEN_URL, data={"resource": RESOURCE, **fields}, timeout=25
    )
    if not response.is_success:
        raise SignInError(
            f"ChatGPT token exchange failed (HTTP {response.status_code})."
        )
    result = response.json()
    if PLAN_SCOPE not in result.get("scope", "").split():
        raise SignInError("The user did not grant ChatGPT plan usage to this tool.")
    return result


class Session:
    def __init__(self, registration, tokens):
        self.refresh_guard = threading.Lock()
        self.client_id = registration["client_id"]
        self.client = httpx.Client(limits=httpx.Limits(keepalive_expiry=45))
        self.replace_tokens(tokens)

    def replace_tokens(self, tokens, clock=time.monotonic):
        self.access_token = tokens["access_token"]
        self.refresh_token = tokens.get(
            "refresh_token", getattr(self, "refresh_token", None)
        )
        self.expires = clock() + int(tokens["expires_in"])

    def headers(self, clock=time.monotonic):
        with self.refresh_guard:
            return self._headers(clock)

    def _headers(self, clock):
        if clock() >= self.expires - 90:
            if not self.refresh_token:
                raise SignInError(
                    "ChatGPT session expired. Start the run again to sign in."
                )
            self.replace_tokens(
                exchange(
                    grant_type="refresh_token",
                    client_id=self.client_id,
                    refresh_token=self.refresh_token,
                )
            )
        return {"Authorization": f"Bearer {self.access_token}"}

    def available_models(self):
        response = connect_retry(
            self.client.get, f"{RESOURCE}/models", headers=self.headers(), timeout=25
        )
        if not response.is_success:
            raise SignInError(
                f"Cannot list this account's models (HTTP {response.status_code})."
            )
        return {
            item["slug"]
            for item in response.json()["models"]
            if item.get("visibility") == "list" and item.get("slug")
        }


def sign_in(profile):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", profile):
        raise ValueError(
            "Profile labels may contain letters, digits, underscores and hyphens."
        )
    STATE.mkdir(exist_ok=True)
    host_file = STATE / "host-id"
    if not host_file.exists():
        host_file.write_text(f"urn:uuid:{uuid.uuid4()}", encoding="ascii")
    registration_file = STATE / f"account-{profile}.json"
    saved = (
        json.loads(registration_file.read_text()) if registration_file.exists() else {}
    )
    verifier, nonce, state = [secrets.token_urlsafe(48) for _ in range(3)]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    result = {}

    class Callback(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            target = urlsplit(self.path)
            values = {key: value[0] for key, value in parse_qs(target.query).items()}
            good = target.path == "/auth/callback" and secrets.compare_digest(
                values.get("state", ""), state
            )
            if good:
                result.update(values)
            self.send_response(200 if good else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(
                b"Callback received. Return to the AppWorld experiment."
                if good
                else b"Invalid callback."
            )

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        server.timeout = 1
        redirect = f"http://127.0.0.1:{server.server_port}/auth/callback"
        params = dict(
            client_id=saved.get("client_id", "dynamic_agent_client"),
            ext_agent_host_id=host_file.read_text(encoding="ascii"),
            response_type="code",
            redirect_uri=redirect,
            scope=SCOPES,
            resource=RESOURCE,
            state=state,
            nonce=nonce,
            code_challenge_method="S256",
            code_challenge=challenge.rstrip(b"=").decode("ascii"),
        )
        if not saved:
            params["agent_name_hint"] = "ACON AppWorld Course Replication"
        url = f"{ISSUER}/api/accounts/authorize?{urlencode(params)}"
        print(
            "Continue with ChatGPT in your browser. Waiting up to five minutes.",
            flush=True,
        )
        if not webbrowser.open(url, new=1):
            raise SignInError("Windows could not open the system browser.")
        deadline = time.monotonic() + 300
        while not result and time.monotonic() < deadline:
            server.handle_request()
    if "code" not in result or "error" in result:
        raise SignInError("ChatGPT authorization was declined or timed out.")
    client_id = result.get("client_id", saved.get("client_id", ""))
    if not client_id.startswith("oaiapp_") or (
        saved and client_id != saved["client_id"]
    ):
        raise SignInError("The callback did not return the expected registered client.")
    tokens = exchange(
        grant_type="authorization_code",
        client_id=client_id,
        code=result["code"],
        code_verifier=verifier,
        redirect_uri=redirect,
    )
    signing_key = jwt.PyJWKClient(f"{ISSUER}/.well-known/jwks.json", timeout=15)
    identity = jwt.decode(
        tokens["id_token"],
        signing_key.get_signing_key_from_jwt(tokens["id_token"]).key,
        algorithms=["RS256"],
        audience=client_id,
        issuer=ISSUER,
        leeway=30,
        options={"require": ["exp", "iss", "aud", "sub", "nonce"]},
    )
    if not secrets.compare_digest(identity["nonce"], nonce):
        raise SignInError("Unexpected ID token nonce.")
    subject_hash = hashlib.sha256(identity["sub"].encode()).hexdigest()
    if saved and saved["subject_hash"] != subject_hash:
        raise SignInError(
            "The signed-in account differs from the profile previously authorized."
        )
    registration = {"client_id": client_id, "subject_hash": subject_hash}
    registration_file.write_text(json.dumps(registration), encoding="utf-8")
    return Session(registration, tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check the models available through ChatGPT plan usage."
    )
    parser.add_argument("--profile", default="pilot")
    args = parser.parse_args()
    models = sign_in(args.profile).available_models()
    print("Eligible models: " + ", ".join(sorted(models)))
