"""Sign-in checks. Tokens here are signed with a throwaway key standing in for
Google's, so the full verification path runs with no network.

Auth must never fail open: a deploy that requires sign-in but has no project
configured refuses requests instead of treating everyone as anonymous."""

import datetime
import time

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from fastapi import HTTPException
from google.auth import crypt, jwt

from app.config import settings
from app.core import auth

PROJECT = "demo-project"


def _key_and_cert():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(1).not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
    )
    key_pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    return key_pem, cert.public_bytes(serialization.Encoding.PEM).decode()


GOOGLE_KEY, GOOGLE_CERT = _key_and_cert()
OTHER_KEY, _ = _key_and_cert()


def token(key=GOOGLE_KEY, **overrides):
    now = int(time.time())
    claims = {
        "iss": f"https://securetoken.google.com/{PROJECT}",
        "aud": PROJECT,
        "sub": "user-123",
        "iat": now,
        "exp": now + 3600,
        "auth_time": now,
    }
    claims.update(overrides)
    return jwt.encode(crypt.RSASigner.from_string(key, key_id="kid-1"), claims).decode()


@pytest.fixture
def auth_config(monkeypatch):
    """Set the auth settings, with Google's keys replaced by the test key."""

    def apply(project: str, required: bool = False):
        monkeypatch.setattr(settings, "FIREBASE_PROJECT_ID", project)
        monkeypatch.setattr(settings, "AUTH_REQUIRED", required)
        monkeypatch.setattr(auth, "google_certs", lambda: {"kid-1": GOOGLE_CERT})

    return apply


def test_no_project_and_not_required_is_anonymous(auth_config):
    auth_config("")
    assert auth.verify_token("") == {"uid": "anonymous"}
    assert not auth.enabled() and auth.error() is None


def test_no_project_but_required_refuses(auth_config):
    auth_config("", required=True)
    with pytest.raises(HTTPException) as e:
        auth.verify_token(token())
    assert e.value.status_code == 503
    assert "AUTH_REQUIRED" in auth.error()


def test_valid_token_is_accepted(auth_config):
    auth_config(PROJECT, required=True)
    claims = auth.verify_token(token())
    assert claims["uid"] == "user-123"
    assert auth.enabled() and auth.error() is None


def test_missing_token_is_refused(auth_config):
    auth_config(PROJECT)
    with pytest.raises(HTTPException) as e:
        auth.verify_token("")
    assert e.value.status_code == 401


BAD_TOKENS = {
    "another project's token": lambda: token(aud="someone-elses-project"),
    "wrong issuer": lambda: token(iss="https://evil.example/demo-project"),
    "expired": lambda: token(iat=int(time.time()) - 7200, exp=int(time.time()) - 3600),
    "no user id": lambda: token(sub=""),
    "signed with a key that isn't Google's": lambda: token(key=OTHER_KEY),
    "not a token at all": lambda: "not.a.token",
}


@pytest.mark.parametrize("make", BAD_TOKENS.values(), ids=BAD_TOKENS.keys())
def test_bad_tokens_are_refused(auth_config, make):
    auth_config(PROJECT)
    with pytest.raises(HTTPException) as e:
        auth.verify_token(make())
    assert e.value.status_code == 401


def test_unreachable_google_keys_refuse_rather_than_admit(auth_config, monkeypatch):
    auth_config(PROJECT)

    def down():
        raise ConnectionError("no network")

    monkeypatch.setattr(auth, "google_certs", down)
    with pytest.raises(HTTPException) as e:
        auth.verify_token(token())
    assert e.value.status_code == 503


def test_routes_refuse_and_health_says_why(auth_config):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)  # no `with`: skips the startup model warm-up

    auth_config(PROJECT, required=True)
    assert client.get("/api/runs").status_code == 401
    assert client.get("/api/runs", headers={"Authorization": "Bearer not.a.token"}).status_code == 401
    stream = client.get("/api/research/stream", params={"q": "a long enough question"})
    assert stream.status_code == 401
    assert client.get("/api/health").json()["auth_enabled"] is True

    auth_config("", required=True)
    assert client.get("/api/runs").status_code == 503
    health = client.get("/api/health").json()
    assert health["auth_enabled"] is False and "AUTH_REQUIRED" in health["auth_error"]
