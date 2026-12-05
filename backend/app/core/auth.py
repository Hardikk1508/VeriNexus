"""Firebase sign-in check for protected routes.

A Firebase ID token is a JWT that Google signs. Checking one needs only Google's
public signing keys and the Firebase project ID, which is public (the frontend
ships it), so the server holds no service-account key or other secret. The
checks follow Firebase's guide for verifying ID tokens with a third-party JWT
library: signature, expiry, audience = project ID, issuer =
securetoken.google.com/<project ID>, and a non-empty subject (the user's uid).

Three states:
- FIREBASE_PROJECT_ID is set: tokens are verified.
- It is empty and AUTH_REQUIRED is off: auth is disabled and every request is
  anonymous, so local development works without a Firebase project.
- It is empty and AUTH_REQUIRED is on: protected routes answer 503. A
  misconfigured deploy must not quietly become an open one. /api/health says why.
"""

import logging
import re
import threading
import time
from typing import Dict, Optional

from fastapi import Header, HTTPException

from app.config import settings

log = logging.getLogger("verinexus.auth")

_CERTS_URL = (
    "https://www.googleapis.com/robot/v1/metadata/x509/securetoken@system.gserviceaccount.com"
)
_certs: Dict[str, str] = {}
_certs_expiry = 0.0
_certs_lock = threading.Lock()


def project_id() -> str:
    return settings.FIREBASE_PROJECT_ID.strip()


def enabled() -> bool:
    return bool(project_id())


def error() -> Optional[str]:
    """Why auth is misconfigured, or None. Safe to show publicly."""
    if not enabled() and settings.AUTH_REQUIRED:
        return "AUTH_REQUIRED is on but FIREBASE_PROJECT_ID is empty"
    return None


def google_certs() -> Dict[str, str]:
    """Google's current token-signing certificates (key id -> PEM), cached for as
    long as Google's Cache-Control header allows, which is how Google announces
    key rotation."""
    global _certs, _certs_expiry
    with _certs_lock:
        if _certs and time.time() < _certs_expiry:
            return _certs
        import requests

        r = requests.get(_CERTS_URL, timeout=10)
        r.raise_for_status()
        max_age = re.search(r"max-age=(\d+)", r.headers.get("Cache-Control", ""))
        _certs = r.json()
        _certs_expiry = time.time() + (int(max_age.group(1)) if max_age else 3600)
        return _certs


def verify_token(token: str) -> dict:
    """Verify a Firebase ID token string. Returns its claims, with uid set."""
    if error():
        raise HTTPException(503, "Sign-in is misconfigured on the server. See /api/health.")
    pid = project_id()
    if not pid:
        return {"uid": "anonymous"}
    if not token:
        raise HTTPException(401, "Missing auth token.")
    try:
        certs = google_certs()
    except Exception as exc:  # noqa: BLE001
        log.error("could not fetch Google's token-signing keys: %s", exc)
        raise HTTPException(503, "Could not check sign-in right now. Try again shortly.") from exc
    try:
        from google.auth import jwt

        claims = jwt.decode(token, certs=certs, audience=pid, clock_skew_in_seconds=10)
    except Exception as exc:  # noqa: BLE001
        log.info("rejected token: %s", exc)
        raise HTTPException(401, "Invalid or expired token.") from exc
    if claims.get("iss") != f"https://securetoken.google.com/{pid}" or not claims.get("sub"):
        raise HTTPException(401, "Invalid or expired token.")
    claims["uid"] = claims["sub"]
    return claims


async def require_user(authorization: str = Header(default="")) -> dict:
    """FastAPI dependency for routes that take the token via Authorization header."""
    token = authorization.removeprefix("Bearer ").strip()
    return verify_token(token)
