"""API keys: `lcp_<8-char id>_<32-char secret>`. Only HMAC-SHA256(pepper, secret) is stored.

The id is public (it appears in logs and the admin UI); the secret is shown once, when the key is created.
Keys are high-entropy random strings, so a keyed hash is enough (no slow password hash is needed), and the
pepper (kept outside the database) means a copy of the database alone cannot be used to test guesses.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import string
from pathlib import Path

KEY_FORMAT = re.compile(r"^lcp_([a-z0-9]{8})_([A-Za-z0-9_-]{32,64})$")
_ID_ALPHABET = string.ascii_lowercase + string.digits


def new_key() -> tuple[str, str, str]:
    """A new key: (key id, full key to hand out once, secret)."""
    key_id = "".join(secrets.choice(_ID_ALPHABET) for _ in range(8))
    secret = secrets.token_urlsafe(32)[:43]
    return key_id, f"lcp_{key_id}_{secret}", secret


def parse_key(value: str) -> tuple[str, str] | None:
    """(key id, secret) of a well-formed key, else None."""
    match = KEY_FORMAT.match(value.strip())
    return (match.group(1), match.group(2)) if match else None


def hash_secret(pepper: str, secret: str) -> str:
    """The stored form of a secret."""
    return hmac.new(pepper.encode(), secret.encode(), hashlib.sha256).hexdigest()


def verify_secret(pepper: str, secret: str, stored: str) -> bool:
    """Constant-time comparison with the stored hash."""
    return hmac.compare_digest(hash_secret(pepper, secret), stored)


def load_or_create_secret(path: Path, nbytes: int = 32) -> str:
    """A random secret kept in a file (created with mode 0600 on first use)."""
    if path.exists():
        return path.read_text().strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_urlsafe(nbytes)
    path.touch(mode=0o600)
    path.write_text(value)
    return value


def resolve_pepper(configured: str, keys_dir: Path) -> str:
    """The configured pepper, or one generated into the keys volume. Weak values are refused."""
    if configured:
        if len(configured) < 32 or "change-me" in configured:
            raise ValueError("KEY_PEPPER must be at least 32 random characters (or empty to generate one)")
        return configured
    return load_or_create_secret(keys_dir / "key-pepper")
