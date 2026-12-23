"""Who is asking, and what may they see? Optional: AUTH_ENABLED=false keeps the open demo as it is.

With it on, every request is one of two readers:

    no key         may search the public collections, and nothing else
    an API key     belongs to one tenant and carries the groups of the person or service using it.
                   It may search the public collections and its own tenant's documents, except the
                   ones shared only with groups it does not have

The tenant and the groups are looked up from the key on every request, so revoking a key or taking
away a group works immediately. Nothing in the request body can widen them.

    python -m app.auth create --tenant acme --name "Asha, HR" --groups hr,managers
    python -m app.auth list
    python -m app.auth revoke <first characters of the key hash>
"""

import argparse
import hashlib
import re
import secrets
from dataclasses import dataclass

from .config import settings
from .db import close_pool, conn, open_pool

_TENANT = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")
_GROUP = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


@dataclass(frozen=True)
class Access:
    tenant: str | None = None
    groups: tuple[str, ...] | None = None  # None: permissions are not checked (no login)

    @property
    def collection(self) -> str | None:
        """Where this tenant's documents live."""
        return f"tn_{self.tenant}" if self.tenant else None

    def may_search(self, collection: str, public: tuple[str, ...]) -> bool:
        return collection in public or (self.collection is not None and collection == self.collection)


OPEN = Access()                 # AUTH_ENABLED=false
ANONYMOUS = Access(groups=())   # login is on, no key was sent


def _hash(key: str) -> str:
    # keys are 256 random bits, so a plain hash is enough (nothing to guess, unlike a password)
    return hashlib.sha256(key.encode()).hexdigest()


def clean_groups(groups) -> list[str]:
    out = sorted({g.strip() for g in groups if g.strip()})
    if any(not _GROUP.fullmatch(g) for g in out):
        raise ValueError("group names may use letters, digits, '_', '.' and '-'")
    return out


def create_key(tenant: str, name: str, groups=()) -> str:
    if not _TENANT.fullmatch(tenant):
        raise ValueError("tenant must be 1-40 lower-case letters, digits, '-' or '_'")
    key = "rl_" + secrets.token_urlsafe(32)
    with conn() as c:
        c.execute("INSERT INTO api_keys (key_hash, tenant, name, groups) VALUES (%s, %s, %s, %s)",
                  (_hash(key), tenant, name, clean_groups(groups)))
    return key


def revoke_key(hash_prefix: str) -> int:
    if not re.fullmatch(r"[0-9a-f]{8,64}", hash_prefix):
        raise ValueError("give at least the first 8 characters of the key hash")
    with conn() as c:
        return c.execute(
            "UPDATE api_keys SET revoked_at = now() WHERE key_hash LIKE %s AND revoked_at IS NULL",
            (hash_prefix + "%",),
        ).rowcount


def identify(authorization: str | None) -> Access | None:
    """The reader behind an Authorization header, or None when the header is not a valid key."""
    if not settings.auth_enabled:
        return OPEN
    if not authorization:
        return ANONYMOUS
    scheme, _, key = authorization.partition(" ")
    if scheme.lower() != "bearer" or not key.strip():
        return None
    with conn() as c:
        row = c.execute("SELECT tenant, groups FROM api_keys WHERE key_hash = %s AND revoked_at IS NULL",
                        (_hash(key.strip()),)).fetchone()
    return Access(row[0], tuple(sorted(row[1]))) if row else None


def main():
    ap = argparse.ArgumentParser(description="manage API keys")
    sub = ap.add_subparsers(dest="command", required=True)
    new = sub.add_parser("create")
    new.add_argument("--tenant", required=True)
    new.add_argument("--name", required=True)
    new.add_argument("--groups", default="", help="comma separated")
    sub.add_parser("list")
    sub.add_parser("revoke").add_argument("hash_prefix")
    args = ap.parse_args()

    open_pool()
    try:
        if args.command == "create":
            print(create_key(args.tenant, args.name, args.groups.split(",")))
            print("Copy it now. Only its hash is stored, so it cannot be shown again.")
        elif args.command == "revoke":
            print(f"{revoke_key(args.hash_prefix)} key(s) revoked")
        else:
            with conn() as c:
                rows = c.execute("SELECT key_hash, tenant, name, groups, revoked_at"
                                 " FROM api_keys ORDER BY created_at")
                for h, tenant, name, groups, revoked in rows:
                    print(h[:12], tenant, name, ",".join(groups) or "-", "revoked" if revoked else "active")
    except ValueError as e:
        ap.error(str(e))
    finally:
        close_pool()


if __name__ == "__main__":
    main()
