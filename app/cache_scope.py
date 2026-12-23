"""Which cached answers a request may reuse.

A cached answer is only reused inside the same scope: tenant, document collection, chunking
strategy, retrieval mode and version. Different tenants never share entries, so one tenant cannot be
served an answer built for another. With AUTH_ENABLED the tenant comes from the API key. The open demo
has no login, so there it comes from the request (default "public") and protects nothing by itself.

Kept free of database and numpy imports so it can be unit tested on its own.
"""
import re

DEFAULT_TENANT = "public"
TENANT_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_TENANT_RE = re.compile(TENANT_PATTERN)


def normalise_tenant(tenant: str | None) -> str:
    if not tenant:
        return DEFAULT_TENANT
    # "|" separates the parts of a scope, so a tenant must never contain it.
    if not _TENANT_RE.fullmatch(tenant):
        raise ValueError("tenant must be 1-64 letters, digits, '-' or '_'")
    return tenant


def scope_for(strategy: str, mode: str, tenant: str | None = None, collection: str = "scifact",
              version: str = "") -> str:
    """`version` says what the answer was built from: corpus revision, permissions, models and
    settings (see documents.answer_version)."""
    scope = f"{normalise_tenant(tenant)}|{collection}|{strategy}|{mode}"
    return f"{scope}|{version}" if version else scope


def collection_of(scope: str) -> str:
    return scope.split("|")[1]
