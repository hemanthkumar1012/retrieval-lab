# Tenants and permissions

Off by default. Without it the demo works as before: anyone can search the public collections, and
uploads go into a private workspace whose random id works like a password.

## Switching it on

1. Run `sql/migrations/003_versions_and_permissions.sql` (new databases have it already).
2. Make a key for each person or service. The key is shown once, only its hash is stored.

   ```bash
   python -m app.auth create --tenant acme --name "Asha, HR" --groups hr,managers
   python -m app.auth list
   python -m app.auth revoke 3f9a1c2b7d10
   ```

3. Set `AUTH_ENABLED=true`. Without a key people can then search only the public collections, and the
   upload panel of the page disappears.

Existing visitor workspaces cannot be reached while login is on. They expire as usual.

## Using it

A tenant's documents are in the collection `tn_<tenant>`.

```bash
KEY="Authorization: Bearer rl_..."
curl -H "$KEY" -F file=@bands.pdf -F groups=hr localhost:8000/documents       # only the hr group
curl -H "$KEY" localhost:8000/documents                                       # what I may see
curl -H "$KEY" -H "If-Match: 1" -X PUT -F file=@bands-v2.pdf localhost:8000/documents/<id>
curl -H "$KEY" -X PUT -H "content-type: application/json" \
     -d '{"groups": null}' localhost:8000/documents/<id>/access                # everyone in the tenant
curl -H "$KEY" -H "content-type: application/json" \
     -d '{"query": "salary bands", "collection": "tn_acme"}' localhost:8000/search
```

## Rules

- The key decides the tenant and the groups. A different `tenant` in the body is refused.
- A document without groups is visible to the whole tenant.
- You can share only with groups you are in.
- Anyone who may see a document may also replace, share or delete it. There are no read-only roles.
- A document you may not see behaves exactly like one that does not exist.
