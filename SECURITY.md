# Security policy

## Supported versions

Security fixes are applied to the latest revision of `main`. Older commits and
unmaintained forks are not supported.

## Reporting a vulnerability

**Do not open a public issue for a suspected vulnerability.**

Use GitHub's private vulnerability reporting:
[Security → Report a vulnerability](https://github.com/leonhelfinger/Viralytics/security/advisories/new).
If that form is unavailable, contact the maintainer privately through GitHub
and share only a short summary until a private channel is arranged.

Please include:

- affected endpoint, script, or file
- conditions needed to reproduce the issue
- impact and any suggested mitigation
- a minimal proof of concept using synthetic data

Do not include live credentials, real user data, or production secrets. Please
allow time for acknowledgement and a fix before public disclosure.

## Security model

### Inference API

- `MINIONS_API_KEY` is required; the service fails closed if it is missing or
  shorter than 16 characters.
- Only `/`, `/health`, and `/api/v1/health` are public, and they expose only a
  minimal status payload. Prediction, optimisation, and drift endpoints require
  `X-API-Key`.
- Request bodies have a size limit, are required to be JSON objects, and are
  validated field by field before model loading.
- Local video input is disabled unless `MINIONS_VIDEO_ROOT` is set. Paths are
  resolved and must remain inside that directory.
- `gs://` inputs must use a configured bucket and live below `VIDEO_GCS_PREFIX`;
  object size is checked against `MINIONS_MAX_VIDEO_BYTES`.
- CORS headers are emitted only for explicitly configured origins.
- Unhandled exception details are logged server-side and are not returned to
  clients.
- The server binds to loopback by default. Container images set
  `MINIONS_HOST=0.0.0.0` because Cloud Run terminates TLS and routes traffic.

The shared API key is coarse-grained authentication, not a full identity
system. The API has no built-in per-client rate limiting. For a multi-tenant
deployment, put it behind an authenticated gateway with quotas and audit logs.

### Secrets and credentials

- Configuration comes from environment variables loaded by python-dotenv.
  `.env`, credential JSON files, cookie files, and local Cloud SDK state are
  ignored by Git, Docker, and gcloud.
- `.env.example` contains placeholders only.
- Prefer Application Default Credentials. If a local service-account key is
  unavoidable, keep it outside version control and grant least privilege.
- A credential that has ever been committed, logged, or shared must be revoked
  or rotated. Removing the text from the current branch does not invalidate it;
  rewrite all Git refs and purge caches before publication.
- Cloud Run deployments should use Secret Manager where available. The
  deployment script passes the key through a mode-600 environment file and
  never prints it.

### Model and data artifacts

Model artifacts loaded with `joblib`, `pickle`, or PyTorch can execute code.
Only load artifacts produced by a trusted pipeline. Prefer storing a SHA-256
digest alongside each artifact and verifying it before loading. PyTorch state
dicts are loaded with `weights_only=True`.

The repository does not ship private datasets, transcripts, or trained model
artifacts. Do not add them unless their provenance, consent, and licence permit
publication.

### Dependencies and CI

- CI installs the pinned minimal set in `requirements-ci.txt` and runs with
  read-only repository permissions.
- GitHub Actions are pinned to immutable commit SHAs.
- Dependabot security alerts and automatic security updates are enabled.
  Routine Dependabot version-update PRs are not scheduled; dependency upgrades
  are reviewed deliberately.
- The full runtime dependency set in `requirements.txt` is not fully locked,
  and the container base tag can move. Pin and scan images before a production
  release (for example with `pip-audit` and image scanning).

## Maintainer checklist before making a repository public

- [ ] Revoke or rotate every credential that has ever been committed or shared.
- [ ] Purge leaked values from all branches, tags, pull requests, and caches;
      verify with multiple refs and a secret scanner.
- [ ] Enable GitHub secret scanning, push protection, private vulnerability
      reporting, branch protection, and two-factor authentication.
- [ ] Review collaborators, deploy keys, webhooks, Actions secrets, and stale
      branches/tags.
- [ ] Confirm that datasets, screenshots, notebooks, and model artifacts have a
      licence and privacy basis for publication.
- [ ] Run dependency and container scans, then verify the deployed API rejects
      unauthenticated and oversized requests.
- [ ] Review documentation for live URLs, project identifiers, and personal
      paths that do not need to be public.

If a secret was committed, coordinate a history rewrite across every ref and
force-push the cleaned repository. Rotate the credential first; history
rewriting alone does not protect a value that was already copied.
