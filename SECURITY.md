# Security policy

## Supported versions

Security fixes land on `main` and in the latest PyPI release
(`modeldriftwatch`). Older releases may not receive backports.

## Reporting a vulnerability

Please report privately rather than opening a public issue:

- Preferred: GitHub **private vulnerability reporting** for this repository
  ("Report a vulnerability" under the Security tab), or
- Open a draft security advisory via the repository's Security Advisories page.

Please include: affected version/commit, endpoint or component, a minimal
reproduction, and the impact you observed. Avoid including live secrets or
third-party data in reports. Allow reasonable time for a fix before public
disclosure; coordinated disclosure is appreciated.

## Security model (summary)

- **Auth fails closed.** Mutating routes require `X-API-Key`
  (`DRIFTWATCH_API_KEY`); with no key configured they return 401 unless the
  explicit local-dev opt-out `DRIFTWATCH_AUTH_DISABLED=true` is set.
  Read endpoints (project/recommendation/alert lists) are unauthenticated —
  deploy behind your own gateway if that data is sensitive. Report downloads
  and webhook-config reads/writes require the key.
- **Public-demo simulation (opt-in).** With `DRIFTWATCH_DEMO_SIMULATION=true`
  (enabled on the Render demo), anonymous callers may only run the stream
  simulator — `stream/start`, `simulate`, and stream controls — rate-limited
  per client IP per hour (`DRIFTWATCH_DEMO_SIMULATION_RATE_LIMIT_PER_HOUR`,
  controls get a separate larger bucket), capped at 20,000 rows, and only on
  the seeded demo project (`demo-electricity`). Every other write still
  requires the API key. Rate-limit client IP derivation, in precedence
  order: (1) `DRIFTWATCH_CLIENT_IP_HEADER` when set and carrying a valid IP;
  (2) the rightmost trusted segment of `X-Forwarded-For` via
  `DRIFTWATCH_FORWARDED_TRUSTED_PROXY_COUNT` (default `0` ignores XFF
  entirely, so forged leftmost entries cannot mint a fresh bucket, and
  `modeldriftwatch serve` never trusts forwarded headers locally);
  (3) the direct peer. IPv6 clients are bucketed by /64. If your platform
  sets a dedicated header (`True-Client-IP`, `CF-Connecting-IP`, …), set
  `DRIFTWATCH_CLIENT_IP_HEADER` to its name and it takes precedence over XFF.
  **Warning:** only do this for a header your platform *overwrites or blocks
  on every request* — if clients can send it through unchanged, it is
  forgeable and worse than XFF counting. Cloudflare's `True-Client-IP` is
  only reliable on plans that set it, and `CF-Connecting-IP` only if your
  origin cannot be reached except through Cloudflare. Values that are not
  valid IP addresses are ignored and derivation falls back as above. **If
  the configured header is missing, derivation falls back to the proxy-count
  logic and then the direct peer — on Render that fallback can put every
  visitor in one shared bucket** (see verification below), so treat a
  missing header as an outage of per-client limiting, not a safe default.
- **Verified on the live Render demo (2026-12-13, debug logging on).**
  `X-Forwarded-For` arrived with 5 entries on a request that sent 2 forged
  ones, and the last entry was an internal `10.x` address — so a proxy
  count of 1 keyed every visitor to that one internal IP (larger counts were
  not tested; a single shared bucket). With
  `DRIFTWATCH_CLIENT_IP_HEADER=CF-Connecting-IP` instead, derivation used the
  real client IP (`source=header:CF-Connecting-IP`) and ignored the forged
  XFF; a request that supplied its own `CF-Connecting-IP` got a 403
  (apparently from Render's edge, before reaching the app). The Render demo therefore sets
  `DRIFTWATCH_CLIENT_IP_HEADER=CF-Connecting-IP` and
  `DRIFTWATCH_FORWARDED_TRUSTED_PROXY_COUNT=0` (see `render.yaml`).
- **Verify client-IP derivation on your platform.** Before trusting a proxy
  count on a new deployment: temporarily set `DRIFTWATCH_DEBUG_CLIENT_IP=true`,
  send a demo-simulation request carrying a forged XFF, e.g.
  `curl -H 'X-Forwarded-For: 9.9.9.9, 203.0.113.10' …/simulate`, then read the
  `client_ip_debug` log line (XFF entry count, direct peer, header presence,
  derived IP — logged only, never returned). Confirm the derived entry is the
  one your trusted proxy appended; adjust `DRIFTWATCH_FORWARDED_TRUSTED_PROXY_COUNT`
  (or switch to `DRIFTWATCH_CLIENT_IP_HEADER`) until it matches, then turn
  debug logging off.
- **Model upload is off by default.** Pickle/joblib artifacts are stored but
  never loaded (loading them executes arbitrary code). Model-less mode —
  data carrying its own predictions — is the supported default.
- **Uploads** are capped during transfer and parsing (bytes, rows, columns),
  allowlisted to CSV/Parquet, and stored under server-generated filenames.
- **Webhooks** pass an SSRF guard (https-only by default; resolved IPs must
  be public; no redirects). Signing secrets are env-only
  (`DRIFTWATCH_WEBHOOK_SIGNING_SECRET`) and never stored per-project.
- **No secrets in this repository.** Keys/tokens belong in environment
  variables or your platform's secret store only.
