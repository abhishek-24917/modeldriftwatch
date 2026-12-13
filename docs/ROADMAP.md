# Roadmap & known limitations

## Known limitations

- **Single-process stream manager + report scheduler.** Multi-worker deploys
  are detected at startup (loud warning) and stream starts return 503 unless
  `DRIFTWATCH_REQUIRE_SINGLE_WORKER=false`; a shared-store design remains
  future work (mitigated in #8).
- **Peak RAM scales with frame size.** Measured 206–287 MB peak under the
  seeded-demo workload in Docker (measured 2026-12-12; slim image 1.23 GB; see
  `docs/deployment.md`) —
  fits a 512 MB tier for that workload, but very large batches/reports can
  exceed it (#11).
- **Challenger categoricals are capped.** Categorical features are one-hot
  encoded up to 50 distinct values per column; higher-cardinality columns are
  dropped by design (#9).

Fixed limitation history lives in `CHANGELOG.md`, the closed issues #8–#11,
and their PRs (#18–#22).

## Future work

- Shared-store stream registry so live streams work across multiple workers
  (currently guarded to single-worker by default).
  [#53](https://github.com/abhishek-24917/modeldriftwatch/issues/53)
- Extend the Evidently cross-check from KS p-values to PSI/chi-square
  (currently KS-only; PSI/chi-square are this project's own implementations).
  [#55](https://github.com/abhishek-24917/modeldriftwatch/issues/55)
- Dedicated uptime monitor for the free-tier demo (stricter than the
  best-effort GitHub Actions keep-alive cron).
  [#56](https://github.com/abhishek-24917/modeldriftwatch/issues/56)

