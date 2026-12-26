# Rook Metal 12 on the 8 GB RTX 5060 Ti

**Qualified for optional staging.** The candidate won 11 of 12 paired time windows. The two test orders changed throughput by +1.50% and +3.21%. The 95% paired resampling range was +1.52% to +3.15%. All variants passed the numerical checks.

[Interactive dashboard](dashboard.html) · [Matched decision](decision.json)

The candidate used square12, vote12, affinity12, ledger12. Pooled throughput reached **2.301× stock** and changed by **+2.35%** against Metal 10. The 2.5× threshold for this run was 4,822 positions/s. Reaching it would require a further 8.6% throughput increase, equivalent to saving 9.0 ms per batch of 500. Peak allocated memory changed by -102.4 MiB against Metal 10.

| Backend | First pos/s | Last pos/s | Pooled pos/s | Speedup | Peak MiB | Max loss gap | Max gradient error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock | 1,784 | 2,099 | 1,929 | 1.000× | 1,854.1 | 0.000000 | 0.000% |
| Metal 10 | 4,310 | 4,363 | 4,337 | 2.248× | 2,845.4 | 0.001735 | 2.630% |
| Metal 12 | 4,409 | 4,468 | 4,438 | 2.301× | 2,743.0 | 0.001892 | 2.637% |

## Run order

* previous averaged 4,354 positions/s.
* new averaged 4,420 positions/s.
* stock averaged 1,929 positions/s.
* new2 averaged 4,457 positions/s.
* previous2 averaged 4,319 positions/s.

## Legal move agreement

| Comparison | Changes / 8000 | Changes with margin > 0.1 | Mean total variation |
|---|---:|---:|---:|
| new vs stock | 66 | 0 | 0.004424 |
| previous vs stock | 66 | 0 | 0.004418 |
| new vs previous | 2 | 0 | 0.000172 |
| new2 vs new | 1 | 0 | 0.000161 |
| previous2 vs previous | 6 | 0 | 0.000174 |
| new2 vs previous2 | 5 | 0 | 0.000184 |

## Exploratory screens

| Test | Variant | Positions/s | Max loss gap | Max gradient error |
|---|---|---:|---:|---:|
| 2 | previous | 4,273 | 0.000000 | 0.000% |
| 2 | square | 4,339 | 0.000319 | 0.563% |
| 2 | vote | 4,299 | 0.000267 | 0.554% |
| 2 | square_vote | 4,372 | 0.000294 | 0.493% |
| 2 | reference | 4,331 | 0.000354 | 0.500% |
| 3 | previous | 4,276 | 0.000000 | 0.000% |
| 3 | affinity | 4,328 | 0.000340 | 0.481% |
| 3 | affinity_square | 4,381 | 0.000251 | 0.544% |
| 3 | affinity_square_vote | 4,418 | 0.000334 | 0.532% |
| 3 | reference | 4,310 | 0.000340 | 0.506% |
| 5 | previous | 4,291 | 0.000000 | 0.000% |
| 5 | affinity_square_vote | 4,377 | 0.000442 | 0.510% |
| 5 | ledger_affinity_square_vote | 4,425 | 0.000297 | 0.546% |
| 5 | reference | 4,355 | 0.000390 | 0.492% |

[GPU profile](PROFILE.md) · [Methods and limitations](METHODS.md) · [First screen](result2.json) · [Second screen](result3.json) · [Third screen](result5.json) · [Final receipt](result6.json)
