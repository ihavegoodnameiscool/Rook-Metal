"""Recompute the published replay comparison with the standard library."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load(name):
    data = json.loads((ROOT / name).read_bytes())
    check(data["training"] is False and data["before"] == data["after"], "weights changed")
    return data, {row["mode"]: row for row in data["runs"]}


def precision(run):
    rows = run["errors"]
    check([r[0] for r in rows] == list(range(120)), "batch order")
    check(all(all(map(math.isfinite, r)) and r[4] == 1 for r in rows), "invalid or unpacked batch")
    failed = sum(loss >= .005 or grad >= .03 for _, loss, grad, _, _ in rows)
    moves = run["moves"]
    check(len(moves) == 30 and all(m[0] == 500 for m in moves), "decision sample")
    n, flips, clear, tv = map(sum, zip(*moves, strict=True))
    return (failed, max(r[2] for r in rows), max(r[1] for r in rows), flips, clear, tv / n)


def main():
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = row.split()
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    d, baseline = load("d.json")
    g, timing = load("g.json")
    check(all(d[k] == g[k] for k in ("before", "gpu", "torch", "params")), "different test setup")
    check(len(g["unit"]) == 10 and all(max(f) == 0 for f, b in g["unit"].values()), "unit forward")
    rates = {}
    for mode in ("stock", "original", "metal13"):
        run = timing[mode]
        times = run["times"]
        check(len(times) == 12 and all(math.isfinite(t) and t > 0 for t in times), "bad times")
        rates[mode] = 60000 / sum(times)
        print(f"{mode:10} {rates[mode]:,.0f} pos/s   median {5000/median(times):,.0f}   {run['peak']:.0f} MiB")
        if mode == "stock":
            continue
        source = baseline if mode == "original" else timing
        failed, grad, loss, flips, clear, tv = precision(source[mode])
        print(f"  failures {failed}/120   peak gradient {grad:.3%}   max loss delta {loss:.6f}")
        print(f"  changed {flips}/15000   clear {clear}   mean TV {tv:.6f}")
        check((failed, flips, clear) == ((43, 149, 0) if mode == "original" else (0, 14, 0)), mode)
    print(f"Metal 13 vs stock {rates['metal13']/rates['stock']:.2f}x, vs Metal 12 {rates['metal13']/rates['original']-1:.1%}")


if __name__ == "__main__":
    main()
