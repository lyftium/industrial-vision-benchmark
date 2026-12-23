"""Validate the published aggregate data without installing torch."""

import json
from pathlib import Path
from statistics import median, quantiles

report = json.loads(Path("results.json").read_text())
assert report["unique"] == 2624
assert sum(map(sum, report["splits"].values())) + report["excluded"] == report["unique"]
negative, positive = report["splits"]["test"]
assert (negative, positive) == (920, 402)
assert set(report["runs"]) == {"96", "224"}
print(report["splits"])
for size, run in report["runs"].items():
    curve = run["curve"]
    assert len(curve) == 101 and curve[0] == [positive, negative]
    assert all(
        a >= b >= 0 for old, new in zip(curve, curve[1:]) for a, b in zip(old, new)
    )
    assert run["validation_counts"][0] >= 0.9 * report["splits"]["validation"][1]
    assert 0 <= run["ap"] <= 1
    tp, fp = curve[run["cutoff_pct"]]
    times = run["encoder_ms"]
    assert len(times) == 200 and min(times) > 0
    print(
        size,
        run["cutoff_pct"],
        run["validation_counts"],
        tp,
        positive - tp,
        fp,
        f"recall {tp/positive:.1%} precision {tp/(tp+fp):.1%} AP {run['ap']}",
        median(times),
        quantiles(times, n=100, method="inclusive")[94],
    )
