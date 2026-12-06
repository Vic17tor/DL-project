"""Pre-register matched-accuracy pairs on VALIDATION only.

Reads outputs/test_results.json (stores both val_acc and test_acc per seed),
selects pairs using ONLY val_acc, writes the fixed list to
outputs/matched_pairs_val.json. eval_test.py then reads this file and reports
test accuracy of the pre-selected arms -- never searching on test.
"""
import json
import os
import statistics
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
PAIR_THRESHOLD = 0.005  # 0.5pp, same as everywhere

rows = json.load(open(os.path.join(BASE, "outputs", "test_results.json"), encoding="utf-8"))["rows"]
val = defaultdict(list)
for r in rows:
    if r["tag"].endswith("_finetune"):
        val[(r["method"], round(r["ratio"], 2))].append(r["val_acc"])


def median(k):
    return statistics.median(val[k]) if k in val else None


pairs = []
for (mu, ru) in sorted(k for k in val if k[0] == "unstructured"):
    for (ms, rs) in sorted(k for k in val if k[0] == "structured"):
        a, b = median((mu, ru)), median((ms, rs))
        if a is None or b is None or abs(a - b) > PAIR_THRESHOLD:
            continue
        pairs.append({"u_method": mu, "u_ratio": ru, "u_val_acc": a,
                      "s_method": ms, "s_ratio": rs, "s_val_acc": b,
                      "delta_pp": 100 * (a - b)})

out = {"pair_threshold": PAIR_THRESHOLD,
       "note": "pairs chosen on validation only; test reported in eval_test.py",
       "pairs": pairs}
path = os.path.join(BASE, "outputs", "matched_pairs_val.json")
json.dump(out, open(path, "w", encoding="utf-8"), indent=2)
print(f"wrote {path}: {len(pairs)} pairs")
for p in pairs:
    print(f"  u-p{int(p['u_ratio'] * 100)} ({p['u_val_acc']:.4f}) vs "
          f"s-p{int(p['s_ratio'] * 100)} ({p['s_val_acc']:.4f})  {p['delta_pp']:+.2f}pp")
