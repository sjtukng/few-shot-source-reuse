"""Audit repeated-view eligibility of the original medical query cohorts."""
import json
import sys
from collections import Counter
from pathlib import Path


def summarize(manifest, pools):
    out = {}
    for domain, panel in manifest.items():
        if domain not in pools:
            continue
        counts, eligibility = {}, []
        for label, records in zip(panel["classes"], panel["query"]):
            per_origin = pools[domain][label]
            qualified = []
            for record in records:
                name, _, origin = record
                assert name in {row[0] for row in per_origin[origin]}, (domain, label, name)
                qualified.append(len(per_origin[origin]) >= 2)
            counts[label] = {"eligible": sum(qualified), "total": len(records)}
            eligibility.extend(qualified)
        assert len(eligibility) == 240
        out[domain] = {"by_class": counts, "eligible": sum(eligibility), "total": len(eligibility),
                       "query_mask": eligibility}
    return out


if __name__ == "__main__":
    import hashlib

    from inventory import chest, derm

    root = Path(sys.argv[1]).resolve()
    manifest = root / "test.json"
    pools = {"chest": chest(), "derm": derm(root / "ham_grouping.csv")}
    results = summarize(json.loads(manifest.read_text()), pools)
    print({domain: Counter(row["query_mask"]) for domain, row in results.items()})
    report = {"manifest_sha": hashlib.sha256(manifest.read_bytes()).hexdigest(), "domains": results}
    with Path(sys.argv[2]).open("x") as f:
        json.dump(report, f, indent=2)
