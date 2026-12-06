"""Paired complete-content metrics, requiring explicit main review for a final claim."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

def paired_statistics(records, draws=10000):
    """Records are (family, baseline_success, candidate_success)."""
    if not records:
        raise ValueError("No paired records")
    families = defaultdict(list)
    for family, base, candidate in records:
        families[family].append(int(candidate)-int(base))
    n = len(records)
    gains = sum(not b and c for _, b, c in records)
    regressions = sum(b and not c for _, b, c in records)
    changed = gains+regressions
    p = min(1., 2*sum(math.comb(changed, j) for j in range(min(gains, regressions)+1))/2**changed) if changed else 1.
    groups = list(families.values())
    rng = random.Random(20261207)
    estimates = []
    for _ in range(draws):
        selected = [groups[rng.randrange(len(groups))] for _ in groups]
        estimates.append(sum(sum(g) for g in selected)/sum(len(g) for g in selected)*100)
    estimates.sort()
    return dict(items=n, families=len(groups), baseline_successes=sum(b for _,b,_ in records),
        candidate_successes=sum(c for _,_,c in records),
        baseline_percent=100*sum(b for _,b,_ in records)/n,
        candidate_percent=100*sum(c for _,_,c in records)/n,
        delta_percentage_points=100*(gains-regressions)/n, gains=gains, regressions=regressions,
        mcnemar_exact_two_sided_p=p, family_bootstrap_95_interval_pp=[
            estimates[int(.025*(draws-1))], estimates[int(.975*(draws-1))]],
        family_bootstrap_draws=draws, family_bootstrap_seed=20261207)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--reviews", required=True, type=Path)
    p.add_argument("--adjudication", type=Path)
    p.add_argument("--baseline", default="method_0")
    p.add_argument("--candidate", default="method_1")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--final", action="store_true")
    args = p.parse_args()
    rows = [json.loads(x) for x in args.data.read_text(encoding="utf-8").splitlines() if x.strip()]
    if args.baseline == args.candidate:
        p.error("Baseline and candidate must differ")
    review_plan = json.loads((args.reviews/"plan.json").read_text(encoding="utf-8"))
    data_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if review_plan["data_sha256"] != data_hash:
        raise ValueError("Review data identity mismatch")
    if any(m not in review_plan["methods"] for m in (args.baseline,args.candidate)):
        p.error("Unknown method")
    manual = json.loads(args.adjudication.read_text(encoding="utf-8")) if args.adjudication else None
    if manual is not None and manual["data_sha256"] != data_hash:
        raise ValueError("Adjudication data identity mismatch")
    adjudication = manual["items"] if manual is not None else {}
    results = {}
    for file in args.reviews.glob("item_*.json"):
        r = json.loads(file.read_text(encoding="utf-8"))
        if r["id"] in results:
            raise ValueError("Duplicate reviewed ID")
        methods = {}
        for ev in r.get("review", {}).get("evaluations", []):
            name = r["slot_mapping"][ev["slot"]]
            ev = dict(ev)
            manual = adjudication.get(r["id"], {}).get(name, {})
            ev.update(manual)
            mechanical = r.get("mechanical_failures", {}).get(ev["slot"])
            if mechanical:
                ev["complete_success"] = False
                ev["mechanical_failure"] = mechanical
            if ev.get("complete_success") and (ev.get("material_errors") or not all(x["covered"] for x in ev["point_coverage"])):
                raise ValueError("Success conflicts with point coverage or errors")
            methods[name] = ev
        results[r["id"]] = methods
    records, breakdown, pending = [], defaultdict(list), []
    service_failures = Counter()
    covered, total_points, false_refusals = Counter(), Counter(), Counter()
    for row in rows:
        pair = []
        for method in (args.baseline, args.candidate):
            ev = results.get(row["id"], {}).get(method)
            if ev is None:
                # Unreviewed is not quietly removed from the denominator.
                pending.append([row["id"], method, "missing_review"])
                pair.append(False)
                continue
            if not ev.get("reviewed"):
                pending.append([row["id"], method, "main_review_pending"])
            if (ev.get("uncertain") or ev.get("label_concern")) and not ev.get("concern_resolved"):
                pending.append([row["id"], method, "unresolved_content_or_label_concern"])
            pair.append(ev["complete_success"])
            service_failures[method] += bool(ev.get("mechanical_failure"))
            false_refusals[method] += bool(ev.get("false_refusal"))
            coverage = ev["point_coverage"]
            covered[method] += sum(x["covered"] for x in coverage)
            total_points[method] += len(coverage)
        record = (row["primary_source_family"], *pair)
        records.append(record)
        breakdown[row["kind"]].append(record)
    if args.final and pending:
        raise ValueError(f"Final claim refused: {len(pending)} main judgments pending")
    result = dict(status="main_adjudicated" if not pending else "provisional_not_final",
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        adjudication_sha256=hashlib.sha256(args.adjudication.read_bytes()).hexdigest() if args.adjudication else None,
        paired=paired_statistics(records), by_kind={k:paired_statistics(v) for k,v in breakdown.items()},
        service_failures=dict(service_failures), false_refusals=dict(false_refusals),
        necessary_point_coverage={m:dict(covered=covered[m], total=total_points[m],
            fraction=covered[m]/total_points[m] if total_points[m] else None) for m in (args.baseline,args.candidate)},
        main_review_pending=pending, independent_human_gold=False,
        target_met=not pending and paired_statistics(records)["delta_percentage_points"] >= 10)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(status=result["status"], paired=result["paired"], target_met=result["target_met"])))

if __name__ == "__main__":
    main()
