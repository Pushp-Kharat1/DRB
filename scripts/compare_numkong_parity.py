#!/usr/bin/env python3
"""Compare separately-built SimSIMD/NumKong fixtures without hiding flips."""
import json
import math
from pathlib import Path
import sys

variants = ("baseline", "patch", "numkong")
profiles = ("native", "ivybridge")
problems = []
summary = {}

def report(path, marker):
    matches = [line.split(marker, 1)[1].strip() for line in path.read_text().splitlines() if marker in line]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one {marker}, got {len(matches)}")
    return json.loads(matches[0])

def keyed(items):
    return {x["name"]: x for x in items}

def close(a, b, ref):
    if a is None or b is None or isinstance(a, str) or isinstance(b, str):
        return a == b
    reference_scale = abs(ref) if isinstance(ref, (int, float)) else max(abs(a), abs(b))
    return abs(a-b) <= 5e-6 * reference_scale + 1e-35

for profile in profiles:
    try:
        reports = {v: report(Path(f"all-reports/parity-{v}/{profile}-distance.txt"), "DRB_PARITY_JSON ") for v in variants}
    except Exception as e:
        problems.append(f"{profile}: incomplete distance reports: {e}")
        continue
    baseline = reports["baseline"]
    summary[profile] = {"cpu": {v: reports[v]["cpu"] for v in variants},
                        "backend": {v: reports[v]["backend"] for v in variants},
                        "comparisons": {}}
    for v, rr in reports.items():
        if rr["failures"]:
            problems.extend(f"{profile}/{v}: {x}" for x in rr["failures"])
    a_dist, a_assign = keyed(baseline["distances"]), keyed(baseline["assignments"])
    for v in variants[1:]:
        rr = reports[v]
        b_dist, b_assign = keyed(rr["distances"]), keyed(rr["assignments"])
        if a_dist.keys() != b_dist.keys() or a_assign.keys() != b_assign.keys():
            problems.append(f"{profile}/{v}: fixture-name mismatch")
            continue
        ordinary = []
        diagnostics = []
        flips = []
        scalar_disagreements = []
        max_rel = 0.0
        for name, a in a_dist.items():
            b = b_dist[name]
            if a["reference"] != b["reference"]:
                problems.append(f"{profile}/{v}/{name}: different scalar reference")
            if isinstance(a["measured"], (int, float)) and isinstance(b["measured"], (int, float)) and isinstance(a["reference"], (int,float)) and a["reference"] != 0:
                if not a["diagnostic"]:
                    max_rel = max(max_rel, abs(a["measured"]-b["measured"])/abs(a["reference"]))
            if a["diagnostic"]:
                if a["measured"] != b["measured"]:
                    diagnostics.append({"name":name,"baseline":a["measured"],v:b["measured"],"reference":a["reference"],"within_pair_tolerance":close(a["measured"],b["measured"],a["reference"])})
                    if not close(a["measured"],b["measured"],a["reference"]):
                        problems.append(f"{profile}/{v}/{name}: stress behavior changed")
            elif not close(a["measured"],b["measured"],a["reference"]):
                ordinary.append({"name":name,"baseline":a["measured"],v:b["measured"],"reference":a["reference"]})
        for name, a in a_assign.items():
            b = b_assign[name]
            if a["measured"] != b["measured"]:
                flips.append({"name":name,"baseline":a["measured"],v:b["measured"],"reference":a["reference"],"baseline_distances":a["distances"],"candidate_distances":b["distances"]})
            if a["measured"] != a["reference"] or b["measured"] != b["reference"]:
                scalar_disagreements.append({"name":name,"baseline":a["measured"],v:b["measured"],"reference":a["reference"]})
        if ordinary:
            problems.append(f"{profile}/{v}: {len(ordinary)} ordinary distance tolerance failures")
        if flips:
            problems.append(f"{profile}/{v}: {len(flips)} assignment flips (including near ties)")
        summary[profile]["comparisons"][v] = {
            "ordinary_distance_failures": ordinary,
            "diagnostic_distance_changes": diagnostics,
            "assignment_flips": flips,
            "scalar_assignment_disagreements": scalar_disagreements,
            "max_ordinary_pair_relative_error": max_rel,
            "distance_cases": len(a_dist),
            "assignment_cases": len(a_assign)
        }

# Native end-to-end includes real public training/observe/retrain smoke, and
# separately seeded specialists with strict probability parity on held-out rows.
try:
    e2e = {v: report(Path(f"all-reports/parity-{v}/native-e2e.txt"), "DRB_E2E_JSON ") for v in variants}
    summary["native_e2e"] = {}
    for v in variants[1:]:
        a,b=e2e["baseline"],e2e[v]
        route_diffs = [k for k in ("train_routes","before_routes","after_routes") if a[k]!=b[k]]
        max_errors = {}
        for k in ("seeded_before_probabilities","seeded_after_probabilities"):
            if len(a[k]) != len(b[k]):
                problems.append(f"{v}: different seeded prediction lengths")
                continue
            delta=max(abs(x-y) for x,y in zip(a[k],b[k]))
            max_errors[k]=delta
            if delta > 1e-8:
                problems.append(f"{v}: seeded prediction difference {delta:.3g} in {k}")
        if route_diffs:
            problems.append(f"{v}: route differences on {route_diffs}")
        summary["native_e2e"][v]={"route_differences": route_diffs,
            "seeded_max_abs_probability_diff":max_errors,
            "public_baseline_before_accuracy":a["public_before_accuracy"],
            "public_baseline_after_accuracy":a["public_after_accuracy"],
            "public_candidate_before_accuracy":b["public_before_accuracy"],
            "public_candidate_after_accuracy":b["public_after_accuracy"],
            "public_baseline_drift_partitions":a["observed_drift_partitions"],
            "public_candidate_drift_partitions":b["observed_drift_partitions"],
            "public_specialist_training_seeded": False}
except Exception as e:
    problems.append(f"incomplete e2e reports: {e}")
summary["blocking_differences"] = problems
Path("parity-comparison.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
if problems:
    print("Blocking parity differences:", *problems, sep="\n")
    sys.exit(1)
