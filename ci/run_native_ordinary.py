"""Execute exactly the approved ordinary native cases, never excluded or unknown tests."""
import json
import pathlib
import re
import subprocess
import sys

manifest = json.loads(pathlib.Path(__file__).with_name("native_test_manifest.json").read_text())
ordinary = manifest["ordinary"]
excluded = manifest["excluded"]
assert manifest["schema"] == 1 and len(ordinary) == 75 and len(excluded) == 16
assert len(set(ordinary + excluded)) == 91
if sys.argv[2:] == ["--restricted"]:
    ordinary = ordinary + [
        "restricted::scope_tests::transaction",
        "restricted::restore_transaction",
        "restricted::validation_chronology",
        "restricted::decode::schema_limits",
        "restricted::decode::cumulative_limits",
        "restricted::evidence::integer_bounds",
        "tree::newton_before_entropy",
        "tree::entropy_order_controls",
        "restricted::train::isolated_positive_below_child_minimum",
        "restricted::train::historical_prefix_replay",
        "restricted::train::histogram_and_dispatch",
        "restricted::train::full_row_rejection",
        "restricted::guard::armijo",
        "restricted::guard::exact_mean_extremes",
        "restricted::guard::quadratic",
        "restricted::scope_tests::unit_and_capacity",
    ]
exe = str(pathlib.Path(sys.argv[1]).resolve(strict=True))
listing = subprocess.run([exe, "--list"], check=True, text=True, capture_output=True, timeout=60)
discovered = [line[:-6] for line in listing.stdout.splitlines() if line.endswith(": test")]
assert len(discovered) == len(set(discovered)), "duplicate discovered tests"
assert set(discovered) == set(ordinary + excluded), "native test inventory drift; review before execution"
failed = []
for name in ordinary:
    try:
        proc = subprocess.run([exe, name, "--exact", "--test-threads=1"], text=True,
                              capture_output=True, timeout=180)
        print(proc.stdout, proc.stderr, flush=True)
        if proc.returncode or not re.search(r"test result: ok\. 1 passed; 0 failed; 0 ignored;", proc.stdout):
            failed.append(name)
    except subprocess.TimeoutExpired:
        print(f"Timed out: {name}", flush=True)
        failed.append(name)
print(f"{len(ordinary)-len(failed)}/{len(ordinary)} ordinary passed; {len(excluded)} excluded, not executed")
if failed:
    raise SystemExit(f"Failed ordinary tests: {failed}")
