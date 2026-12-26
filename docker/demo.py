"""Default demo: GeoSCD on 60 random PASLCD pairs (20 per stride, seed 0).

Prints the F1 of the three PASLCD columns of Table II for this small sample and
[demo] RESULT: PASS if their mean is within 0.10 (about 2.5 standard errors) of
the 0.318 that the paper reports for the complete split.
Full columns: docker/run_table.py and docker/evaluate.py.
"""
import os
import subprocess  # nosec B404 - only runs this folder's own script
import sys

import evaluate
import run_table

DATA = os.environ.get("GEOSCD_DATA", "/data")
RESULTS = os.environ.get("GEOSCD_RESULTS", "/results/demo")
PAIRS = 20
TOLERANCE = 0.10


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    for setting in run_table.SETTINGS["paslcd"]:
        subprocess.run(  # nosec B603
            [sys.executable, os.path.join(here, "run_table.py"), "--dataset", "paslcd", "--setting", setting,
             "--subset", str(PAIRS), "--data", DATA, "--results", RESULTS, "--figures"], check=True)
    root = os.path.join(DATA, run_table.FOLDERS["paslcd"])
    theirs = evaluate.released("paslcd", root, RESULTS)
    missing = 0
    for setting in run_table.SETTINGS["paslcd"]:
        ours = evaluate.column("paslcd", setting, root, RESULTS, PAIRS)
        missing += ours["missing_mask"] + ours["missing_gt"]
        print(f"[demo] PASLCD {setting:8s} F1 {theirs[setting][0]:.4f} (independent {ours['f1']:.4f}, "
              f"SE {ours['se']:.3f}, {ours['n']} pairs); paper, all pairs: "
              f"{evaluate.PAPER['paslcd'][setting]:.3f}")
    f1, paper = theirs["average"][0], evaluate.PAPER["paslcd"]["average"]
    passed = missing == 0 and abs(f1 - paper) <= TOLERANCE
    print(f"[demo] mean F1 {f1:.4f}, paper {paper:.3f}, tolerance {TOLERANCE:.2f}, missing {missing}")
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
