"""Write a self-contained Kaggle kernel for a group of experiments.

usage: python kaggle_jobs/build.py baltta --user KAGGLE_USERNAME
       kaggle kernels push -p kaggle_jobs/out/baltta

The kernel embeds the baltta package, so local changes are always included. The
groups are split to stay under Kaggle's 12-hour limit on a T4.
"""
import argparse
import json
import pprint
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

MAIN = "hard_keep0.6_tau0.05"
GREEDY = "greedy_hard_keep0.6_tau0.05"
BASELINES = "tent,sar,read,tcr"
DESIGN = ("soft_keep0.6_tau0.05,hard_keep0.4_tau0.05,hard_keep0.8_tau0.05,hard_keep1.0_tau0.05,"
          "hard_keep0.6_tau0.02,hard_keep0.6_tau0.1,hard_eps0.02,hard_eps0.1")

# seeds default to 42,43,44
GROUPS = {
    # main table
    "baltta": [dict(target=t, kind="baltta", names=MAIN) for t in ("rstp", "cuhk", "icfg")],
    "baselines": [dict(target=t, kind="baselines", names=BASELINES) for t in ("rstp", "cuhk")],
    "baselines-icfg": [dict(target="icfg", kind="baselines", names=BASELINES)],
    "uatta": [dict(target=t, kind="uatta") for t in ("rstp", "cuhk")],
    "uatta-icfg": [dict(target="icfg", kind="uatta")],
    "pab": [dict(target="pab", kind="baltta", names=f"{MAIN},{GREEDY}"),
            dict(target="pab", kind="baselines", names=BASELINES),
            dict(target="pab", kind="uatta")],
    # ablation and design choices
    "ablation": [dict(target="cuhk", kind="baltta", names=f"{GREEDY},{DESIGN}")],
    # gallery images with unequal caption counts
    "imbalance": [dict(target="cuhk", kind="baltta", names=f"{MAIN},{GREEDY},uot0.2", drop=0.5),
                  dict(target="cuhk", kind="baselines", names="tcr", drop=0.5),
                  dict(target="cuhk", kind="uatta", seeds="42", drop=0.5)],
    # greedy labels and hubness on the largest gallery
    "greedy-icfg": [dict(target="icfg", kind="baltta", names=GREEDY), dict(target="icfg", kind="gallery")],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--user", required=True, help="your Kaggle username")
    parser.add_argument("--pab-dataset", help="Kaggle dataset USER/SLUG with PAB's test split (group pab only)")
    args = parser.parse_args()
    jobs = GROUPS[args.group]
    needs_pab = any(job["target"] == "pab" for job in jobs)
    if needs_pab and not args.pab_dataset:
        parser.error("this group needs --pab-dataset (see the README)")

    sources = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8")
               for p in sorted((ROOT / "baltta").rglob("*.py"))}
    script = (HERE / "pipeline.py").read_text(encoding="utf-8")
    for name, value in (("JOBS", jobs), ("SOURCES", sources), ("PAB_DATASET", args.pab_dataset)):
        line = f"{name} = None  # filled in by build.py"
        assert script.count(line) == 1, line
        script = script.replace(line, f"{name} = {pprint.pformat(value, width=110, sort_dicts=False)}")
    compile(script, "run.py", "exec")

    slug = f"baltta-{args.group}" if args.group != "baltta" else "baltta-main"
    metadata = {
        "id": f"{args.user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [args.pab_dataset] if needs_pab else [],
        "competition_sources": [], "kernel_sources": [],
    }
    out = HERE / "out" / args.group
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "run.py", "w", encoding="utf-8", newline="\n") as f:
        f.write(script)
    with open(out / "kernel-metadata.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(metadata, f, indent=1)
    print(f"wrote {out} ({len(jobs)} jobs)")


if __name__ == "__main__":
    main()
