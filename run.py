import argparse
import sys
import traceback

import yaml

from hqlab.config import load_config
from hqlab.runlog import create_run_dir


def main() -> int:
    """Resolve configs and run experiments or record a dry run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    if args.dry_run and args.all:
        print("--all and --dry-run cannot be combined", file=sys.stderr)
        return 3
    if args.dry_run:
        cfg = load_config(args.config, args.overrides, args.variant, args.seed)
        run_dir = create_run_dir(cfg)
        print(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), end="")
        print(f"run_dir: {run_dir}")
        return 0

    try:
        from hqlab.pipeline import PreregistrationError, run_experiment

        if args.all:
            cfg = load_config(args.config, args.overrides)
            variants = cfg.get("variants") or (None,)
            seeds = cfg.get("seeds") or [cfg["seed"]]
            configurations = (
                load_config(args.config, args.overrides, variant, seed)
                for variant in variants for seed in seeds
            )
        else:
            configurations = (load_config(args.config, args.overrides, args.variant, args.seed),)
        for cfg in configurations:
            try:
                summary = run_experiment(cfg, allow_dirty=args.allow_dirty)
            except PreregistrationError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            if summary.get("test_acc") is not None:
                print(
                    f"{summary['run_id']}  test_acc={summary['test_acc']:.4f}  "
                    f"test_loss={summary['test_loss']:.4f}  epochs={summary['epochs_run']}"
                )
            else:
                print(
                    f"{summary['run_id']}  mean_return={summary['mean_return']:.1f}  "
                    f"return_std={summary['return_std']:.1f}  steps={summary.get('steps')}"
                )
            print(f"run_dir: {summary['run_dir']}")
    except Exception:
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
