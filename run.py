import argparse
import sys

import yaml

from hqlab.config import load_config
from hqlab.runlog import create_run_dir


def main() -> int:
    """Resolve a config and record it when running in dry-run mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all or not args.dry_run:
        print("training pipeline not implemented yet (unit B)", file=sys.stderr)
        return 3

    cfg = load_config(args.config, args.overrides, args.variant, args.seed)
    run_dir = create_run_dir(cfg)
    print(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), end="")
    print(f"run_dir: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
