"""Check local Lambda0 weights and architecture using only checkpoint headers."""
import argparse
import json

from lambda0.models.afil_checkpoint import inspect_base_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    print(json.dumps(inspect_base_checkpoint(args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
