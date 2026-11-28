"""Create a deterministic subset covering every route and task."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--per-group", type=int, default=2)
    args = parser.parse_args()
    rows = json.loads(Path(args.source).read_text())
    groups = defaultdict(list)
    for row in rows:
        task = row["category"].split("::")[0]
        key = (row["route_family"], task)
        if task == "survival":
            key += (int(row["survival_targets"]["event"]),)
        if len(groups[key]) < args.per_group:
            groups[key].append(row)
    selected = [r for key in sorted(groups) for r in groups[key]]
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n")
    print(
        f"{len(selected)} rows; groups: "
        + str({str(k): len(v) for k, v in groups.items()})
    )


if __name__ == "__main__":
    main()
