"""Export the scalars of a TensorBoard run to JSON: {tag: [[step, wall_time, value], ...]}.

Needs only the ``tensorboard`` package, not Isaac Sim, so it also runs on a laptop with a copied events file.

    python scripts/tools/export_tb_scalars.py logs/skrl/<experiment>/<run> scalars.json
    python scripts/tools/export_tb_scalars.py logs/skrl/<experiment>/<run> scalars.json --tags "Reward / Total reward (mean)"
"""

import argparse
import json

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser(description="Export the scalars of a TensorBoard run to JSON.")
parser.add_argument("run_dir", help="Directory holding the events.out.tfevents.* file(s).")
parser.add_argument("out", help="JSON file to write.")
parser.add_argument("--tags", nargs="*", default=None, help="Only these tags (default: all).")
args = parser.parse_args()

accumulator = EventAccumulator(args.run_dir, size_guidance={"scalars": 0})  # 0 keeps every point
accumulator.Reload()
tags = args.tags or accumulator.Tags()["scalars"]
scalars = {tag: [[e.step, e.wall_time, e.value] for e in accumulator.Scalars(tag)] for tag in tags}
with open(args.out, "w") as file:
    json.dump(scalars, file)
for tag, points in scalars.items():
    print(f"{tag}: {len(points)} points, last step {points[-1][0] if points else '-'}")
