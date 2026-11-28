"""Verify training and predictions from the minimal example."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/minimal")
    args = parser.parse_args()
    root = Path(args.output)
    logs = [json.loads(x) for x in (root / "train/train.jsonl").read_text().splitlines()]
    assert [x["step"] for x in logs] == [1, 2], "Expected two optimizer steps"
    for record in logs:
        assert all(math.isfinite(x) for x in record.values() if isinstance(x, (int, float)))
        assert record["grad_norm"] > 0, "Expected nonzero gradients"
    paths = [root / f"train/step_{step:08d}/model/model.safetensors" for step in [1, 2]]
    before, after = [load_file(path) for path in paths]
    assert before.keys() == after.keys()
    assert all(torch.isfinite(value).all() for value in after.values())
    changed = [name for name in after if not torch.equal(before[name], after[name])]
    for prefix in ["patch_resampler.", "wsi_projector.", "regression_head.", "survival_head."]:
        assert any(name.startswith(prefix) for name in changed), f"No update in {prefix}"
    assert any(name.startswith("routed_lora.family.") for name in changed)
    expected = json.loads((root / "test.json").read_text())
    predictions = json.loads((root / "test/predictions.json").read_text())
    assert [x["id"] for x in predictions] == [x["id"] for x in expected]
    assert len({x["route_family"] for x in predictions}) == 6
    counts = Counter(x["category"].split("::")[0] for x in predictions)
    assert dict(counts) == dict(mcqa=4, regression=6, survival=2)
    for row in predictions:
        if row["regression_targets"] is not None:
            assert math.isfinite(row["regression_prediction"])
        if row["survival_targets"] is not None:
            result = row["survival_prediction"]
            assert all(math.isfinite(x) for x in result["hazards"])
            assert len(result["hazards"]) == 6
    assert (root / "test/metrics.json").is_file()
    world = json.loads((root / "train/resolved_config.json").read_text())["world_size"]
    report = dict(world_size=world, optimizer_steps=2, changed_tensors=len(changed), test_records=len(predictions),
                  task_counts=dict(counts), route_families=6, all_saved_weights_finite=True,
                  peak_training_memory_gb=max(x["peak_memory_gb"] for x in logs))
    (root / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
