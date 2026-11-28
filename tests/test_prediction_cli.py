import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import yaml


@pytest.mark.parametrize(
    ("with_reference", "use_cli_overrides"),
    [(False, False), (True, False), (False, True)],
)
def test_prediction_automatically_scores_available_labels(
    tmp_path, monkeypatch, capsys, with_reference, use_cli_overrides
):
    entry_path = Path(__file__).resolve().parents[1] / "test.py"
    spec = importlib.util.spec_from_file_location("prediction_entry", entry_path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    patch = tmp_path / "features_keep" / "slide.h5"
    patch.parent.mkdir()
    with h5py.File(patch, "w") as handle:
        handle["features"] = np.ones((2, 768), dtype=np.float32)
        handle["coords"] = np.array([[0, 0], [512, 0]])
        handle["coords"].attrs["patch_size_level0"] = 512
    paths = []
    sources = {"titan": 768, "prism": 1280, "gigapath": 768, "chief": 768}
    for source, dim in sources.items():
        path = tmp_path / f"slide_features_{source}" / "slide.h5"
        path.parent.mkdir()
        with h5py.File(path, "w") as handle:
            handle["features"] = np.ones(dim, dtype=np.float32)
        paths.append(str(path))

    rows = []
    for task, route in [
        ("mcqa", "morphology_clinicopathology"),
        ("regression", "transcriptomic_program"),
        ("survival", "outcome"),
    ]:
        rows.append(
            {
                "id": task,
                "category": f"{task}::example",
                "route_family": route,
                "project": "example",
                "image": [str(patch)],
                "wsi_features": paths,
                "conversations": [
                    {"from": "human", "value": "Question\n<image>"},
                    {"from": "gpt", "value": ""},
                ],
                "regression_targets": None,
                "survival_targets": None,
            }
        )
    if with_reference:
        rows[1]["regression_targets"] = 0.5
    records = tmp_path / "predict.jsonl"
    records.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "output"
    config = {
        "checkpoint": str(tmp_path / "weights"),
        "data": {
            "path": str(records),
            "cache_dir": str(tmp_path / "cache"),
            "test_crop_size": 2,
        },
        "test": {
            "seed": 42,
            "output": str(output),
            "batch_size": 2,
            "workers": 0,
            "max_new_tokens": 4,
        },
    }
    config_path = tmp_path / "test.yaml"
    if use_cli_overrides:
        # Older configs may request FlashAttention, but prediction always uses SDPA.
        config["attention_backend"] = "flash_attention_2"
        config["checkpoint"] = "unused-checkpoint"
        config["data"]["path"] = "unused-data"
        config["test"]["output"] = "unused-output"
    config_path.write_text(yaml.safe_dump(config))

    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(text.encode())

    class Model:
        def __init__(self, model_config, **kwargs):
            assert model_config["attention_backend"] == "sdpa"
            self.llm = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))

        def to(self, device):
            return self

        def eval(self):
            return self

        def predict(self, batch, limit):
            assert all(row["survival_targets"] is None for row in batch["metadata"])
            for row, target in zip(batch["metadata"], batch["regression_targets"]):
                if row["regression_targets"] is None:
                    assert torch.isnan(target)
                else:
                    assert target.item() == row["regression_targets"]
            return [
                {"regression_prediction": 0.5}
                if row["category"].startswith("regression::")
                else {"prediction_text": ""}
                for row in batch["metadata"]
            ]

    monkeypatch.setattr(entry, "setup", lambda seed: torch.device("cpu"))
    monkeypatch.setattr(entry, "PathoVerse", Model)

    def read_model_config(path, backbone):
        assert path == tmp_path / "weights"
        assert backbone == ("/local/Qwen3.5-9B" if use_cli_overrides else None)
        return {
            "wsi_sources": list(sources),
            "attention_backend": "flash_attention_2",
        }

    monkeypatch.setattr(entry, "read_model_config", read_model_config)
    monkeypatch.setattr(entry, "load_model_weights", lambda *args: None)
    monkeypatch.setattr(
        entry.AutoTokenizer, "from_pretrained", lambda *args: Tokenizer()
    )
    args = [str(entry_path), "--config", str(config_path)]
    if use_cli_overrides:
        args.extend(
            [
                "--checkpoint",
                str(tmp_path / "weights"),
                "--backbone",
                "/local/Qwen3.5-9B",
                "--data",
                str(records),
                "--output",
                str(output),
            ]
        )
    monkeypatch.setattr("sys.argv", args)
    output.mkdir()
    for stale in ("predictions.jsonl", "predictions.rank0.jsonl", "metrics.json"):
        (output / stale).write_text("stale")
    entry.main()
    assert "Predicting" in capsys.readouterr().err
    prediction_path = output / "predictions.json"
    predictions = json.loads(prediction_path.read_text())
    assert prediction_path.read_text().startswith("[\n  {\n")
    assert [row["id"] for row in predictions] == [row["id"] for row in rows]
    assert [row["row_index"] for row in predictions] == [0, 1, 2]
    expected_files = {"predictions.json", "resolved_config.json"}
    if with_reference:
        expected_files.add("metrics.json")
        metrics = json.loads((output / "metrics.json").read_text())
        assert metrics["regression::example"]["labeled_count"] == 1
        assert metrics["regression::example"]["rmse"] == 0.0
        assert metrics["mcqa::example"]["labeled_count"] == 0
        assert "accuracy" not in metrics["mcqa::example"]
    assert {p.name for p in output.iterdir()} == expected_files
    resolved = json.loads((output / "resolved_config.json").read_text())
    assert resolved["checkpoint"] == str(tmp_path / "weights")
    assert resolved["data"]["path"] == str(records)
    assert resolved["test"]["output"] == str(output)
    assert resolved["world_size"] == 1
    assert resolved["attention_backend"] == "sdpa"
    if use_cli_overrides:
        assert resolved["backbone"] == "/local/Qwen3.5-9B"


def test_predict_returns_only_task_specific_fields():
    from contextlib import nullcontext

    from pathoverse.model import PathoVerse

    questions = [
        ("mcqa::binary", "<CHOICES>\nA) yes\nB) no"),
        ("mcqa::grade", "<CHOICES>\nA) G1\nB) G2\nC) G3\nD) G4"),
        ("regression::example", "Question"),
        ("survival::example", "Question"),
    ]
    metadata = [
        {"category": category, "conversations": [{"value": question}]}
        for category, question in questions
    ]
    count = len(metadata)
    logits = torch.arange(26).repeat(count, 1).float()
    inputs = {
        "inputs_embeds": torch.zeros(count, 2, 4),
        "attention_mask": torch.ones(count, 2, dtype=torch.bool),
        "labels": torch.zeros(count, 2, dtype=torch.long),
    }
    fake = SimpleNamespace(
        training=False,
        prepare=lambda batch: (inputs, None),
        attention_backend=lambda backend: nullcontext(),
        tokenizer=SimpleNamespace(
            decode=lambda *a, **k: "A) yes",
            encode=lambda letter, **k: [ord(letter) - ord("A")],
            convert_tokens_to_ids=lambda token: 0,
        ),
        llm=SimpleNamespace(
            generate=lambda **k: SimpleNamespace(
                sequences=torch.zeros(count, 1, dtype=torch.long), scores=[logits]
            ),
            config=SimpleNamespace(pad_token_id=0),
            get_input_embeddings=lambda: torch.nn.Embedding(2, 4),
        ),
        language_model=lambda **k: SimpleNamespace(
            last_hidden_state=k["inputs_embeds"]
        ),
        task_ids=[0, 1],
        regression_head=lambda hidden: torch.tensor([[0.5]]),
        survival_head=lambda hidden: torch.zeros(1, 6),
    )
    predictions = PathoVerse.predict(fake, {"metadata": metadata})
    assert predictions[0] == {
        "prediction_text": "A) yes",
        "mcqa_choice_logits": {"A": 0.0, "B": 1.0},
    }
    assert list(predictions[1]["mcqa_choice_logits"]) == ["A", "B", "C", "D"]
    assert predictions[2] == {"regression_prediction": 0.5}
    assert set(predictions[3]) == {"survival_prediction"}


def test_collect_predictions_removes_distributed_shards(tmp_path, monkeypatch):
    entry_path = Path(__file__).resolve().parents[1] / "test.py"
    spec = importlib.util.spec_from_file_location("prediction_entry", entry_path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    shared = []

    def broadcast(value, src):
        assert src == 0
        shared.extend(value)

    def barrier():
        directory = Path(shared[0])
        assert (directory / "0.jsonl").is_file()
        (directory / "1.jsonl").write_text('{"row_index": 1}\n')

    monkeypatch.setattr(entry.torch.distributed, "broadcast_object_list", broadcast)
    monkeypatch.setattr(entry, "barrier", barrier)
    rows = entry.collect_predictions(
        iter([{"row_index": 0}, {"row_index": 2}]), tmp_path, 0, 2
    )
    assert sorted(r["row_index"] for r in rows) == [0, 1, 2]
    assert not list(tmp_path.iterdir())


def test_prediction_progress_counts_real_rows_only(monkeypatch, capsys):
    entry_path = Path(__file__).resolve().parents[1] / "test.py"
    spec = importlib.util.spec_from_file_location("prediction_entry", entry_path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    batch = {
        "metadata": [{"id": "real"}, {"id": "padding"}],
        "row_indices": [2, 0],
    }
    model = SimpleNamespace(predict=lambda batch, limit: [{}, {}])
    monkeypatch.setattr(entry, "get_dist_info", lambda: (0, 2))
    records = list(entry.predict_rows(model, [batch], "cpu", 2, real_count=1))
    assert records == [{"id": "real", "row_index": 2}]
    assert "Predicting (rank 0)" in capsys.readouterr().err
    monkeypatch.setattr(entry, "get_dist_info", lambda: (1, 2))
    assert list(entry.predict_rows(model, [batch], "cpu", 2, real_count=1)) == records
    assert capsys.readouterr().err == ""


def test_compact_output_preserves_model_precision_and_input_labels():
    entry_path = Path(__file__).resolve().parents[1] / "test.py"
    spec = importlib.util.spec_from_file_location("prediction_entry", entry_path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    score = float(np.float32(0.024705976247787476))
    risk = float(np.float32(0.9732712507247925))
    target = 0.62870997190475462
    row = {
        "regression_targets": [target],
        "regression_prediction": score,
        "survival_prediction": {"risk_score": risk, "hazards": [score]},
        "mcqa_choice_logits": {"A": 24.125, "B": 24.0},
    }
    compact = entry.compact_prediction(row)
    assert compact["regression_targets"] == row["regression_targets"]
    assert compact["regression_prediction"] == 0.024705976
    assert np.float32(compact["regression_prediction"]) == np.float32(score)
    assert np.float32(compact["survival_prediction"]["risk_score"]) == np.float32(risk)
    assert compact["mcqa_choice_logits"] == row["mcqa_choice_logits"]
    assert row["regression_prediction"] == score
    assert entry.compact_metrics(
        {"group": {"count": 5, "value": 0.6653846153846154, "c_index": None}}
    ) == {"group": {"count": 5, "value": 0.665385, "c_index": None}}
