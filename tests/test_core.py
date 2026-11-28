import copy

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from pathoverse.checkpoint import delta_state, load_delta
from pathoverse.data import encode_sample, load_patch
from pathoverse.heads import logistic_hazard_loss
from pathoverse.inputs import IGNORE, IMAGE, compose
from pathoverse.metrics import evaluate
from pathoverse.routed_lora import ROUTE_FAMILIES, RoutedLoRALinear


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


def row(task="regression"):
    return {
        "id": "sample",
        "category": task + "::example",
        "route_family": ROUTE_FAMILIES[0],
        "conversations": [
            {"from": "human", "value": "Question?\n<image>"},
            {"from": "gpt", "value": "<REG>"},
        ],
    }


def test_eval_never_reads_answer():
    original = row()
    modified = copy.deepcopy(original)
    modified["conversations"][1]["value"] = "LEAKED ANSWER"
    assert encode_sample(original, Tokenizer(), False, 10000) == encode_sample(
        modified, Tokenizer(), False, 10000
    )
    train = encode_sample(original, Tokenizer(), True, 10000)
    test = encode_sample(original, Tokenizer(), False, 10000)
    assert train["input_ids"][: len(test["input_ids"])] == test["input_ids"]
    assert all(x == IGNORE for x in test["labels"])
    assert train["context_ids"] == test["context_ids"]


def test_routed_batch_matches_independent_rows_and_gradients():
    torch.manual_seed(7)
    layer = RoutedLoRALinear(nn.Linear(4, 3), 2, 2, 0, ROUTE_FAMILIES, 2, 2)
    for name, p in layer.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(p)
    x = torch.randn(3, 2, 4)
    route = torch.tensor([0, 3, 0])
    layer.set_route_family(route)
    mixed = layer(x)
    independent = []
    for i in range(3):
        layer.set_route_family(route[i : i + 1])
        independent.append(layer(x[i : i + 1]))
    torch.testing.assert_close(mixed, torch.cat(independent))
    mixed.sum().backward()
    assert layer.base_linear.weight.grad is None
    assert layer.family_lora[ROUTE_FAMILIES[1]].lora_A.weight.grad is None
    assert layer.family_lora[ROUTE_FAMILIES[0]].lora_A.weight.grad.abs().sum() > 0


def test_discrete_loss_ignores_censored_intervals():
    logits = torch.tensor([[0.3, -0.2, 2.0]], requires_grad=True)
    loss = logistic_hazard_loss(
        logits, torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([[1.0, 1.0, 0.0]])
    )
    loss.backward()
    assert logits.grad[0, 2] == 0
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[:, :2], torch.tensor([[0.0, 1.0]])
    )
    torch.testing.assert_close(loss, expected)


def test_crop_is_deterministic_and_center_fallback_preserves_real_patch(tmp_path):
    path = tmp_path / "patch.h5"
    with h5py.File(path, "w") as f:
        f["features"] = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        f["coords"] = np.array([[0, 0], [51200, 51200]], dtype=np.int64)
    grid = load_patch(path, False, {"test_crop_size": 4}, torch.Generator())
    assert grid.abs().sum() > 0
    cfg = {"max_crop_cells": 16}
    first = load_patch(path, True, cfg, torch.Generator().manual_seed(42))
    second = load_patch(path, True, cfg, torch.Generator().manual_seed(42))
    torch.testing.assert_close(first, second)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 4)
        self.output = nn.Linear(4, 32, bias=False)

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.output


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.llm = TinyBackbone()
        self.patch_resampler = nn.Linear(4, 4)
        self.patch_resampler.requires_grad_(False)
        self.task_ids = [30, 31]


def test_checkpoint_keeps_frozen_custom_weights_and_rejects_missing():
    source, target = TinyModel(), TinyModel()
    state = delta_state(source)
    assert "patch_resampler.weight" in state
    assert not any("embedding.weight" in k for k in state)
    load_delta(target, state)
    torch.testing.assert_close(
        target.patch_resampler.weight, source.patch_resampler.weight
    )
    torch.testing.assert_close(
        target.llm.embedding.weight[30:], source.llm.embedding.weight[30:]
    )
    del state["patch_resampler.weight"]
    with pytest.raises(ValueError, match="missing"):
        load_delta(target, state)


def test_compose_masks_visual_tokens_and_left_pads():
    llm = TinyBackbone()
    batch = {
        "input_ids": torch.tensor([[1, IMAGE, 3, 4], [5, IMAGE, 6, 0]]),
        "labels": torch.tensor([[IGNORE, IGNORE, 3, 4], [IGNORE, IGNORE, 6, IGNORE]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool),
        "image_batch_indices": torch.tensor([0, 1]),
    }
    patch = torch.randn(2, 2, 4, requires_grad=True)
    result = compose(llm, batch, patch, None, [True, True], [False, False], [7, 8])
    assert result["attention_mask"][1, 0] == 0
    assert result["labels"][0].tolist() == [IGNORE] * 5 + [3, 4]
    assert result["position_ids"].shape == (4, 2, 7)
    result["inputs_embeds"].sum().backward()
    assert patch.grad.abs().sum() > 0


def test_invalid_mcqa_is_counted_as_wrong():
    rows = []
    for answer, prediction in [("A) yes", "A"), ("B) no", "unparseable")]:
        r = row("mcqa")
        r["conversations"][0]["value"] = "Question\n<CHOICES>\nA) yes\nB) no"
        r["conversations"][1]["value"] = answer
        r["prediction_text"] = prediction
        rows.append(r)
    metrics = evaluate(rows)
    assert metrics["mcqa::example"]["accuracy"] == 0.5
    assert metrics["mcqa::example"]["invalid_predictions"] == 1


def test_sampler_cache_and_epoch_replay(tmp_path):
    from pathoverse.sampler import EffectiveBalancedSampler

    class Data:
        text_cache_key = "fixture-v1"
        rows = []

        def __len__(self):
            return len(self.rows)

    data = Data()
    for task in ("mcqa", "regression", "survival"):
        for i in range(40):
            r = row(task)
            r.update(
                id=f"{task}:{i}", image=[f"TCGA-AA-{i:04d}-01Z.h5"], project="TCGA-X"
            )
            r["conversations"][1]["value"] = "A" if i % 2 else "B"
            data.rows.append(r)
    settings = dict(
        batch_size=3,
        seed=17,
        cache_dir=str(tmp_path),
        family_weights={"mcqa": 0.35, "regression": 0.62, "survival": 0.03},
        original_mix_by_family={"mcqa": 0.6, "regression": 1.0, "survival": 1.0},
    )
    first = EffectiveBalancedSampler(data, **settings)
    indices = list(first)
    second = EffectiveBalancedSampler(data, **settings)
    assert indices == list(second)
    first.set_epoch(1)
    assert list(first) != indices
    assert all(0 <= i < len(data) for i in indices)


def test_disk_records_invalidate_changed_source(tmp_path):
    from pathoverse.records import JsonRecords

    source = tmp_path / "data.json"
    source.write_text('[{"id":"a"},{"id":"b"}]')
    records = JsonRecords(source, tmp_path / "cache")
    assert len(records) == 2 and records[1] == {"id": "b"}
    again = JsonRecords(source, tmp_path / "cache")
    assert records.fingerprint == again.fingerprint
    source.write_text('[{"id":"changed"}]')
    changed = JsonRecords(source, tmp_path / "cache")
    assert len(changed) == 1 and changed.fingerprint != records.fingerprint


def test_survival_reports_only_c_index():
    rows = [
        {
            "survival_targets": {"time": t, "event": 1},
            "survival_prediction": {"risk_score": 4 - t},
        }
        for t in (1, 2, 3)
    ]
    from pathoverse.metrics import survival

    assert survival(rows) == {
        "count": 3,
        "labeled_count": 3,
        "valid_count": 3,
        "c_index": 1.0,
    }


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpoint_preserves_routed_gradients(use_reentrant):
    from torch.utils.checkpoint import checkpoint

    from pathoverse.routed_lora import _RoutedLoRARouteCache

    torch.manual_seed(31)
    direct = RoutedLoRALinear(nn.Linear(4, 3), 2, 2, 0.2, ROUTE_FAMILIES, 2, 2)
    for name, p in direct.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(p)
    recomputed = copy.deepcopy(direct)
    route = torch.tensor([1, 4, 1])
    direct.set_route_family(_RoutedLoRARouteCache(route, 6))
    recomputed.set_route_family(_RoutedLoRARouteCache(route, 6))
    x = torch.randn(3, 2, 4, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    torch.manual_seed(53)
    direct(x).square().sum().backward()
    torch.manual_seed(53)
    checkpoint(recomputed, other, use_reentrant=use_reentrant).square().sum().backward()
    torch.testing.assert_close(x.grad, other.grad, rtol=0, atol=0)
    for (_, a), (_, b) in zip(direct.named_parameters(), recomputed.named_parameters()):
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)


def test_mixed_references_are_scored_without_unlabeled_rows():
    rows = []
    for answer, prediction in [("A) yes", "B"), ("", "A"), ("B) no", "Z")]:
        r = row("mcqa")
        r["conversations"][0]["value"] = "Question\n<CHOICES>\nA) yes\nB) no"
        r["conversations"][1]["value"] = answer
        r["prediction_text"] = prediction
        rows.append(r)
    for target, prediction in [(None, 100.0), ([2.0], 3.0), (4, None), (0, 0)]:
        rows.append(
            dict(row(), regression_targets=target, regression_prediction=prediction)
        )
    for target, risk in [
        (None, 6),
        ({"time": 1, "event": 1}, 4),
        ({"time": 2, "event": 1}, 3),
        ({"time": 3, "event": 0}, None),
    ]:
        rows.append(
            dict(
                row("survival"),
                survival_targets=target,
                survival_prediction={"risk_score": risk},
            )
        )
    metrics = evaluate(rows)
    categorical = metrics["mcqa::example"]
    assert categorical["count"] == 3
    assert categorical["labeled_count"] == 2
    assert categorical["accuracy"] == categorical["balanced_accuracy"] == 0
    assert categorical["invalid_predictions"] == 1
    assert metrics["mcqa/overall"]["labeled_count"] == 2
    continuous = metrics["regression::example"]
    assert continuous["count"] == 4
    assert continuous["labeled_count"] == 3
    assert continuous["valid_count"] == 2
    assert continuous["rmse"] == pytest.approx(2**-0.5)
    outcomes = metrics["survival::example/unknown"]
    assert outcomes == {
        "count": 4,
        "labeled_count": 3,
        "valid_count": 2,
        "c_index": 1.0,
    }


def test_unlabeled_empty_prediction_is_not_a_correct_answer():
    sample = row("mcqa")
    sample["conversations"][0]["value"] = "Question\n<CHOICES>\nA) Yes\nB) No"
    sample["conversations"][1]["value"] = ""
    sample["prediction_text"] = ""
    assert evaluate([sample]) == {}


def test_option_parser_uses_actual_question_labels():
    from pathoverse.questions import choices

    sample = row("mcqa")
    sample["conversations"][0]["value"] = (
        "<QUESTION>\nQuestion\n<CHOICES>\nA) A label\nC. C label\nF: F label\n<image>"
    )
    assert choices(sample) == {"A": "A label", "C": "C label", "F": "F label"}


def test_survival_endpoint_summary_weights_only_evaluable_projects():
    rows = []
    for project, scores, events in [
        ("one", [2, 1], [1, 1]),
        ("zero", [1, 2, 3], [1, 1, 1]),
        ("censored", [2, 1], [0, 0]),
    ]:
        for time, (risk, event) in enumerate(zip(scores, events), start=1):
            rows.append(
                dict(
                    row("survival"),
                    project=project,
                    survival_targets={"time": time, "event": event},
                    survival_prediction={"risk_score": risk},
                )
            )
    metrics = evaluate(rows)
    assert list(metrics)[0] == "survival::example/overall"
    assert metrics["survival::example/overall"] == {
        "count": 7,
        "labeled_count": 7,
        "valid_count": 7,
        "evaluable_count": 5,
        "evaluable_projects": 2,
        "c_index": 0.4,
    }
    assert metrics["survival::example/censored"]["c_index"] is None
