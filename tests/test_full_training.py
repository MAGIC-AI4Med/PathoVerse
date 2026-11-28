import json

import pytest
import torch
from torch import nn

from pathoverse.checkpoint import load_model_weights, read_model_config, save_model
from pathoverse.model import PathoVerse
from pathoverse.routed_lora import ROUTE_FAMILIES, RoutedLoRALinear


class TinyLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 4)
        self.proj = RoutedLoRALinear(nn.Linear(4, 4), 2, 2, 0, ROUTE_FAMILIES)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = TinyLanguageModel()
        self.model.visual = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 32, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


class Tokenizer:
    def save_pretrained(self, directory):
        directory.mkdir(parents=True, exist_ok=True)


def tiny_pathoverse(mode):
    model = PathoVerse.__new__(PathoVerse)
    nn.Module.__init__(model)
    model.config = {"backbone": "tiny", "lora": {"rank": 2}}
    model.llm = TinyBackbone()
    model.patch_resampler = nn.Linear(4, 4)
    model.task_ids = [30, 31]
    model.tokenizer = Tokenizer()
    model.set_trainable(mode)
    return model


def test_full_mode_updates_base_weights_and_keeps_unused_vision_frozen():
    model = tiny_pathoverse("all")
    assert not model.language_model.proj.base_linear.weight.requires_grad
    assert model.language_model.proj.shared_lora.lora_A.weight.requires_grad
    model.set_trainable("full")
    assert all(p.requires_grad for p in model.language_model.parameters())
    assert all(p.requires_grad for p in model.llm.lm_head.parameters())
    assert all(p.requires_grad for p in model.patch_resampler.parameters())
    assert not any(p.requires_grad for p in model.llm.model.visual.parameters())

    model.route(torch.tensor([0]))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.01
    )
    base = model.language_model.proj.base_linear.weight
    before = base.detach().clone()
    hidden = model.language_model.proj(
        model.llm.get_input_embeddings()(torch.tensor([[0, 1]]))
    )
    loss = (
        model.llm.get_output_embeddings()(model.patch_resampler(hidden)).square().mean()
    )
    loss.backward()
    assert base.grad is not None and base.grad.abs().sum() > 0
    optimizer.step()
    assert not torch.equal(before, base)


def test_full_checkpoint_roundtrip_and_adapter_only_continuation(tmp_path):
    source = tiny_pathoverse("full")
    checkpoint = tmp_path / "full"
    save_model(source, checkpoint, max_shard_size=128)
    payload = json.loads((checkpoint / "config.json").read_text())
    assert payload["format_version"] == 2
    assert read_model_config(checkpoint)["trainable"] == "full"
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    assert len(set(index["weight_map"].values())) > 1
    assert "llm.model.language_model.proj.base_linear.weight" in index["weight_map"]

    target = tiny_pathoverse("family_only")
    load_model_weights(target, checkpoint)
    for name, expected in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[name], expected)
    assert not target.language_model.proj.base_linear.weight.requires_grad

    continued = tmp_path / "continued"
    save_model(target, continued)
    assert json.loads((continued / "config.json").read_text())["format_version"] == 2
    restored = tiny_pathoverse("full")
    load_model_weights(restored, continued)
    for name, expected in target.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], expected)

    index["weight_map"].pop("llm.model.language_model.proj.base_linear.weight")
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="missing"):
        load_model_weights(restored, checkpoint)


def test_adapter_checkpoint_remains_compatible(tmp_path):
    source = tiny_pathoverse("all")
    save_model(source, tmp_path)
    assert json.loads((tmp_path / "config.json").read_text())["format_version"] == 1
    assert (tmp_path / "model.safetensors").is_file()
    target = tiny_pathoverse("full")
    base = target.language_model.proj.base_linear.weight.detach().clone()
    load_model_weights(target, tmp_path)
    torch.testing.assert_close(target.language_model.proj.base_linear.weight, base)
    torch.testing.assert_close(
        target.patch_resampler.weight, source.patch_resampler.weight
    )
