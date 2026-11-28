"""Dialogue cache reuse, invalidation and worker-safe record indexing."""

import json
import pickle

from pathoverse.data import PathologyDataset, encode_sample


class Backend:
    def __init__(self, signature):
        self.signature = signature

    def to_str(self):
        return self.signature


class Tokenizer:
    def __init__(self, signature="v1"):
        self.backend_tokenizer = Backend(signature)
        self.calls = 0

    def encode(self, text, add_special_tokens=False):
        self.calls += 1
        return list(text.encode())


def test_dialogue_cache_reuses_tokens_and_separates_train_and_prediction(
    tmp_path, capsys
):
    source = tmp_path / "data.json"
    row = {
        "id": "sample",
        "category": "mcqa::example",
        "route_family": "morphology_clinicopathology",
        "conversations": [
            {"from": "human", "value": "Question?\n<image>"},
            {"from": "gpt", "value": "A) answer"},
        ],
    }
    source.write_text(json.dumps([row]))
    config = {
        "cache_dir": str(tmp_path / "cache"),
        "load_patch": False,
        "wsi_sources": [],
    }
    tokenizer = Tokenizer()
    data = PathologyDataset(source, tokenizer, config, training=True, progress=True)
    assert tokenizer.calls > 0
    calls = tokenizer.calls
    expected = encode_sample(row, Tokenizer(), True, 256000)
    for key, value in expected.items():
        assert data[0][key] == value
    assert tokenizer.calls == calls
    assert "Tokenizing conversations" in capsys.readouterr().err
    # The spawn workers reopen the token index instead of copying it.
    mapped = pickle.loads(pickle.dumps(data.tokens))
    assert mapped._offsets is None
    assert mapped[0] == expected

    fresh = Tokenizer()
    again = PathologyDataset(source, fresh, config, training=True, progress=True)
    assert fresh.calls == 0
    assert again.tokens.path == data.tokens.path
    assert "Tokenizing conversations: 1 samples (cached)" in capsys.readouterr().err

    inference = PathologyDataset(source, Tokenizer(), config, training=False)
    assert inference.tokens.path != data.tokens.path
    assert inference.tokens[0] == encode_sample(row, Tokenizer(), False, 256000)

    changed_tokenizer = PathologyDataset(source, Tokenizer("v2"), config, training=True)
    assert changed_tokenizer.tokens.path != data.tokens.path

    row["conversations"][0]["value"] = "A different question"
    source.write_text(json.dumps([row]))
    changed_source = PathologyDataset(source, Tokenizer(), config, training=True)
    assert changed_source.tokens.path != data.tokens.path
