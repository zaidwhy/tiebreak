"""The engine against the installed tokenizers library, offline: a word-level tokenizer built
here and a stub in place of the ONNX session. No weights are downloaded."""
import json

import numpy as np

from tiebreak.engine import Reranker

VOCAB = {"[PAD]": 0, "[UNK]": 1, "salt": 2, "raises": 3, "pressure": 4}


class CountingSession:
    """Scores a pair by how many real tokens it was fed."""

    def __init__(self, *args, **kwargs):
        pass

    def get_inputs(self):
        return [type("Input", (), {"name": n})() for n in ("input_ids", "attention_mask")]

    def run(self, outputs, feed):
        return [np.asarray(feed["attention_mask"]).sum(axis=1, keepdims=True).astype(np.float32)]


def test_engine_loads_a_tokenizer_file_and_cuts_only_the_document(tmp_path, monkeypatch):
    (tmp_path / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [],
        "normalizer": None, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
        "decoder": None, "model": {"type": "WordLevel", "vocab": VOCAB, "unk_token": "[UNK]"},
    }), encoding="utf-8")
    monkeypatch.setattr("onnxruntime.InferenceSession", CountingSession)

    scored = Reranker(str(tmp_path), max_length=6).score("salt pressure", ["raises " * 20, "raises"])

    assert scored.truncated == [0]
    assert list(scored.scores) == [6.0, 3.0]
