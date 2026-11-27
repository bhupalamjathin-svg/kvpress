# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Run every press in ``default_presses`` on each supported model family.

The other press tests use a single Llama checkpoint. This file builds a tiny model with random weights
for every model class in ``SUPPORTED_MODELS``, so architecture-specific code paths (head_dim, rotary
embeddings, Gemma3's sliding-window layers) are exercised without downloading anything.
"""

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    DynamicCache,
    Gemma3Config,
    Gemma3ForConditionalGeneration,
    LlamaConfig,
    MistralConfig,
    Phi3Config,
    Qwen2Config,
    Qwen3Config,
)

from kvpress import (
    AdaKVPress,
    ChunkPress,
    ComposedPress,
    CriticalAdaKVPress,
    CriticalKVPress,
    ExpectedAttentionStatsPress,
    KeyRerotationPress,
    KnormPress,
    KVzipPress,
    QFilterPress,
    RestoreKVPress,
)
from tests.default_presses import default_presses

SEQ_LEN = 128

# Small enough to run on CPU in seconds. num_key_value_heads < num_attention_heads covers GQA.
_COMMON = dict(
    vocab_size=256,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=1024,
)
# Gemma3 text config: two sliding-window layers and one full-attention layer, with a window shorter than the input.
_GEMMA3_TEXT = dict(
    _COMMON,
    num_hidden_layers=3,
    head_dim=16,
    sliding_window=64,
    layer_types=["sliding_attention", "sliding_attention", "full_attention"],
)
_GEMMA3_VISION = dict(
    hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=28, patch_size=14
)


def _build(architecture: str):
    if architecture == "llama":
        config = LlamaConfig(**_COMMON)
    elif architecture == "mistral":
        config = MistralConfig(**_COMMON)
    elif architecture == "phi3":  # no head_dim in the config, like real Phi-3 checkpoints
        config = Phi3Config(**_COMMON, pad_token_id=0)
    elif architecture == "qwen2":  # no head_dim in the config, like real Qwen2.5 checkpoints
        config = Qwen2Config(**_COMMON)
    elif architecture == "qwen3":
        config = Qwen3Config(**_COMMON, head_dim=16)
    elif architecture == "gemma3":
        config = Gemma3Config(text_config=_GEMMA3_TEXT, vision_config=_GEMMA3_VISION, mm_tokens_per_image=4)
        return Gemma3ForConditionalGeneration(config).eval()
    else:
        raise ValueError(architecture)
    return AutoModelForCausalLM.from_config(config).eval()


# The model classes in kvpress.presses.base_press.SUPPORTED_MODELS.
ARCHITECTURES = ["llama", "mistral", "phi3", "qwen2", "qwen3", "gemma3"]

# These presses load a tokenizer or artifacts trained for a specific checkpoint from the Hub,
# so they cannot run on randomly initialized models.
_NEEDS_HUB = (ExpectedAttentionStatsPress, QFilterPress, KVzipPress, RestoreKVPress)

# Known failures, kept here so that they show up as xfail until they are fixed.
_KNOWN_FAILURES = {
    ("gemma3", "KVComposePress"): "KVComposePress reads num_hidden_layers from the top-level Gemma3Config",
    ("gemma3", "TestFastKVzipPress"): "FastKVzipPress reads model.model.layers, which Gemma3Model does not have",
}


@pytest.fixture(scope="module", params=ARCHITECTURES)
def tiny_model(request):
    torch.manual_seed(0)
    return request.param, _build(request.param)


@pytest.mark.parametrize("press_dict", default_presses, ids=lambda d: d["cls"].__name__)
@torch.no_grad()
def test_press_runs_on_architecture(tiny_model, press_dict):
    architecture, model = tiny_model
    if issubclass(press_dict["cls"], _NEEDS_HUB):
        pytest.skip("needs a tokenizer or pretrained artifacts from the Hub")
    reason = _KNOWN_FAILURES.get((architecture, press_dict["cls"].__name__))
    if reason is not None:
        pytest.xfail(reason)

    for kwargs in press_dict["kwargs"]:
        torch.manual_seed(0)
        press = press_dict["cls"](**kwargs)
        input_ids = torch.randint(0, model.config.get_text_config().vocab_size, (1, SEQ_LEN))
        cache = DynamicCache()
        try:
            if hasattr(press, "post_init_from_model"):
                press.post_init_from_model(model)
            with press(model):
                model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        except ValueError as e:
            if "is not supported for" in str(e):  # the press declares this architecture unsupported
                pytest.skip(str(e))
            raise

        for layer_idx, layer in enumerate(cache.layers):
            seq_len = layer.keys.shape[2]
            assert 0 < seq_len <= SEQ_LEN, f"{architecture} layer {layer_idx}: {seq_len} cached tokens"
            assert torch.isfinite(layer.keys).all() and torch.isfinite(layer.values).all()

        # The compressed cache must still be usable for decoding.
        next_token = torch.ones((1, 1), dtype=torch.long)  # not 0, which is Phi3's padding token
        logits = model(input_ids=next_token, past_key_values=cache, use_cache=True).logits
        assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda press: KeyRerotationPress(press=press), id="KeyRerotationPress"),
        pytest.param(lambda press: AdaKVPress(press=press), id="AdaKVPress"),
        pytest.param(lambda press: CriticalKVPress(press=press), id="CriticalKVPress"),
        pytest.param(lambda press: CriticalAdaKVPress(press=press), id="CriticalAdaKVPress"),
        pytest.param(lambda press: ChunkPress(press=press, chunk_length=24), id="ChunkPress"),
        pytest.param(lambda press: ComposedPress(presses=[press]), id="ComposedPress"),
    ],
)
@torch.no_grad()
def test_wrapper_press_runs_on_architecture(tiny_model, wrap):
    architecture, model = tiny_model
    press = wrap(KnormPress(compression_ratio=0.5))
    cache = DynamicCache()
    input_ids = torch.randint(0, model.config.get_text_config().vocab_size, (1, SEQ_LEN))
    with press(model):
        model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    for layer in cache.layers:
        assert 0 < layer.keys.shape[2] <= SEQ_LEN
        assert torch.isfinite(layer.keys).all() and torch.isfinite(layer.values).all()
    logits = model(input_ids=torch.ones((1, 1), dtype=torch.long), past_key_values=cache, use_cache=True).logits
    assert torch.isfinite(logits).all()
