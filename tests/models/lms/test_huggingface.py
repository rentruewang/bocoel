from collections import abc as cabc

import pytest

from bocoel import ClassifierModel, GenerativeModel
from tests.utils import torch_devices

from .factories import generative_lm, logits_lm, sequence_lm


@pytest.mark.parametrize("device", torch_devices())
@pytest.mark.parametrize("lm_function", [generative_lm])
def test_lm_generate(
    device: str, lm_function: cabc.Callable[[str], GenerativeModel]
) -> None:
    llm = lm_function(device)
    prompts = ["Hello, my name is", "I am a", "I like to eat"]

    gen = llm.generate(prompts)
    assert len(gen) == len(prompts), {
        "gen": gen,
        "prompts": prompts,
    }
    for g, p in zip(gen, prompts):
        assert p.lower() in g.lower(), {"gen": g, "prompts": p}


@pytest.mark.parametrize("device", torch_devices())
@pytest.mark.parametrize("lm_function", [logits_lm, sequence_lm])
def test_lm_classify(
    device: str, lm_function: cabc.Callable[[str], ClassifierModel]
) -> None:
    llm = lm_function(device)
    prompts = ["Hello, my name is", "I am a", "I like to eat"]

    logits = llm.classify(prompts)
    assert len(logits) == len(prompts), {
        "logits": logits,
        "prompts": prompts,
    }
    assert logits.shape[-1] == 2, logits.shape
