import pytest

from bocoel import SbertEmbedder
from tests.utils import torch_devices

from .factories import corpus


@pytest.mark.parametrize("device", torch_devices())
def test_init_corpus(device: str) -> None:
    embedder = SbertEmbedder(device=device)
    _ = corpus(embedder=embedder)
