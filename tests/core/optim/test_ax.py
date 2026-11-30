import pytest

from bocoel import Manager, SbertEmbedder
from tests.utils import torch_devices
from tests.corpora.factories import corpus as corpus_factories_corpus
from tests.models.adaptors.factories import bigbench_adaptor
from tests.models.lms.factories import generative_lm

from .factories import ax_optim


@pytest.mark.parametrize("device", torch_devices())
@pytest.mark.parametrize("score", ["sacre-bleu", "rouge-1", "exact-match"])
def test_init_optimizer(device: str, score: str) -> None:
    embedder = SbertEmbedder(device=device)
    corpus = corpus_factories_corpus(embedder=embedder)
    lm = generative_lm(device=device)
    adaptor = bigbench_adaptor(name=score, lm=lm)

    _ = ax_optim(corpus, lm, adaptor, device=device)


@pytest.mark.parametrize("device", torch_devices())
@pytest.mark.parametrize("score", ["sacre-bleu", "rouge-1", "exact-match"])
def test_optimize(device: str, score: str) -> None:
    embedder = SbertEmbedder(device=device)
    corpus = corpus_factories_corpus(embedder=embedder)
    lm = generative_lm(device=device)
    adaptor = bigbench_adaptor(name=score, lm=lm)
    optimizer = ax_optim(corpus, lm, adaptor, device=device)

    Manager().run(
        optimizer=optimizer,
        embedder=embedder,
        corpus=corpus,
        model=lm,
        adaptor=adaptor,
        steps=10,
    )
