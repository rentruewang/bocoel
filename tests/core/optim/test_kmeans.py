import pytest

from bocoel import Manager, SbertEmbedder
from tests.utils import torch_devices
from tests.corpora.factories import corpus as corpus_factories_corpus
from tests.models.adaptors.factories import sacre_bleu_eval
from tests.models.lms.factories import generative_lm

from .factories import kmeans_optim


@pytest.mark.parametrize("device", torch_devices())
def test_init_optimizer(device: str) -> None:
    embedder = SbertEmbedder(device=device)
    corpus = corpus_factories_corpus(embedder=embedder)
    lm = generative_lm(device=device)
    adaptor = sacre_bleu_eval(lm=lm)

    _ = kmeans_optim(corpus, lm, adaptor)


@pytest.mark.parametrize("device", torch_devices())
def test_optimize(device: str) -> None:
    embedder = SbertEmbedder(device=device)
    corpus = corpus_factories_corpus(embedder=embedder)
    lm = generative_lm(device=device)
    adaptor = sacre_bleu_eval(lm=lm)
    optimizer = kmeans_optim(corpus, lm, adaptor)

    Manager().run(
        optimizer=optimizer,
        embedder=embedder,
        corpus=corpus,
        model=lm,
        adaptor=adaptor,
        steps=15,
    )
