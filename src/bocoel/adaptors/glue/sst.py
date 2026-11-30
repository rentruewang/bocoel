# Copyright (c) BoCoEL Authors - All Rights Reserved

import typing
from collections import abc as cabc

import typeguard
from numpy import typing as npt

from bocoel.adaptors.interfaces import Adaptor
from bocoel.lms import ClassifierModel

__all__ = ["Sst2QuestionAnswer"]


class Sst2QuestionAnswer(Adaptor):
    """
    The adaptor for the SST-2 dataset.
    This adaptor assumes that the dataset has the following columns:
    - `idx`: The index of the entry.
    - `sentence`: The sentence to classify.
    - `label`: The label of the sentence.

    Each entry in the dataset must be a single sentence.
    """

    def __init__(
        self,
        lm: ClassifierModel,
        sentence: str = "sentence",
        label: str = "label",
        choices: cabc.Sequence[str] = ("negative", "positive"),
    ) -> None:
        """
        Parameters:
            lm: The language model to use for classification.
            sentence: The column name for the sentence to classify.
            label: The column name for the label of the sentence.
            choices: The valid choices for the label.
        """

        self.lm = lm

        self.sentence = sentence
        self.label = label
        self.choices = choices

    def evaluate(
        self, data: cabc.Mapping[str, cabc.Sequence[typing.Any]]
    ) -> cabc.Sequence[float] | npt.NDArray:
        sentences = data[self.sentence]
        labels = data[self.label]

        typeguard.check_type(sentences, cabc.Sequence[str])
        typeguard.check_type(labels, cabc.Sequence[int])

        if not all(0 <= i < len(self.choices) for i in labels):
            raise ValueError("labels must be in range [0, choices)")

        classified = self.lm.classify(sentences)
        return [float(c == l) for c, l in zip(classified.argmax(-1), labels)]
