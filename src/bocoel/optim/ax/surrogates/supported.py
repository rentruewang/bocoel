# Copyright (c) BoCoEL Authors - All Rights Reserved

import typing

from ax.models.torch.botorch_modular import surrogate
from botorch.models import fully_bayesian
from gpytorch.mlls import marginal_log_likelihood

from bocoel.common import StrEnum


class MLLOptions(typing.TypedDict):
    num_samples: typing.NotRequired[int]
    warmup_steps: typing.NotRequired[int]


class SurrogateOptions(typing.TypedDict):
    mll_class: typing.NotRequired[type[marginal_log_likelihood.MarginalLogLikelihood]]
    mll_options: typing.NotRequired[MLLOptions]


class SurrogateModel(StrEnum):
    SAAS = "SAAS"
    AUTO = "AUTO"

    def surrogate(
        self, surrogate_options: SurrogateOptions | None
    ) -> surrogate.Surrogate | None:
        if surrogate_options is None:
            surrogate_options = {}

        match self:
            case SurrogateModel.AUTO:
                return None
            case SurrogateModel.SAAS:
                return surrogate.Surrogate(
                    botorch_model_class=fully_bayesian.SaasFullyBayesianSingleTaskGP,
                    **surrogate_options,
                )
