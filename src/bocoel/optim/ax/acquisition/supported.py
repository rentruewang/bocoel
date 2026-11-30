# Copyright (c) BoCoEL Authors - All Rights Reserved

from botorch import acquisition

from bocoel.common import StrEnum

from .entropy import Entropy

__all__ = ["AcquisitionFunc"]


class AcquisitionFunc(StrEnum):
    ENTROPY = "ENTROPY"
    MES = "MAX_VALUE_ENTROPY"
    UCB = "UPPER_CONFIDENCE_BOUND"
    QUCB = "QUASI_UPPER_CONFIDENCE_BOUND"
    EI = "EXPECTED_IMPROVEMENT"
    QEI = "QUASI_EXPECTED_IMPROVEMENT"
    AUTO = "AUTO"

    @property
    def botorch_acqf_class(self) -> type[acquisition.AcquisitionFunction] | None:
        match self:
            case AcquisitionFunc.AUTO:
                return None
            case AcquisitionFunc.ENTROPY:
                return Entropy
            case AcquisitionFunc.MES:
                return acquisition.qMaxValueEntropy
            case AcquisitionFunc.UCB:
                return acquisition.UpperConfidenceBound
            case AcquisitionFunc.QUCB:
                return acquisition.qUpperConfidenceBound
            case AcquisitionFunc.EI:
                return acquisition.ExpectedImprovement
            case AcquisitionFunc.QEI:
                return acquisition.qExpectedImprovement
