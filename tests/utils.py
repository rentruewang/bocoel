import functools
import warnings
from collections.abc import Callable
from typing import ParamSpec, TypeVar

from torch import cuda

P = ParamSpec("P")
T = TypeVar("T")


def cache(func: Callable[P, T]) -> Callable[P, T]:
    # Ignore because of current functools bug.
    # https://stackoverflow.com/questions/73517571/typevar-inference-broken-by-lru-cache-decorator
    return functools.cache(func)  # type: ignore


def faiss():
    # Optional dependency. Faiss also spits out deprecation warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)

        import faiss

    return faiss


def torch_devices() -> list[str]:
    """
    Avaialble devices that the embedders are supposed to run on.
    If CUDA is available, both CPU and CUDA are tested.
    """

    device_list = ["cpu"]

    if cuda.is_available():
        device_list.append("cuda")

    return device_list


def faiss_devices() -> list[str]:
    """
    Avaialble devices that the embedders are supposed to run on.
    If CUDA is available, both CPU and CUDA are tested.
    """

    device_list = ["cpu"]

    # Since faiss-cpu 1.14.3, macOS wheels ship a Metal backend that reports
    # Apple GPUs via `get_num_gpus()`, but it only clones Flat / IVFFlat / IVFPQ.
    # Only test the GPU path on real CUDA builds.
    is_metal = "MAC_METAL" in faiss().get_compile_options()

    if faiss().get_num_gpus() > 0 and not is_metal:
        device_list.append("cuda")

    return device_list
