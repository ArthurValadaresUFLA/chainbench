"""Resolução de dispositivo e compatibilidade CUDA/PyTorch."""

from __future__ import annotations

import warnings
from typing import Any

from chainbench.domain.errors import ChainbenchError


def _cuda_supports_device(torch: Any) -> bool | None:
    """Diz se o PyTorch instalado tem kernels para a GPU atual.

    ``None`` quando a instalação não expõe a informação necessária.
    """
    cuda = getattr(torch, "cuda", None)
    capability = getattr(cuda, "get_device_capability", None)
    arch_list = getattr(cuda, "get_arch_list", None)
    if capability is None or arch_list is None:
        return None
    try:
        major, minor = capability()
        archs = {arch.lower() for arch in arch_list()}
    except (RuntimeError, ValueError):
        return None
    if not archs:
        return None
    return f"sm_{major}{minor}" in archs


def resolve_device(torch: Any, requested: str) -> str:
    """Resolve ``auto`` e evita GPUs sem kernels na instalação do PyTorch.

    GPUs antigas (ex.: sm_61) não são cobertas pelas rodas atuais, que trazem
    apenas sm_75+. Sem esse cuidado o primeiro forward falha com
    ``CUDA error: no kernel image is available``.
    """
    if requested != "auto":
        if requested == "cuda" and _cuda_supports_device(torch) is False:
            raise ChainbenchError(
                "esta instalação do PyTorch não tem kernels para a GPU atual; "
                "use --device cpu ou instale um PyTorch compilado para a sua GPU"
            )
        return requested
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available():
        return "cpu"
    if _cuda_supports_device(torch) is False:
        major, minor = cuda.get_device_capability()
        warnings.warn(
            f"GPU com capacidade sm_{major}{minor} não é suportada por esta instalação "
            f"do PyTorch (suporta {', '.join(sorted(cuda.get_arch_list()))}); usando CPU. "
            "Instale um PyTorch compilado para a sua GPU para usar a aceleração.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "cpu"
    return "cuda"
