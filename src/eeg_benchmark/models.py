from __future__ import annotations

import inspect

import torch
from torch import nn
from braindecode import models as braindecode_models

from .configs import ModelSpec


ACTIVATIONS = {
    "ELU": torch.nn.ELU,
    "ReLU": torch.nn.ReLU,
    "GELU": torch.nn.GELU,
    "SiLU": torch.nn.SiLU,
}


# YAML/CLI activation 문자열을 실제 class로 변환
def coerce_model_kwargs(raw_kwargs: dict) -> dict:
    kwargs = dict(raw_kwargs)
    activation = kwargs.get("activation")
    if isinstance(activation, str):
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation '{activation}'. Choices: {sorted(ACTIVATIONS)}")
        kwargs["activation"] = ACTIVATIONS[activation]
    return kwargs


# ModelSpec과 데이터 shape 기반 Braindecode 모델 생성
def build_model(
    spec: ModelSpec,
    n_chans: int,
    n_outputs: int,
    n_times: int,
    sfreq: int,
) -> nn.Module:
    model_cls = getattr(braindecode_models, spec.braindecode_name)
    kwargs = {
        "n_chans": n_chans,
        "n_outputs": n_outputs,
        "n_times": n_times,
        "sfreq": sfreq,
    }
    if spec.n_bands is not None:
        kwargs["n_bands"] = spec.n_bands
    kwargs.update(coerce_model_kwargs(spec.kwargs))
    return model_cls(**kwargs)


# Braindecode 모델 생성자 signature 조회
def model_signature(model_name: str) -> str:
    model_cls = getattr(braindecode_models, model_name)
    return str(inspect.signature(model_cls))


# CLI에서 확인하기 쉬운 모델 옵션 안내문
def model_options_text(spec: ModelSpec) -> str:
    return "\n".join(
        [
            f"display_name: {spec.display_name}",
            f"braindecode_name: {spec.braindecode_name}",
            f"default n_bands override: {spec.n_bands}",
            f"signature: {model_signature(spec.braindecode_name)}",
            "",
            "Use --model-kwargs as a JSON object.",
            'Example: --model-kwargs "{""n_bands"":18,""n_filters_spat"":32,""win_len"":250,""heads"":8}"',
            "",
            "Activation strings supported: ELU, ReLU, GELU, SiLU",
        ]
    )
