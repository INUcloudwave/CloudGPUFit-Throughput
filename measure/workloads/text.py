"""decoder_llm + text_encoder (OPT, BERT 등) — 명령서 05 §3, 12 §3에서 decoder_llm 을 예측기 v6 정의로 바꿨다.

- text_encoder : 백본(`AutoModel`), D2H = `last_hidden_state` (05 그대로, 바이트 단위로 같다).
- decoder_llm  : `AutoModelForCausalLM` + LM head 를 마지막 위치 1개에만 적용, D2H = `logits (batch, 1, vocab)`.
  예측기 v6(`predict_eager_runtime.build_dynamic_model_config`)의 첫 토큰 정의와 같다 (M1).
"""

from __future__ import annotations

import torch
from transformers import AutoModel, AutoModelForCausalLM

from . import registry
from .base import BuiltWorkload, build_model, config_int, probe_workload_type

_PRECISION_BYTES = 2  # fp16 고정
_TOKEN_BYTES = 4  # 예측기 TOKEN_BYTES. 실제 torch.long은 8바이트지만 expected는 예측기 공식 그대로 (트랩 J).
_DEFAULT_SEQ_LEN = 128
# 예측기 predict_eager_runtime.CALIBRATED_MIN/MAX_SEQUENCE_LENGTH 를 베껴 적음 (12 §6.1 표).
_CALIBRATED_MIN_SEQ_LEN = 64
_CALIBRATED_MAX_SEQ_LEN = 1024

_HEAD_LAST_TOKEN_LOGITS = "last_token_logits"
_HEAD_HIDDEN = "hidden"


class LastTokenOutputProjection(torch.nn.Module):
    """예측기 first_token_models.LastTokenOutputProjection 을 베껴 적음 (D4: 예측기를 import 하지 않는다).

    forward(h) = projection(h[:, -1:, :]) — LM head 를 마지막 위치 1개에만 건다.
    """

    def __init__(self, projection: torch.nn.Module):
        super().__init__()
        self.projection = projection

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.projection(hidden_states[:, -1:, :])


def restrict_causal_lm_to_last_token(model: torch.nn.Module) -> torch.nn.Module:
    """예측기 first_token_models.restrict_causal_lm_to_last_token 을 베껴 적음.

    트랩 A(12): 감싸기만 한다. 새 Linear 를 만들거나 tie_weights() 를 다시 부르지 않는다 — OPT 의 lm_head 가
    입력 임베딩과 묶인 상태(from_config 가 만든 그대로)를 깨지 않는다.
    """
    projection = model.get_output_embeddings()
    if projection is None:
        raise ValueError("CausalLM model has no output embedding / LM head")
    if isinstance(projection, LastTokenOutputProjection):
        return model
    model.set_output_embeddings(LastTokenOutputProjection(projection))
    return model


class TextWorkload:
    param_keys = ("seq_len",)

    def __init__(self, workload_type: str, head: str) -> None:
        # 트랩 D(12): 두 타입을 한 클래스에 두되 분기를 명시적으로 — head 로 모델·D2H·바이트를 고른다.
        if head not in (_HEAD_LAST_TOKEN_LOGITS, _HEAD_HIDDEN):
            raise ValueError(f"unknown head: {head!r}")
        self.workload_type = workload_type
        self.head = head
        # 12 §5 — 예측기 v6 정의 표시. 구정의 실측 행이 새 예측과 조용히 묶이지 않게 행에 기록된다.
        self.definition = "first_token_logits_v6" if head == _HEAD_LAST_TOKEN_LOGITS else "v1"

    def build(
        self,
        config,
        model_id: str,
        batch_size: int,
        params: dict,
        *,
        device: str,
    ) -> BuiltWorkload:
        probe_workload_type(config, requested=self.workload_type)

        warnings: list[str] = []

        seq_len = int(params.get("seq_len") or _DEFAULT_SEQ_LEN)
        if seq_len <= 0:
            raise ValueError("params.seq_len must be a positive integer")
        # 예측기와 같은 검증: 64~1024 밖이면 경고(외삽), 모델 한계를 넘으면 에러.
        if not (_CALIBRATED_MIN_SEQ_LEN <= seq_len <= _CALIBRATED_MAX_SEQ_LEN):
            warnings.append(
                f"seq_len is supported but outside the calibrated range "
                f"{_CALIBRATED_MIN_SEQ_LEN}-{_CALIBRATED_MAX_SEQ_LEN}; extrapolated prediction"
            )
        max_positions = getattr(config, "max_position_embeddings", None)
        if max_positions is not None and seq_len > int(max_positions):
            raise ValueError(
                f"params.seq_len={seq_len} exceeds the model limit max_position_embeddings={int(max_positions)}"
            )

        # 예측기와 같이 기본값 없음(없으면 예외). decoder_llm 의 D2H 는 vocab 이라 hidden 은 안 쓰지만 같은 검사를 한다.
        hidden = config_int(config, "hidden_size", "d_model", "n_embd")
        vocab = config_int(config, "vocab_size", default=32000)

        if self.head == _HEAD_LAST_TOKEN_LOGITS:
            model = build_model(AutoModelForCausalLM, config, device=device)
            model = restrict_causal_lm_to_last_token(model)  # 트랩 B: build_model 뒤에 감싸도 모듈 구조는 같다
            expected_output_bytes = batch_size * vocab * _PRECISION_BYTES
            normalized = {"seq_len": seq_len, "vocab_size": vocab}  # 05 트랩 T 해소: 출력은 vocab 로짓이라 hidden 과 무관
            output_name = "logits"
        else:
            model = build_model(AutoModel, config, device=device)
            expected_output_bytes = batch_size * seq_len * hidden * _PRECISION_BYTES
            normalized = {"seq_len": seq_len, "hidden_size": hidden}
            output_name = "last_hidden_state"

        # 트랩 H: 예측기 token_input()과 같이 zeros/long. meta면 meta에서 만든다.
        if device == "meta":
            with torch.device("meta"):
                input_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
        else:
            input_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
        inputs = {"input_ids": input_ids}

        def output_fn(out):
            tensor = getattr(out, output_name, None)
            if tensor is None:
                raise ValueError(
                    f"model output has no '{output_name}' attribute; refusing to guess a fallback tensor"
                )
            return tensor

        return BuiltWorkload(
            model=model,
            inputs=inputs,
            output_fn=output_fn,
            expected_input_bytes=batch_size * seq_len * _TOKEN_BYTES,
            expected_output_bytes=expected_output_bytes,
            normalized_params=normalized,
            warnings=warnings,
        )


registry.register("decoder_llm", TextWorkload("decoder_llm", _HEAD_LAST_TOKEN_LOGITS))
registry.register("text_encoder", TextWorkload("text_encoder", _HEAD_HIDDEN))
