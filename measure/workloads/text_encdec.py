"""text_encdec (T5 등) — 명령서 05 §4, 12 §4에서 예측기 v6 정의(첫 토큰 로짓)로 바꿨다.

`AutoModelForSeq2SeqLM`, decoder 길이 기본 1(`decoder_start_token_id` 로 채움), D2H = `out.logits (batch, D, vocab)`.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForSeq2SeqLM

from . import registry
from .base import BuiltWorkload, build_model, config_int, probe_workload_type

_PRECISION_BYTES = 2  # fp16 고정
_TOKEN_BYTES = 4  # 예측기 TOKEN_BYTES (트랩 J: 실제 torch.long은 8바이트)
_DEFAULT_ENCODER_SEQ_LEN = 128
_DEFAULT_DECODER_SEQ_LEN = 1  # 예측기 v6 기본값 (첫 토큰). v4 까지는 128 이었다.
# 예측기 predict_eager_runtime.CALIBRATED_MIN/MAX_SEQUENCE_LENGTH 를 베껴 적음 (12 §6.1 표).
_CALIBRATED_MIN_SEQ_LEN = 64
_CALIBRATED_MAX_SEQ_LEN = 1024


class TextEncDecWorkload:
    workload_type = "text_encdec"
    # E는 encoder_seq_len -> seq_len -> 128 폴백 (예측기와 동일).
    param_keys = ("encoder_seq_len", "decoder_seq_len", "seq_len")
    definition = "first_token_logits_v6"  # 12 §5

    def build(
        self,
        config,
        model_id: str,
        batch_size: int,
        params: dict,
        *,
        device: str,
    ) -> BuiltWorkload:
        # 트랩 O: 판별 순서는 base가 담당한다. 여기서는 확인만.
        probe_workload_type(config, requested=self.workload_type)

        warnings: list[str] = []

        enc_len = int(
            params.get("encoder_seq_len") or params.get("seq_len") or _DEFAULT_ENCODER_SEQ_LEN
        )
        dec_len = int(params.get("decoder_seq_len") or _DEFAULT_DECODER_SEQ_LEN)
        if enc_len <= 0 or dec_len <= 0:
            raise ValueError("encoder_seq_len and decoder_seq_len must be positive integers")
        if not (_CALIBRATED_MIN_SEQ_LEN <= enc_len <= _CALIBRATED_MAX_SEQ_LEN):
            warnings.append(
                f"encoder_seq_len is supported but outside the calibrated range "
                f"{_CALIBRATED_MIN_SEQ_LEN}-{_CALIBRATED_MAX_SEQ_LEN}; extrapolated prediction"
            )
        if dec_len != 1:
            warnings.append(
                "decoder_seq_len > 1 predicts teacher-forced decoder logits, not first-token latency"
            )

        vocab = config_int(config, "vocab_size", default=32000)
        # 예측기 규칙 그대로: decoder_start_token_id -> pad_token_id -> int(x or 0)
        start_id = getattr(config, "decoder_start_token_id", None)
        if start_id is None:
            start_id = getattr(config, "pad_token_id", 0)
        start_id = int(start_id or 0)

        # LM head 는 제한하지 않는다 (예측기도 Seq2SeqLM 을 그대로 쓴다). 트랩 F: T5 의 d_model**-0.5 스케일은 고치지 않는다.
        model = build_model(AutoModelForSeq2SeqLM, config, device=device)

        def make_inputs() -> dict[str, torch.Tensor]:
            input_ids = torch.zeros(batch_size, enc_len, dtype=torch.long)
            if dec_len == 1:  # 예측기 first_decoder_input
                decoder_input_ids = torch.full((batch_size, 1), start_id, dtype=torch.long)
            else:  # 예측기 decoder_input (teacher forced)
                decoder_input_ids = torch.zeros(batch_size, dec_len, dtype=torch.long)
            return {"input_ids": input_ids, "decoder_input_ids": decoder_input_ids}

        if device == "meta":
            with torch.device("meta"):
                inputs = make_inputs()
        else:
            inputs = make_inputs()

        def output_fn(out):
            # 트랩 E: encoder_last_hidden_state 가 아니라 logits. 없으면 대체 텐서를 고르지 않고 에러.
            logits = getattr(out, "logits", None)
            if logits is None:
                raise ValueError("model output has no 'logits' attribute; refusing to guess a fallback tensor")
            return logits

        return BuiltWorkload(
            model=model,
            inputs=inputs,
            output_fn=output_fn,
            expected_input_bytes=batch_size * (enc_len + dec_len) * _TOKEN_BYTES,
            expected_output_bytes=batch_size * dec_len * vocab * _PRECISION_BYTES,
            normalized_params={"encoder_seq_len": enc_len, "decoder_seq_len": dec_len},
            warnings=warnings,
        )


registry.register("text_encdec", TextEncDecWorkload())
