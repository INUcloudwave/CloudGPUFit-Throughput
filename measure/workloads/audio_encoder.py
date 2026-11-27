"""audio_encoder (Wav2Vec2, HuBERT 등) — 명령서 05 §5.

`audio_chunks` 는 받지 않는다 (격자·카탈로그는 `audio_samples` 만 쓴다). 완료 보고 이견 항목 참고.
"""

from __future__ import annotations

import math

import torch
from transformers import AutoModel

from . import registry
from .base import BuiltWorkload, build_model, config_int, probe_workload_type

_PRECISION_BYTES = 2  # fp16 고정
_DEFAULT_AUDIO_SAMPLES = 32000  # 16kHz x 2초
_FALLBACK_STRIDE = 320  # conv_stride가 없을 때만 (트랩 P)


def _output_length_formula(config, audio_samples: int) -> int:
    """예측기 audio_output_length()와 같은 공식. conv 커널을 무시하므로 실제보다 1 클 수 있다 (트랩 V)."""
    strides = getattr(config, "conv_stride", None)
    if not isinstance(strides, (list, tuple)) or not strides:
        return max(1, audio_samples // _FALLBACK_STRIDE)
    total_stride = math.prod(int(s) for s in strides)
    return max(1, audio_samples // total_stride)


class AudioEncoderWorkload:
    workload_type = "audio_encoder"
    param_keys = ("audio_samples",)

    def build(
        self,
        config,
        model_id: str,
        batch_size: int,
        params: dict,
        *,
        device: str,
    ) -> BuiltWorkload:
        # 트랩 Q: Whisper류(input_features + decoder_input_ids)는 여기서 예외로 거절된다.
        probe_workload_type(config, requested=self.workload_type)

        warnings: list[str] = []

        audio_samples = int(params.get("audio_samples") or _DEFAULT_AUDIO_SAMPLES)
        if audio_samples <= 0:
            raise ValueError("params.audio_samples must be a positive integer")
        if audio_samples != _DEFAULT_AUDIO_SAMPLES:
            warnings.append("audio_samples differs from the validated value 32000")

        hidden = config_int(config, "hidden_size", "d_model")
        output_length = _output_length_formula(config, audio_samples)

        model = build_model(AutoModel, config, device=device)
        if device == "meta":
            # Wav2Vec2/HuBERT의 masked_spec_embed는 torch.Tensor(n).uniform_()으로 만들어져 meta 컨텍스트를
            # 무시하고 CPU에 남는다. 첫 파라미터가 CPU면 run_measure._measured_bytes가 meta 입력을
            # .to(cpu)하다 실패하므로 dry-run에서만 meta로 옮긴다. (GPU 경로는 build_model의 .to(device)가 처리)
            model = model.to("meta")

        # 02 트랩 E: GPU는 randn(seed 고정), meta는 empty.
        if device == "meta":
            with torch.device("meta"):
                input_values = torch.empty(batch_size, audio_samples, dtype=torch.float16)
        else:
            torch.manual_seed(0)
            input_values = torch.randn(batch_size, audio_samples, dtype=torch.float16)
        inputs = {"input_values": input_values}

        def output_fn(out):
            hidden_states = getattr(out, "last_hidden_state", None)
            if hidden_states is None:
                raise ValueError(
                    "model output has no 'last_hidden_state' attribute; "
                    "refusing to guess a fallback tensor"
                )
            return hidden_states

        return BuiltWorkload(
            model=model,
            inputs=inputs,
            output_fn=output_fn,
            expected_input_bytes=batch_size * audio_samples * _PRECISION_BYTES,
            expected_output_bytes=batch_size * output_length * hidden * _PRECISION_BYTES,
            normalized_params={
                "audio_samples": audio_samples,
                "output_length_formula": output_length,
            },
            warnings=warnings,
        )


registry.register("audio_encoder", AudioEncoderWorkload())
