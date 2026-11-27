"""vision_cls (ResNet 등) — 첫 워크로드 구현 (명령서 02 §5).

파일 1개 + 레지스트리 등록 1줄로 끝난다 (M2/W2). `model_type` 별 if 분기를 넣지 않는다 —
`pixel_values` 를 받는 모델은 전부 이 워크로드다.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForImageClassification

from . import registry
from .base import BuiltWorkload, config_int, build_model, probe_workload_type

_PRECISION_BYTES = 2  # fp16 고정 — 타깃 hardware_profile.json의 precision_bytes가 전부 2다.
_DEFAULT_RESOLUTION = 224

# 트랩 D: position embedding이 학습 해상도에 묶여 R을 바꿀 수 없는 model_type들.
_FIXED_RESOLUTION_MODEL_TYPES = {"vit", "deit", "beit", "swin", "dinov2"}


class VisionClsWorkload:
    workload_type = "vision_cls"
    param_keys = ("resolution",)

    def build(
        self,
        config,
        model_id: str,
        batch_size: int,
        params: dict,
        *,
        device: str,
    ) -> BuiltWorkload:
        # 트랩 A: 판정용 모델은 AutoModel(백본)이지 AutoModelForImageClassification이 아니다.
        # requested=self.workload_type 이므로 추론 결과가 다르면 여기서 예외가 난다.
        probe_workload_type(config, requested=self.workload_type)

        warnings: list[str] = []

        resolution = int(params.get("resolution") or getattr(config, "image_size", None) or _DEFAULT_RESOLUTION)
        if resolution <= 0:
            raise ValueError("params.resolution must be a positive integer")
        if resolution != _DEFAULT_RESOLUTION:
            warnings.append("resolution differs from the validated value 224")

        # 트랩 D: ViT 계열은 R != config.image_size 면 forward가 터진다. dry-run에서 미리 막는다.
        model_type = str(getattr(config, "model_type", "")).lower()
        config_image_size = getattr(config, "image_size", None)
        if (
            model_type in _FIXED_RESOLUTION_MODEL_TYPES
            and config_image_size is not None
            and resolution != config_image_size
        ):
            raise ValueError(
                f"model_type={model_type!r} pins position embeddings to its training "
                f"resolution ({config_image_size}); requested resolution={resolution} "
                "would fail forward() on GPU. Rejected at dry-run time instead."
            )

        # 트랩 C: id2label이 없는 체크포인트는 HF 기본값(2)으로 떨어져 expected_output_bytes가
        # 500배 작아진다. 계산값을 normalized_params에 실어 03이 기록하게 한다.
        num_labels = config_int(config, "num_labels", default=1000)

        model = build_model(AutoModelForImageClassification, config, device=device)

        # 트랩 E: 예측기는 torch.empty를 쓰지만(값이 필요 없어서), 실측은 randn을 쓴다.
        # shape/dtype만 같으면 되고 값 생성 방식은 불일치가 아니다.
        if device == "meta":
            with torch.device("meta"):
                pixel_values = torch.empty(
                    batch_size, 3, resolution, resolution, dtype=torch.float16
                )
        else:
            torch.manual_seed(0)
            pixel_values = torch.randn(
                batch_size, 3, resolution, resolution, dtype=torch.float16
            )
        inputs = {"pixel_values": pixel_values}

        def output_fn(out):
            # 트랩 G: 폴백 인덱싱을 넣지 않는다. logits가 없으면 예외.
            logits = getattr(out, "logits", None)
            if logits is None:
                raise ValueError(
                    "model output has no 'logits' attribute; refusing to guess a fallback tensor"
                )
            return logits

        expected_input_bytes = batch_size * 3 * resolution * resolution * _PRECISION_BYTES
        expected_output_bytes = batch_size * num_labels * _PRECISION_BYTES

        return BuiltWorkload(
            model=model,
            inputs=inputs,
            output_fn=output_fn,
            expected_input_bytes=expected_input_bytes,
            expected_output_bytes=expected_output_bytes,
            normalized_params={"resolution": resolution, "num_labels": num_labels},
            warnings=warnings,
        )


registry.register("vision_cls", VisionClsWorkload())
