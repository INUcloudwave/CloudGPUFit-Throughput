"""WorkloadSpec 계약 (명령서 02).

`eager_runtime` 을 import 하지 않는다 (D4/W3). 이 파일의 `resolve_workload_type` 과
`config_int` 는 `orchestrator/eager_runtime/predict_eager_runtime.py` 의
`workload_type_for` / `config_int` 를 **그대로 베껴 적은 것**이다 — 원본이 바뀌면
이 파일도 손으로 맞춰야 한다 (§9 완료 보고에 diff 표기).
"""

from __future__ import annotations

import contextlib
import copy
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import torch
from transformers import AutoConfig, AutoModel


@dataclass(frozen=True)
class BuiltWorkload:
    model: torch.nn.Module
    inputs: dict[str, torch.Tensor]
    output_fn: Callable[[Any], torch.Tensor]
    expected_input_bytes: int
    expected_output_bytes: int
    normalized_params: dict[str, int]
    warnings: list[str]


class WorkloadSpec(Protocol):
    workload_type: str
    param_keys: tuple[str, ...]  # 이 워크로드가 받는 params 키 (08 §4.1). 기본값은 build() 안에 둔다.

    def build(
        self,
        config: Any,
        model_id: str,
        batch_size: int,
        params: dict,
        *,
        device: str,
    ) -> BuiltWorkload: ...


def config_int(config: Any, *names: str, default: int | None = None) -> int:
    """predict_eager_runtime.config_int 를 그대로 베껴 적음 (W3)."""
    for name in names:
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    if default is not None:
        return default
    raise ValueError(f"Config is missing a positive value for: {', '.join(names)}")


def resolve_workload_type(
    config: Any,
    model: torch.nn.Module,
    requested: str | None = None,
) -> str:
    """predict_eager_runtime.workload_type_for 를 그대로 베껴 적음 (W3).

    판정 근거는 `model.forward` 의 파라미터 이름 집합이다. 호출자는 트랩 A대로
    `AutoModel.from_config(config)` (백본) 을 넘겨야 한다 — 태스크별 모델이 아니다.
    """
    architectures = [
        str(value).lower() for value in (getattr(config, "architectures", None) or [])
    ]
    architecture_text = " ".join(architectures)
    input_names = set(inspect.signature(model.forward).parameters)

    if "pixel_values" in input_names:
        inferred = "vision_cls"
    elif "input_values" in input_names:
        inferred = "audio_encoder"
    elif "input_features" in input_names:
        if getattr(config, "is_encoder_decoder", False) or "decoder_input_ids" in input_names:
            raise ValueError(
                "Audio encoder-decoder models are not supported yet; "
                "the current audio adapter supports encoder-only input_values models"
            )
        inferred = "audio_encoder"
    elif getattr(config, "is_encoder_decoder", False) or "decoder_input_ids" in input_names:
        inferred = "text_encdec"
    elif "input_ids" in input_names:
        causal_hint = any(
            token in architecture_text for token in ("forcausallm", "causallm", "lmheadmodel")
        )
        inferred = (
            "decoder_llm"
            if causal_hint or getattr(config, "is_decoder", False)
            else "text_encoder"
        )
    else:
        model_type = str(getattr(config, "model_type", "unknown"))
        names = ", ".join(sorted(input_names)) or "none"
        raise ValueError(
            f"Cannot infer workload adapter for model_type={model_type!r}; "
            f"forward inputs: {names}"
        )

    if requested and requested != inferred:
        model_type = str(getattr(config, "model_type", "unknown"))
        raise ValueError(
            f"Request type={requested!r} conflicts with model_type={model_type!r} "
            f"({inferred!r})"
        )
    return inferred


def _preload_model_module(auto_class: type, config: Any) -> None:
    """모델 클래스의 모듈을 meta 컨텍스트 **밖에서** 먼저 import 한다.

    transformers의 Auto 클래스는 `from_config` 를 처음 부를 때 `modeling_<arch>` 모듈을
    지연 import 한다. 그 import가 `with torch.device("meta")` 안에서 일어나면, 모듈 수준에서
    만드는 텐서(상수 등)까지 meta로 만들어져 import 자체가 실패한다
    ("Cannot copy out of meta tensor; no data!", Colab torch 2.11 + transformers 4.45.1에서 재현).
    여기서 매핑 조회로 클래스를 꺼내 두면 모듈이 정상적으로 import 된다.
    조회가 실패하면 조용히 넘어간다 — 그 경우 from_config 가 원래의 명확한 에러를 낸다.
    """
    try:
        auto_class._model_mapping[type(config)]
    except Exception:  # noqa: BLE001
        pass


def probe_workload_type(config: Any, requested: str | None = None) -> str:
    """트랩 A: 판정용 모델은 AutoModel(백본)이고 meta에서 만들어 메모리를 쓰지 않는다."""
    _preload_model_module(AutoModel, config)
    with torch.device("meta"):
        probe_model = AutoModel.from_config(config, trust_remote_code=False)
    return resolve_workload_type(config, probe_model, requested)


def load_backbone_config(model_id: str) -> Any:
    """§4 — 모든 workload가 공통으로 거치는 config 로딩. 가중치는 절대 받지 않는다 (D3)."""
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
    config.use_cache = False
    config.torch_dtype = torch.float16
    return config


# 14-A §6 — 모델 재사용. run_measure 는 한 실행(모델 1개 × params 1조합) 안에서 모델을 한 번만 만들고 배치마다 입력만
# 새로 만든다. 각 WorkloadSpec.build() 는 내부에서 build_model()/build_model_cuda_fp16() 을 부르므로, 그 두 함수가
# 이 컨텍스트 안에서는 새로 만들지 않고 넘겨받은 모델을 그대로 돌려준다 — 스펙 4종의 시그니처·본문을 건드리지 않는다.
_REUSED_MODEL: torch.nn.Module | None = None


@contextlib.contextmanager
def reuse_model(model: torch.nn.Module | None):
    """`with reuse_model(m): spec.build(...)` — build 가 모델을 새로 만들지 않고 m 을 쓴다. m 이 None 이면 아무것도 안 한다."""
    global _REUSED_MODEL
    previous = _REUSED_MODEL
    _REUSED_MODEL = model
    try:
        yield
    finally:
        _REUSED_MODEL = previous


def build_model(auto_class: type, config: Any, *, device: str) -> torch.nn.Module:
    """§4 순서를 그대로 지킨다: from_config -> .half() -> .eval() -> .to(device).

    `device == "meta"` 면 파라미터를 실제로 할당하지 않고 meta에 남긴다 (--dry-run).
    가중치는 절대 받지 않는다 (D3) — `from_pretrained` 를 호출하지 않는다.
    """
    config.use_cache = False
    config.torch_dtype = torch.float16
    if _REUSED_MODEL is not None:
        return _REUSED_MODEL
    if device == "meta":
        _preload_model_module(auto_class, config)
        with torch.device("meta"):
            model = auto_class.from_config(config, trust_remote_code=False)
        return model.half().eval()

    model = auto_class.from_config(config, trust_remote_code=False)
    return model.half().eval().to(device)


def generate_config(config: Any) -> Any:
    """14-A §3.5 / 트랩 B — generate 경로에서만 `use_cache=True` 로 되돌린 **복사본**을 돌려준다.

    `load_backbone_config` 는 `use_cache=False` 로 바꿔 두는데(1라운드 첫 토큰 정의), generate 는 KV 캐시가 있어야
    한다. 원본 config(forward 경로가 쓰는 것)는 건드리지 않는다.
    """
    cfg = copy.deepcopy(config)
    cfg.use_cache = True
    cfg.torch_dtype = torch.float16
    return cfg


def build_model_cuda_fp16(auto_class: type, config: Any, *, device: str) -> torch.nn.Module:
    """14-A §3.5 / 트랩 A — 호스트에서 fp32 로 초기화하지 않고 **장치 위에서 바로 fp16 으로** 만든다.

    T5-3B 는 CPU fp32 초기화만 ~11.4GB 라 g4dn.xlarge 호스트 메모리(16GiB)를 넘는다(GPU OOM 이 아니라 호스트 OOM —
    잡히지 않는다). 가중치 값은 처리량과 무관하다 (M1). `from_pretrained` 는 부르지 않는다 (D3).
    `device` 는 "cuda"(측정), "meta"(--dry-run), "cpu"(단위 테스트) 중 하나다.
    """
    if _REUSED_MODEL is not None:
        return _REUSED_MODEL
    config.torch_dtype = torch.float16
    if device == "meta":
        _preload_model_module(auto_class, config)
    with torch.device(device):
        model = auto_class.from_config(config, trust_remote_code=False, torch_dtype=torch.float16)
    return model.eval()
