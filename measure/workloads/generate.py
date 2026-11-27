"""generate 워크로드 — decoder_llm / text_encdec (명령서 14-A §3).

요청 하나 = 입력 `seq_len` 토큰 → 출력 정확히 `max_new_tokens` 토큰(greedy, KV 캐시, 정적 배치, HF `generate()`).
처리량 = 배치 ÷ 요청 지연(H2D + prefill + decode + D2H + 마지막 동기화). 첫 토큰 정의(`first_token_logits_v6`)와는
다른 정의라 `workload_definition="generate_request_e2e_v1"` 로 구분한다 (트랩 E).

예측기의 정의를 **베껴 적었다** (D4 — import 하지 않는다, 트랩 I). 원본은 CloudGPUFit `c153bb2` 기준:
  - `orchestrator/eager_runtime/generate/service.py`
      · `aggregate_request()` (388~411줄)  : 요청 지연 = prefill + decode×(N−1) + H2D + D2H + 동기화,
                                              H2D 바이트 = batch × 2 × seq_len × 8, D2H 바이트 = batch × N × 8
      · `check_position_limits()` (~114줄)  : 위치 한계
      · `decode_cache_range()`              : Seq2Seq 디코더 캐시 길이는 1부터
  - `orchestrator/eager_runtime/generate/export_graph.py`
      · `build_config()` (96~117줄)         : use_cache=True, decoder_start_token_id 없으면 0
      · `_last_token()`, `supports_num_logits_to_keep()` (180~196줄) : greedy argmax, num_logits_to_keep 는 모델 forward 가
        선언할 때만 — 그래서 첫 토큰 정의의 `restrict_causal_lm_to_last_token` 은 여기서 쓰지 않는다 (§3.5)
  - `orchestrator/eager_runtime/generate/aggregate_generate_request_e2e_v35.py` (82~88줄) : 같은 바이트 공식
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

from . import registry
from .base import (
    build_model_cuda_fp16,
    config_int,
    generate_config,
    probe_workload_type,
)

DEFINITION = "generate_request_e2e_v1"  # workload_definition (forward 쪽은 기존 값 그대로)
MODEL_BUILD = "cuda_fp16_direct"  # 행의 model_build (forward 는 "cpu_fp32_then_half")

_TOKEN_BYTES = 8  # input_ids·attention_mask·생성 토큰 모두 int64 (예측기 service.aggregate_request 의 `* 8`)
_DEFAULT_SEQ_LEN = 128
_DEFAULT_MAX_NEW_TOKENS = 128  # 예측기 DEFAULT_MAX_NEW_TOKENS
# 예측기 INPUT_LIMITS (service.py) — 격자는 이 안이다. 밖이면 에러가 아니라 경고만 (예측기는 4xx 로 막는다).
_PREDICTOR_LIMIT = 1024


class GeneratedLengthMismatch(RuntimeError):
    """생성된 토큰 수가 max_new_tokens 와 다르다 — 그 측정은 실패다 (`error_type="generated_length_mismatch"`)."""


class StepEventRecorder(StoppingCriteria):
    """매 생성 단계 끝에 CUDA 이벤트를 하나씩 기록한다 (트랩 D).

    `synchronize()`·`.item()`·`.cpu()` 를 쓰면 측정이 느려지므로 이벤트만 기록하고, 항상 "멈추지 않음"(모두 False 인
    bool 텐서)을 돌려준다. `cuda=False` 면 이벤트 대신 `perf_counter` 값을 모은다(CPU 단위 테스트용).
    """

    def __init__(self, *, cuda: bool) -> None:
        self.cuda = cuda
        self.marks: list[Any] = []
        self.n_calls = 0

    def reset(self) -> None:
        self.marks = []
        self.n_calls = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> torch.BoolTensor:
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.marks.append(event)
        else:
            self.marks.append(time.perf_counter())
        self.n_calls += 1
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


@dataclass(frozen=True)
class BuiltGenerate:
    """`BuiltWorkload`(forward) 의 generate 판. harness 는 `run`·`recorder`·`inputs` 만 쓴다."""

    model: torch.nn.Module
    inputs: dict[str, torch.Tensor]  # CPU, {"input_ids", "attention_mask"}
    run: Callable[[dict[str, torch.Tensor]], torch.Tensor]  # GPU 입력 -> 새 토큰 (batch, N) GPU 텐서
    recorder: StepEventRecorder
    batch_size: int
    seq_len: int
    max_new_tokens: int
    input_token_id: int
    pad_token_id_used: int
    decoder_start_token_id: int | None
    expected_input_bytes: int
    expected_output_bytes: int
    generation_kwargs: dict[str, Any]  # stopping_criteria 를 뺀 generate() 인자 전부 (명시 확인용)
    normalized_params: dict[str, int]
    model_config: dict[str, Any]  # 실측에 쓴 config.to_dict() (JSON 직렬화 가능) — 14-B 가 예측기에 그대로 넘긴다 (§6)
    model_build: str = MODEL_BUILD
    warnings: list[str] = field(default_factory=list)
    mode: str = "generate"


def jsonable(value: Any) -> Any:
    """config.to_dict() 를 JSON 으로 쓸 수 있게 — dtype 등은 문자열로, 알 수 없는 객체도 문자열로."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, torch.dtype):
        return str(value).replace("torch.", "")
    return str(value)


def _as_id_list(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value if v is not None]
    return [int(value)]


def resolve_pad_token_id(config: Any) -> int:
    """pad_token_id 를 정하는 순서(§3.3): config.pad_token_id → eos(목록이면 첫 값) → 0. GPT-2 등 pad 가 없는 config 는
    그대로 두면 경고가 쏟아진다 (트랩 F) — 정한 값을 명시한다."""
    pad = getattr(config, "pad_token_id", None)
    if pad is not None:
        return int(pad)
    eos = _as_id_list(getattr(config, "eos_token_id", None))
    if eos:
        return eos[0]
    return 0


def resolve_decoder_start_token_id(config: Any) -> int:
    """text_encdec 의 디코더 시작 토큰 — config 값. 없으면 예측기 build_config 처럼 0 (T5 는 0)."""
    start = getattr(config, "decoder_start_token_id", None)
    return int(start) if start is not None else 0


def pick_input_token_id(config: Any, *, decoder_start_token_id: int | None = None) -> int:
    """§3.2 — pad·eos·bos·decoder_start(·sep) 와 겹치지 않는 가장 작은 양수 id. vocab 안에서만 고른다.

    입력을 상수 토큰 하나로 채우므로(값 무관, M1) 특수 토큰이 섞여 attention·생성 동작이 달라지지 않게 하는 것이 목적이다.
    """
    special: set[int] = set()
    for name in ("pad_token_id", "eos_token_id", "bos_token_id", "decoder_start_token_id", "sep_token_id", "cls_token_id"):
        special.update(_as_id_list(getattr(config, name, None)))
    if decoder_start_token_id is not None:
        special.add(int(decoder_start_token_id))
    vocab = config_int(config, "vocab_size", default=32000)
    for candidate in range(1, vocab):
        if candidate not in special:
            return candidate
    raise ValueError(f"no non-special token id available (vocab_size={vocab})")


def check_position_limits(config: Any, workload_type: str, seq_len: int, max_new_tokens: int) -> None:
    """예측기 service.check_position_limits 를 베껴 적음. decoder 는 seq_len + N − 1 ≤ max_position_embeddings."""
    limit = getattr(config, "max_position_embeddings", None)
    if limit is None:
        return
    limit = int(limit)
    if workload_type == "decoder_llm":
        if seq_len + max_new_tokens - 1 > limit:
            raise ValueError(
                f"seq_len + max_new_tokens - 1 = {seq_len + max_new_tokens - 1} > max_position_embeddings={limit} "
                "(position_limit_exceeded)"
            )
        return
    if seq_len > limit:
        raise ValueError(f"encoder_seq_len={seq_len} > max_position_embeddings={limit} (position_limit_exceeded)")
    if max_new_tokens > limit:
        raise ValueError(f"decoder length {max_new_tokens} > max_position_embeddings={limit} (position_limit_exceeded)")


def build_generation_kwargs(
    *, workload_type: str, max_new_tokens: int, pad_token_id: int, decoder_start_token_id: int | None
) -> dict[str, Any]:
    """§3.3 — `generate()` 인자를 **전부 명시**한다. model.generation_config 는 from_config 기본값(체크포인트의
    generation_config.json 을 읽지 않는다, D3)이라 샘플링·온도 같은 기본값이 섞이지 않게 막는다.
    """
    kwargs: dict[str, Any] = {
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": max_new_tokens,  # 출력 길이 고정 (D-14c) — 랜덤 가중치는 EOS 를 아무 때나 낼 수 있다 (트랩 F)
        "pad_token_id": pad_token_id,
        # config 에 샘플링 값이 들어 있어도 greedy 에는 영향이 없지만, validate() 경고가 쏟아지지 않게 중립값을 명시한다.
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 50,
    }
    if workload_type == "text_encdec":
        kwargs["decoder_start_token_id"] = decoder_start_token_id
    return kwargs


class GenerateWorkload:
    """decoder_llm / text_encdec 의 generate 모드. 워크로드 타입당 하나씩 registry 에 `mode="generate"` 로 등록한다."""

    mode = "generate"
    definition = DEFINITION

    def __init__(self, workload_type: str) -> None:
        if workload_type not in ("decoder_llm", "text_encdec"):
            raise ValueError(f"generate is only for decoder_llm / text_encdec, got {workload_type!r}")
        self.workload_type = workload_type
        self.seq_key = "seq_len" if workload_type == "decoder_llm" else "encoder_seq_len"
        self.param_keys = (self.seq_key, "max_new_tokens")
        self.auto_class = AutoModelForCausalLM if workload_type == "decoder_llm" else AutoModelForSeq2SeqLM

    # ------------------------------------------------------------------
    def resolve_params(self, config: Any, params: dict) -> tuple[int, int, list[str]]:
        warnings: list[str] = []
        seq_len = int(params.get(self.seq_key) or _DEFAULT_SEQ_LEN)
        max_new_tokens = int(params.get("max_new_tokens") or _DEFAULT_MAX_NEW_TOKENS)
        if seq_len <= 0 or max_new_tokens <= 0:
            raise ValueError(f"params.{self.seq_key} and params.max_new_tokens must be positive integers")
        check_position_limits(config, self.workload_type, seq_len, max_new_tokens)
        if seq_len > _PREDICTOR_LIMIT or max_new_tokens > _PREDICTOR_LIMIT:
            warnings.append(f"{self.seq_key}/max_new_tokens above the predictor limit {_PREDICTOR_LIMIT}")
        return seq_len, max_new_tokens, warnings

    # ------------------------------------------------------------------
    def build(
        self,
        config: Any,
        model_id: str,
        batch_size: int,
        params: dict,
        *,
        device: str,
    ) -> BuiltGenerate:
        """모델(`model_build`) + 입력 + generate 호출 클로저를 만든다. `device`: "cuda"(측정) / "meta"(--dry-run) / "cpu"(테스트).

        모델은 `base.reuse_model()` 컨텍스트 안에서는 새로 만들지 않는다 (§6 — 한 실행에 한 번).
        """
        probe_workload_type(config, requested=self.workload_type)
        seq_len, max_new_tokens, warnings = self.resolve_params(config, params)

        cfg = generate_config(config)  # use_cache=True 복사본 (트랩 B)
        model = build_model_cuda_fp16(self.auto_class, cfg, device=device)

        pad_token_id = resolve_pad_token_id(cfg)
        start_id = resolve_decoder_start_token_id(cfg) if self.workload_type == "text_encdec" else None
        token_id = pick_input_token_id(cfg, decoder_start_token_id=start_id)
        kwargs = build_generation_kwargs(
            workload_type=self.workload_type,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_token_id,
            decoder_start_token_id=start_id,
        )
        # dry-run 에서도 도는 검증: 인자 조합이 transformers 에서 유효한가 (meta 에서는 generate() 를 실행할 수 없다)
        GenerationConfig(**kwargs).validate()

        input_ids = torch.full((batch_size, seq_len), token_id, dtype=torch.long)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}

        recorder = StepEventRecorder(cuda=device == "cuda")
        new_len_offset = seq_len if self.workload_type == "decoder_llm" else 1  # T5 는 시작 토큰 1개가 앞에 붙는다

        def run(gpu_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            recorder.reset()
            with torch.no_grad():
                out = model.generate(
                    **gpu_inputs,
                    **kwargs,
                    stopping_criteria=StoppingCriteriaList([recorder]),
                )
            generated = int(out.shape[1]) - new_len_offset
            if generated != max_new_tokens:
                raise GeneratedLengthMismatch(
                    f"generated {generated} new tokens, expected max_new_tokens={max_new_tokens} "
                    f"(output shape {tuple(out.shape)}, offset {new_len_offset})"
                )
            # 트랩 C — 새 토큰만 전송한다. 출력에는 입력(decoder)·시작 토큰(T5)이 들어 있다. 슬라이스는 연속이 아니므로
            # contiguous() 를 GPU 에서 해 두어 D2H 가 (batch × N × 8) 바이트 한 덩어리가 되게 한다.
            return out[:, -max_new_tokens:].contiguous()

        if self.workload_type == "text_encdec" and seq_len < 64:
            warnings.append("encoder_seq_len below the calibrated range 64-1024; extrapolated prediction")

        return BuiltGenerate(
            model=model,
            inputs=inputs,
            run=run,
            recorder=recorder,
            batch_size=batch_size,
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            input_token_id=token_id,
            pad_token_id_used=pad_token_id,
            decoder_start_token_id=start_id,
            expected_input_bytes=batch_size * 2 * seq_len * _TOKEN_BYTES,
            expected_output_bytes=batch_size * max_new_tokens * _TOKEN_BYTES,
            generation_kwargs=dict(kwargs),
            normalized_params={self.seq_key: seq_len, "max_new_tokens": max_new_tokens},
            model_config=jsonable(cfg.to_dict()),
            warnings=warnings,
        )


registry.register("decoder_llm", GenerateWorkload("decoder_llm"), mode="generate")
registry.register("text_encdec", GenerateWorkload("text_encdec"), mode="generate")
