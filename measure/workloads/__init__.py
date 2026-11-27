"""등록 부작용만 담당한다. 여기 워크로드별 로직을 넣지 않는다 (M2)."""

from . import vision_cls  # noqa: F401
from . import text  # noqa: F401
from . import text_encdec  # noqa: F401
from . import audio_encoder  # noqa: F401
from . import generate  # noqa: F401
