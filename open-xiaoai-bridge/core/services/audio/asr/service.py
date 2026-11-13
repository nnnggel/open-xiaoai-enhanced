"""ASR provider selector."""

from core.services.audio.asr.doubao import DoubaoASR
from core.services.audio.asr.sherpa import SherpaASR
from core.services.audio.asr.whisper import WhisperASR
from core.utils.config import ConfigManager


class _ASRService:
    """Dispatch ASR requests to local Sherpa models or Doubao cloud ASR."""

    DOUBAO_MODEL = "doubao"
    WHISPER_MODEL = "whisper"

    def _model(self) -> str:
        model = ConfigManager.instance().get_app_config("asr.model", "sense_voice")
        return str(model).strip().lower()

    def uses_doubao(self) -> bool:
        return self._model() == self.DOUBAO_MODEL

    def uses_whisper(self) -> bool:
        return self._model() == self.WHISPER_MODEL

    def should_warmup_local_model(self) -> bool:
        return not self.uses_doubao() and not self.uses_whisper()

    def ensure_loaded(self) -> None:
        if self.uses_whisper():
            WhisperASR.preload()
            return
        if self.should_warmup_local_model():
            SherpaASR._ensure_loaded()

    def asr(self, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if self.uses_doubao():
            return DoubaoASR.asr(pcm_bytes, sample_rate=sample_rate)
        if self.uses_whisper():
            return WhisperASR.asr(pcm_bytes, sample_rate=sample_rate)
        return SherpaASR.asr(pcm_bytes, sample_rate=sample_rate)


ASRService = _ASRService()
