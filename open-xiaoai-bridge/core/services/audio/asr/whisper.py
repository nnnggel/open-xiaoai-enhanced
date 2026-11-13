"""Local Whisper ASR (faster-whisper / CTranslate2).

Used as an alternative to the bundled sherpa-onnx models: noticeably better
on far-field short Chinese utterances, at the cost of a heavier model load.
The model is loaded lazily and kept in memory.
"""

import threading

import numpy as np

from core.utils.config import ConfigManager
from core.utils.logger import logger

_lock = threading.Lock()
_model = None
_model_key = None


def _load(model_name: str, compute_type: str):
    global _model, _model_key
    from faster_whisper import WhisperModel

    key = (model_name, compute_type)
    if _model is not None and _model_key == key:
        return _model
    with _lock:
        if _model is None or _model_key != key:
            logger.info(
                f"加载 Whisper 模型 {model_name} ({compute_type})...",
                module="ASR",
            )
            _model = WhisperModel(
                model_name,
                device="cpu",
                compute_type=compute_type,
                download_root=str(
                    __import__("pathlib").Path.home() / ".cache" / "whisper"
                ),
            )
            _model_key = key
    return _model


class WhisperASR:
    @classmethod
    def _cfg(cls) -> dict:
        return ConfigManager.instance().get_app_config("asr.whisper", {}) or {}

    @classmethod
    def preload(cls) -> None:
        cfg = cls._cfg()
        _load(cfg.get("model", "small"), cfg.get("compute_type", "int8"))

    @classmethod
    def asr(cls, pcm_bytes: bytes, sample_rate: int = 16000) -> str:
        if not pcm_bytes:
            return ""
        cfg = cls._cfg()
        model = _load(
            cfg.get("model", "small"),
            cfg.get("compute_type", "int8"),
        )
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        # 防削顶：峰值过高降回 0.9
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        if peak > 0.95:
            audio = audio * (0.9 / peak)
        # 掐掉首尾静音，缩短识别输入（尤其能减少尾部长静默的耗时）
        thr = 0.04
        nz = np.where(np.abs(audio) > thr)[0]
        if nz.size:
            head = int(0.3 * 16000)
            tail = int(0.3 * 16000)
            audio = audio[max(0, nz[0] - head) : min(len(audio), nz[-1] + tail)]
        if sample_rate != 16000:
            step = max(1, int(sample_rate / 16000))
            audio = audio[::step]
        segments, _info = model.transcribe(
            audio,
            language=cfg.get("language", "zh"),
            beam_size=int(cfg.get("beam_size", 1)),
            vad_filter=False,
            condition_on_previous_text=False,
        )
        return "".join(segment.text for segment in segments).strip()
