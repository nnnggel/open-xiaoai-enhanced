"""Doubao (Seed) TTS 2.0 streaming provider — HTTP chunked API v3.

Uses the new API-key auth:
    POST https://openspeech.bytedance.com/api/v3/tts/unidirectional
    X-Api-Key: <key>
    X-Api-Resource-Id: seed-tts-2.0

Audio chunks (base64 PCM) are pushed to the speaker as they arrive, so the
first sound starts before the whole sentence is synthesized.
"""

import asyncio
import base64
import json
import os
import uuid
from pathlib import Path

import aiohttp

import open_xiaoai_server
from core.utils.config import ConfigManager
from core.utils.logger import logger

URL = "https://openspeech.bytedance.com/api/v3/tts/unidirectional"
DEFAULT_SPEAKER = "zh_female_vv_uranus_bigtts"


def _auto_base_url() -> str:
    """探测本机在局域网内的 IP，作为音箱下载 TTS WAV 的地址。

    优先用 config 里显式配置的 tts.doubao_v3.public_base_url；
    未配置时用 UDP 路由探测本机出口 IP（音箱与本机同一局域网时即为此 IP）。
    """
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return f"http://{s.getsockname()[0]}:9092"
    except Exception:
        return "http://127.0.0.1:9092"
    finally:
        s.close()


def _config() -> dict:
    return ConfigManager.instance().get_app_config("tts.doubao_v3", {}) or {}


class DoubaoV3TTS:
    @classmethod
    async def play(cls, text: str, tts_speaker: str | None = None) -> None:
        cfg = _config()
        api_key = (cfg.get("api_key") or "").strip()
        if not api_key:
            raise RuntimeError("tts.doubao_v3.api_key 未配置")

        speaker = tts_speaker or cfg.get("speaker") or DEFAULT_SPEAKER
        if speaker in ("xiaoai", "doubao_v3"):
            speaker = cfg.get("speaker") or DEFAULT_SPEAKER

        payload = {
            "req_params": {
                "text": text,
                "speaker": speaker,
                "audio_params": {
                    "format": "pcm",
                    "sample_rate": int(cfg.get("sample_rate", 24000)),
                },
                "speech_rate": int(cfg.get("speech_rate", 0)),
            }
        }
        headers = {
            "X-Api-Key": api_key,
            "X-Api-Resource-Id": cfg.get("resource_id", "seed-tts-2.0"),
            "X-Api-Request-Id": str(uuid.uuid4()),
            "Content-Type": "application/json",
        }

        sample_rate = int(cfg.get("sample_rate", 24000))
        # 先攒够 prebuffer 秒再开播，避免网络抖动导致播放断断续续
        prebuffer_bytes = int(float(cfg.get("prebuffer_seconds", 0.8)) * sample_rate * 2)
        total_bytes = 0
        pending = bytearray()
        playing = False
        first_chunk_at = None
        started = asyncio.get_event_loop().time()

        timeout = aiohttp.ClientTimeout(total=float(cfg.get("timeout", 60)))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(URL, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    body = (await resp.text())[:300]
                    raise RuntimeError(f"doubao_v3 HTTP {resp.status}: {body}")
                buf = b""
                async for raw in resp.content.iter_any():
                    buf += raw
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        code = obj.get("code")
                        # 20000000 = OK（成功）；流结束时也可能是该值但 data 为空
                        if code not in (0, 20000000, None):
                            raise RuntimeError(
                                f"doubao_v3 code={code} message={obj.get('message')}"
                            )
                        data = obj.get("data")
                        if not data:
                            continue
                        pcm = base64.b64decode(data)
                        if not pcm:
                            continue
                        if first_chunk_at is None:
                            first_chunk_at = asyncio.get_event_loop().time()
                            logger.info(
                                f"豆包2.0 首包 {first_chunk_at - started:.2f}s"
                                f"（speaker={speaker}）",
                                module="TTS",
                            )
                        total_bytes += len(pcm)
                        pending.extend(pcm)

        if not pending:
            return

        import numpy as np

        pcm = np.frombuffer(bytes(pending), dtype=np.int16).astype(np.float32)
        gain = float(cfg.get("output_gain", 2.2))
        if gain != 1.0:
            pcm = np.clip(pcm * gain, -32768, 32767)
        pcm_bytes = pcm.astype(np.int16).tobytes()

        # 落成 WAV 由设备下载后用 aplay 本地播放：没有网络抖动，不会断流
        import io
        import wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        wav_bytes = buf.getvalue()

        tts_dir = Path("/tmp/open-xiaoai-tts")
        tts_dir.mkdir(parents=True, exist_ok=True)
        name = f"{uuid.uuid4().hex}.wav"
        path = tts_dir / name
        path.write_bytes(wav_bytes)

        base = (cfg.get("public_base_url") or "").rstrip("/") or _auto_base_url()
        url = f"{base}/tts/{name}"
        cmd = (
            "wget -q -O /tmp/ttsplay.wav '" + url + "' && aplay -q /tmp/ttsplay.wav; "
            "rm -f /tmp/ttsplay.wav"
        )

        from core.ref import get_speaker

        speaker = get_speaker()
        if speaker is None:
            raise RuntimeError("speaker not ready")
        try:
            await speaker.run_shell(cmd, timeout=120000)
        finally:
            try:
                path.unlink()
            except OSError:
                pass
