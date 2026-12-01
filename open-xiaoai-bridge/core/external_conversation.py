"""External backend continuous conversation controller.

After a custom wake word triggers wakeup, this module drives either:
  - local VAD -> ASR -> backend -> TTS
  - XiaoAI native ASR -> backend -> TTS

The selected input path runs independently of the XiaoZhi session state
machine.

Key design decisions:
  - Uses per-session asyncio.Future objects so it never conflicts with the
    XiaoZhi wakeup session state machine.
  - Never calls abort_xiaoai() (which would break the FileMonitor).
  - TTS playback is blocking (awaited), so the next listening round
    only starts after the response has finished playing.
"""

import asyncio
import os

import numpy as np

import open_xiaoai_server

from core.ref import get_speaker, get_vad
from core.utils.config import ConfigManager

_NOTIFY_SOUND_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets", "sounds", "tts_notify.mp3",
)

_SEND_SOUND_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "assets", "sounds", "send_notify.mp3",
)

def _load_notify_sound() -> bytes | None:
    """Decode tts_notify.mp3 to PCM at startup."""
    if not os.path.isfile(_NOTIFY_SOUND_PATH):
        return None
    try:
        with open(_NOTIFY_SOUND_PATH, "rb") as f:
            mp3_data = f.read()
        return open_xiaoai_server.decode_audio(mp3_data, format="mp3", sample_rate=24000)
    except Exception:
        return None

def _load_send_sound() -> bytes | None:
    """Decode send_notify.mp3 to PCM at startup."""
    if not os.path.isfile(_SEND_SOUND_PATH):
        return None
    try:
        with open(_SEND_SOUND_PATH, "rb") as f:
            mp3_data = f.read()
        return open_xiaoai_server.decode_audio(mp3_data, format="mp3", sample_rate=24000)
    except Exception:
        return None

_NOTIFY_PCM = _load_notify_sound()
_SEND_PCM = _load_send_sound()
from core.utils.logger import logger


class ExternalConversationController:
    """Manages multi-turn conversation for an external backend."""

    LOCAL_ASR_INPUT = "local_asr"
    XIAOAI_ASR_INPUT = "xiaoai_asr"
    XIAOAI_ASR_TIMEOUT = "__timeout__"
    CONFIG_PREFIX = "openclaw"
    BACKEND_NAME = "OpenClaw"
    LOG_MODULE = "OpenClaw Conv"
    WAKEUP_SOURCE = "openclaw"
    MANAGER = None

    def __init__(self):
        self.config = ConfigManager.instance()
        if self.MANAGER is None:
            raise RuntimeError("MANAGER must be set by subclass")
        self.backend = self.MANAGER
        self.active = False

        # Per-session asyncio.Future used to receive VAD events
        self._vad_future: asyncio.Future | None = None
        # Per-session asyncio.Future used to receive XiaoAI native ASR results
        self._xiaoai_asr_future: asyncio.Future | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        # Playback token for the current TTS session
        self._playback_token: int | None = None
        # 持续运行的音频读取器（环形缓冲），避免每个句子的开头被截断
        self._asr_stream = None
        self._asr_reader_task: asyncio.Task | None = None
        self._asr_buf: list[bytes] = []
        self._asr_frame = 512  # 32ms @16k
        self._asr_max_frames = int(25 * 16000 / 512)

    # ---- config helpers ----

    def _cfg(self, key: str, default=None):
        return self.config.get_app_config(f"{self.CONFIG_PREFIX}.{key}", default)

    @property
    def exit_keywords(self) -> list[str]:
        return self._cfg("exit_keywords", ["退出", "停止", "再见"])

    @property
    def barge_in_enabled(self) -> bool:
        return bool(self.config.get_app_config("barge_in.enabled", True))

    @property
    def timeout(self) -> int:
        return int(self.config.get_app_config("wakeup.timeout", 20))

    @property
    def input_mode(self) -> str:
        mode = self._cfg("input_mode", self.LOCAL_ASR_INPUT)
        if not isinstance(mode, str):
            return self.LOCAL_ASR_INPUT
        normalized = mode.strip().lower()
        if normalized in {self.LOCAL_ASR_INPUT, self.XIAOAI_ASR_INPUT}:
            return normalized
        logger.warning(
            f"Unknown {self.CONFIG_PREFIX}.input_mode={mode!r}, fallback to {self.LOCAL_ASR_INPUT}",
            module=self.LOG_MODULE,
        )
        return self.LOCAL_ASR_INPUT

    def uses_xiaoai_asr(self) -> bool:
        return self.input_mode == self.XIAOAI_ASR_INPUT

    # ---- public API ----

    def is_active(self) -> bool:
        return self.active

    async def start(self):
        """Enter OpenClaw conversation mode."""
        if self.active:
            logger.warning(f"[{self.LOG_MODULE}] Already active, ignoring start()")
            return
        self.active = True
        self._loop = asyncio.get_running_loop()

        logger.info(f"🎙️ 进入 {self.BACKEND_NAME} 连续对话模式", module=self.LOG_MODULE)

        try:
            await self._conversation_loop()
        except Exception as exc:
            import traceback
            logger.error(
                f"Conversation loop error: {type(exc).__name__}: {exc}\n"
                f"{traceback.format_exc()}",
                module=self.LOG_MODULE,
            )
        finally:
            self.stop()

    def stop(self):
        """Exit conversation mode and clean up."""
        if not self.active:
            return
        self.active = False
        self._cancel_vad_future()
        self._cancel_xiaoai_asr_future()
        self._stop_asr_reader()
        if self._playback_token is not None:
            open_xiaoai_server.stop_tts_playback(self._playback_token)
            self._playback_token = None
        if self.uses_xiaoai_asr():
            speaker = get_speaker()
            if speaker and self._loop:
                try:
                    asyncio.run_coroutine_threadsafe(
                        speaker.wake_up(awake=False),
                        self._loop,
                    )
                except Exception as exc:
                    logger.debug(
                        f"Failed to stop XiaoAI native listening: {exc}",
                        module=self.LOG_MODULE,
                    )
        logger.info(f"👋 退出 {self.BACKEND_NAME} 连续对话模式", module=self.LOG_MODULE)

    # ---- conversation loop ----

    async def _conversation_loop(self):
        """Run VAD -> ASR -> backend -> TTS turns until exit."""

        # 先开读取器和录音，再放提示音：提示音期间麦克风仍收音，
        # 这样用户一开口，开头音节不会被截断。
        self._audio_revive_left = 2
        self._ensure_asr_reader()
        await self._start_recording()
        # 确认音频真的在流（设备端 arecord 有时会卡住，导致整轮静默超时）
        if not await self._ensure_audio_flow():
            logger.warning(
                "录音启动后仍收不到音频，本轮可能无效", module=self.LOG_MODULE
            )
        await self._play_notify()
        logger.debug("Ready to listen", module=self.LOG_MODULE)

        while self.active:
            if self.uses_xiaoai_asr():
                result = await self._run_one_turn_with_xiaoai_asr()
            else:
                result = await self._run_one_turn_with_local_asr()
            if result in ("exit", "timeout"):
                if self.uses_xiaoai_asr():
                    await self._stop_xiaoai_native_listening()
                await self._call_after_wakeup(reason=result)
                break
            elif result == "error":
                break

    async def _run_one_turn_with_local_asr(self) -> str:
        """Execute a single conversation turn.

        Returns:
            "continue" - turn completed, loop to next
            "exit"     - user said an exit keyword
            "timeout"  - no speech detected within timeout
            "error"    - unrecoverable error
        """
        vad = get_vad()
        if not vad:
            logger.error("VAD not available", module=self.LOG_MODULE)
            return "error"

        # 1. Start listening for speech (recording is already active)
        speech_bytes = await self._wait_for_speech(vad)
        if speech_bytes is None:
            return "timeout"

        self._audio_revive_left = 2
        # 收声后立刻给反馈音（在识别前），避免用户以为没听到
        await self._play_send_sound()

        logger.debug(
            f"Got speech buffer: {len(speech_bytes)} bytes",
            module=self.LOG_MODULE,
        )

        # 2. ASR: convert speech to text
        from core.services.audio.asr import ASRService

        _peak, _rms, _clip = self._audio_stats(speech_bytes)
        logger.info(
            f"ASR 输入 {len(speech_bytes)} 字节 ≈ {len(speech_bytes) / 32000:.2f}s"
            f"（峰值 {_peak:.3f}, RMS {_rms:.3f}, 削顶 {_clip*100:.1f}%）",
            module=self.LOG_MODULE,
        )
        t_turn = self._loop.time()
        text = ASRService.asr(speech_bytes, sample_rate=16000)
        asr_elapsed = self._loop.time() - t_turn
        logger.info(
            f"⏱️ ASR 耗时 {asr_elapsed:.2f}s（输入 {len(speech_bytes)/32000:.2f}s）",
            module=self.LOG_MODULE,
        )
        if not text:
            # 识别为空：记录音频特征并落盘样本，便于排查「说了话却被判静音」。
            dur = len(speech_bytes) / 32000
            peak, rms, clip = self._audio_stats(speech_bytes)
            logger.warning(
                f"ASR 返回空（音频 {dur:.2f}s, 峰值 {peak:.3f}, RMS {rms:.3f}, 削顶 {clip*100:.1f}%）",
                module=self.LOG_MODULE,
            )
            self._dump_debug_audio(speech_bytes)
            # 有实质音频却识别不出 -> 明确告诉用户，别让他干等到超时退出
            if dur >= 2.0:
                try:
                    await self._stop_recording()
                    await self._play_tts("没听清，你再说一遍")
                    await self._start_recording()
                    await self._play_notify()
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"retry prompt failed: {exc}", module=self.LOG_MODULE)
            return "continue"

        # 3. Check exit keywords
        for kw in self.exit_keywords:
            if kw in text:
                logger.info(f"Exit keyword: {kw}", module=self.LOG_MODULE)
                return "exit"

        # 4. Send to backend and wait for response
        full_text = text
        if self.backend._rule_prompt:
            full_text = text + "\n" + self.backend._rule_prompt
        # 先发出请求（不阻塞等回复），立即播"咻"给用户即时反馈，再等回复
        # 注意：直接用 _send_and_track 而非 send(wait_response=False)，
        # 后者会立即清掉 Future，导致后续 _wait_response 拿不到回复
        t_llm = self._loop.time()
        # text 是 ASR 原始识别文本；full_text 可能附加了 rule_prompt 内部指令。
        # 传 raw_text，让对话历史/长期记忆只记用户真正说的话。
        run_id = await self.backend._send_and_track(full_text, raw_text=text)
        response = await self.backend._wait_response(run_id) if run_id else None
        llm_elapsed = self._loop.time() - t_llm
        if response is None:
            logger.warning(f"No response from {self.BACKEND_NAME}", module=self.LOG_MODULE)
            speaker = get_speaker()
            if speaker:
                await speaker.play(text="抱歉，我没有收到回复")
            return "continue"
        logger.info(
            f"⏱️ LLM 耗时 {llm_elapsed:.2f}s（回复 {len(str(response))} 字）",
            module=self.LOG_MODULE,
        )

        # 5. 播放回复。开启 barge-in 时麦克风保持录音，检测到用户说话立刻掐断播报，
        #    然后直接回到监听（用户不必再说唤醒词，也不用等播完）。
        if self.barge_in_enabled:
            interrupted = await self._play_tts_with_barge_in(str(response))
            if interrupted:
                logger.info("🖐️ 用户插话，已打断播报，继续监听", module=self.LOG_MODULE)
                return "continue"
            await self._play_notify()
            await self._wait_for_silence(vad)
            return "continue"

        await self._stop_recording()
        t_tts = self._loop.time()
        await self._play_tts(str(response))
        tts_elapsed = self._loop.time() - t_tts
        logger.info(
            f"⏱️ TTS 耗时 {tts_elapsed:.2f}s（合成+下载+播放）",
            module=self.LOG_MODULE,
        )
        await self._start_recording()
        await self._play_notify()
        logger.debug("Recording started, waiting for silence...", module=self.LOG_MODULE)
        await self._wait_for_silence(vad)
        logger.debug("Ready to listen", module=self.LOG_MODULE)

        return "continue"

    async def _run_one_turn_with_xiaoai_asr(self) -> str:
        """Execute a single conversation turn using XiaoAI native ASR."""
        text = await self._wait_for_xiaoai_asr_text()
        if text is None:
            logger.debug("XiaoAI native ASR turn timed out", module=self.LOG_MODULE)
            return "timeout"

        for kw in self.exit_keywords:
            if kw in text:
                logger.info(f"Exit keyword: {kw}", module=self.LOG_MODULE)
                return "exit"

        full_text = text
        if self.backend._rule_prompt:
            full_text = text + "\n" + self.backend._rule_prompt
        response = await self.backend.send(full_text, wait_response=True)
        if response is None:
            logger.warning(f"No response from {self.BACKEND_NAME}", module=self.LOG_MODULE)
            speaker = get_speaker()
            if speaker:
                await speaker.play(text="抱歉，我没有收到回复")
            return "continue"

        await self._stop_recording()
        await self._play_tts(str(response))
        await self._play_notify()
        await self._start_recording()
        logger.debug("Ready for next XiaoAI native ASR round", module=self.LOG_MODULE)
        return "continue"

    # ---- VAD integration ----

    def _ensure_asr_reader(self):
        """Create a persistent audio reader (ring buffer) if not running."""
        if self._asr_reader_task is not None and not self._asr_reader_task.done():
            return
        from core.services.audio.stream import MyAudio

        audio = MyAudio.create()
        self._asr_stream = audio.open(
            format=1, channels=1, rate=16000, input=True,
            frames_per_buffer=self._asr_frame, start=True,
        )
        self._asr_buf = []

        async def _reader():
            while True:
                chunk = self._asr_stream.read(self._asr_frame)
                if not chunk:
                    await asyncio.sleep(0.01)
                    continue
                self._asr_buf.append(chunk)
                if len(self._asr_buf) > self._asr_max_frames:
                    del self._asr_buf[: len(self._asr_buf) - self._asr_max_frames]
                await asyncio.sleep(0.005)

        self._asr_reader_task = asyncio.create_task(_reader())

    def _stop_asr_reader(self):
        if self._asr_reader_task is not None:
            self._asr_reader_task.cancel()
            self._asr_reader_task = None
        if self._asr_stream is not None:
            try:
                self._asr_stream.close()
            except Exception:
                pass
            self._asr_stream = None
        self._asr_buf = []

    async def _ensure_audio_flow(
        self, wait: float = 0.8, retries: int = 3, escalate: bool = True
    ) -> bool:
        """确认麦克风音频真的在流；没在流就重发 start_recording。

        背景：设备端 arecord 偶发卡死（进程还在、但不再推音频），表现为
        用户说话却一直检测不到语音，最终静默超时退出。重发启动指令通常能
        恢复，比重启服务或拔电源轻得多。
        """
        for attempt in range(retries + 1):
            before = sum(len(c) for c in self._asr_buf)
            await asyncio.sleep(wait)
            after = sum(len(c) for c in self._asr_buf)
            if after > before:
                if attempt:
                    logger.info(
                        f"重发 start_recording 后音频恢复（第 {attempt} 次重试）",
                        module=self.LOG_MODULE,
                    )
                return True
            if attempt < retries:
                logger.warning(
                    f"收不到音频，重发 start_recording（第 {attempt + 1}/{retries} 次）",
                    module=self.LOG_MODULE,
                )
                await self._start_recording()

        # 重发指令无效：客户端进程可能已停止推流但状态卡在「录音中」，
        # 此时 start_recording 是空操作。杀掉 client 让 init.sh 守护循环
        # 在 5 秒内拉起一个全新进程（等价于用户拔电源，但快得多）。
        if not escalate:
            return False
        try:
            logger.warning(
                "重发录音指令无效，重启设备端 client 进程（守护 5s 内拉起）",
                module=self.LOG_MODULE,
            )
            import open_xiaoai_server

            await open_xiaoai_server.run_shell("killall client", 3000)
            await asyncio.sleep(7.0)
            return await self._ensure_audio_flow(wait=0.8, retries=1, escalate=False)
        except Exception as exc:  # noqa: BLE001
            logger.error(f"重启设备端 client 失败: {exc}", module=self.LOG_MODULE)
            return False

    async def _wait_for_speech(self, vad) -> bytes | None:
        """Wait for one utterance, slicing it out of the persistent ring buffer.

        VAD only supplies the timing events; audio is read continuously from
        the global stream, so the very first syllable is never lost.
        """
        from core.wakeup_session import EventManager

        frame = self._asr_frame
        # 预卷：VAD 判定 speech 有 150ms 起步延迟，且「说」这类清辅音
        # 开头会被 silero 判成静音，触发点更晚。预留 2.0s，确保第一音节
        # 也落在 ring buffer 内，再由 ASR 侧的静音裁剪把多余头部去掉。
        pre_roll_frames = int(2.0 * 16000 / frame)

        buf = self._asr_buf
        start_idx = [-1]
        fut = self._loop.create_future()
        self._vad_future = fut

        def _on_speech(_buffer: bytes):
            if start_idx[0] < 0:
                start_idx[0] = max(0, len(buf) - pre_roll_frames)
            # 切到静音检测，等用户说完
            vad.resume("silence")

        def _on_silence():
            if fut.done():
                return
            start = start_idx[0] if start_idx[0] >= 0 else 0
            data = b"".join(buf[start:])
            self._loop.call_soon_threadsafe(fut.set_result, data)

        original_on_speech = EventManager.on_speech
        original_on_silence = EventManager.on_silence
        EventManager.on_speech = _on_speech
        EventManager.on_silence = _on_silence

        try:
            vad.resume("speech")
            return await asyncio.wait_for(fut, timeout=self.timeout)
        except asyncio.TimeoutError:
            # 超时说明 VAD 没触发。打印缓冲区和 VAD 状态，区分三种可能：
            #   缓冲区没数据      -> 音频根本没送上来（设备/连接问题）
            #   有数据但峰值极低  -> 收音太小（增益/麦克风问题）
            #   有数据且峰值正常  -> VAD 状态或阈值问题
            total = sum(len(c) for c in buf)
            dur = total / 32000
            peak, rms, clip = self._audio_stats(b"".join(buf)) if total else (0.0, 0.0, 0.0)
            logger.warning(
                f"VAD 超时未检测到语音：缓冲区 {dur:.2f}s（峰值 {peak:.3f}, "
                f"RMS {rms:.3f}, 削顶 {clip*100:.1f}%）, "
                f"vad.paused={getattr(vad, 'paused', '?')}, "
                f"vad.target={getattr(vad, 'target', '?')}, "
                f"vad.threshold={getattr(vad, 'threshold', '?')}",
                module=self.LOG_MODULE,
            )
            vad.pause()
            # 语音已经开始（on_speech 已触发，start_idx 有值），只是迟迟等不到
            # 静音收尾（环境噪音大、或用户停顿短）。这段音频就是用户说的话，
            # 强制截断送去识别，不要白白丢掉再播「溜了溜了」。
            if start_idx[0] >= 0:
                data = b"".join(buf[start_idx[0]:])
                max_bytes = 12 * 32000  # 最多 12 秒，避免把整段噪音送进去
                if len(data) > max_bytes:
                    data = data[-max_bytes:]
                logger.warning(
                    f"语音未收尾（vad.target={getattr(vad, 'target', '?')}），"
                    f"强制截断 {len(data)/32000:.2f}s 送识别",
                    module=self.LOG_MODULE,
                )
                return data
            # 缓冲区完全没数据 = 音频根本没上来（设备端卡住），
            # 重发录音指令后继续等，不要让用户白等一轮"溜了溜了"。
            if total == 0 and getattr(self, "_audio_revive_left", 2) > 0:
                self._audio_revive_left = getattr(self, "_audio_revive_left", 2) - 1
                logger.warning(
                    f"音频未送达，重发 start_recording 后重新等待"
                    f"（剩余自愈次数 {self._audio_revive_left}）",
                    module=self.LOG_MODULE,
                )
                await self._start_recording()
                await asyncio.sleep(0.8)
                return "continue"
            return None
        finally:
            EventManager.on_speech = original_on_speech
            EventManager.on_silence = original_on_silence
            self._vad_future = None

    def _cancel_vad_future(self):
        """Cancel any pending VAD future."""
        if self._vad_future and not self._vad_future.done():
            self._loop.call_soon_threadsafe(self._vad_future.cancel)
        self._vad_future = None

    async def _wait_for_xiaoai_asr_text(self) -> str | None:
        """Wake XiaoAI and wait for a final native ASR result."""
        speaker = get_speaker()
        if not speaker:
            logger.error("Speaker not available", module=self.LOG_MODULE)
            return None

        deadline = self._loop.time() + self.timeout
        while self.active:
            remaining = deadline - self._loop.time()
            if remaining <= 0:
                logger.info("XiaoAI native ASR hit outer wait timeout", module=self.LOG_MODULE)
                return None

            self._xiaoai_asr_future = self._loop.create_future()
            try:
                wait_seconds = max(0.1, remaining)
                logger.debug(
                    f"Triggering XiaoAI native ASR, waiting up to {wait_seconds:.1f}s",
                    module=self.LOG_MODULE,
                )
                await speaker.wake_up(awake=True, silent=True)
                result = await asyncio.wait_for(
                    self._xiaoai_asr_future,
                    timeout=wait_seconds,
                )
                if result == self.XIAOAI_ASR_TIMEOUT:
                    logger.debug(
                        "XiaoAI native ASR ended without speech (native timeout), retrying",
                        module=self.LOG_MODULE,
                    )
                    continue
                return result
            except asyncio.TimeoutError:
                logger.info("XiaoAI native ASR hit outer wait timeout", module=self.LOG_MODULE)
                return None
            finally:
                self._xiaoai_asr_future = None

        return None

    def consume_xiaoai_recognize_result(
        self,
        dialog_id: str,
        text: str,
        is_final,
        is_vad_begin,
    ) -> bool:
        """Consume XiaoAI native ASR events while the backend is waiting."""
        if not (
            self.active
            and self.uses_xiaoai_asr()
            and self._xiaoai_asr_future
        ):
            return False

        normalized_text = text.strip() if isinstance(text, str) else ""
        if not is_final:
            logger.debug(
                f"Ignoring partial XiaoAI ASR result: {normalized_text}",
                module=self.LOG_MODULE,
            )
            return True

        # Silent wakeup may emit an empty final marker before real speech starts.
        if not normalized_text and is_vad_begin is False:
            logger.debug("Ignoring XiaoAI wake marker for native ASR", module=self.LOG_MODULE)
            return True

        if normalized_text:
            logger.debug(f"XiaoAI native ASR recognized: {normalized_text}", module=self.LOG_MODULE)
            self._resolve_xiaoai_asr_future(normalized_text)
            return True

        logger.debug(
            "XiaoAI native ASR received empty final result",
            module=self.LOG_MODULE,
        )
        self._resolve_xiaoai_asr_future(self.XIAOAI_ASR_TIMEOUT)
        return True

    def _resolve_xiaoai_asr_future(self, text: str):
        """Resolve the pending XiaoAI ASR future on the owner loop."""
        if self._xiaoai_asr_future and not self._xiaoai_asr_future.done():
            self._loop.call_soon_threadsafe(self._xiaoai_asr_future.set_result, text)

    def _cancel_xiaoai_asr_future(self):
        """Cancel any pending XiaoAI ASR future."""
        if self._xiaoai_asr_future and not self._xiaoai_asr_future.done():
            self._loop.call_soon_threadsafe(self._xiaoai_asr_future.cancel)
        self._xiaoai_asr_future = None

    async def _stop_xiaoai_native_listening(self):
        """Exit XiaoAI native listening before playing the goodbye prompt."""
        speaker = get_speaker()
        if not speaker:
            return
        try:
            await speaker.stop_device_audio()
            await speaker.wake_up(awake=False)
            await asyncio.sleep(0.15)
        except Exception as exc:
            logger.debug(
                f"Failed to stop XiaoAI native listening: {exc}",
                module=self.LOG_MODULE,
            )

    async def _wait_for_silence(self, vad):
        """Wait until the environment is silent before starting to listen.

        Uses VAD silence detection to confirm the speaker has stopped playing.
        If speech is detected (e.g. TTS tail), keeps retrying silence detection.
        """
        from core.wakeup_session import EventManager

        future = self._loop.create_future()
        original_on_silence = EventManager.on_silence
        original_on_speech = EventManager.on_speech

        def _on_silence():
            if not future.done():
                self._loop.call_soon_threadsafe(future.set_result, True)

        def _on_speech(_speech_buffer: bytes):
            # Still hearing sound — switch back to silence detection
            vad.resume("silence")

        EventManager.on_silence = _on_silence
        EventManager.on_speech = _on_speech
        try:
            vad.resume("silence")
            await asyncio.wait_for(future, timeout=1)
        except asyncio.TimeoutError:
            vad.pause()
        finally:
            EventManager.on_speech = original_on_speech
            EventManager.on_silence = original_on_silence

    # ---- Recording control (physical mute/unmute via remote arecord) ----

    async def _stop_recording(self):
        """Kill the remote arecord process so the mic doesn't pick up TTS."""
        try:
            await open_xiaoai_server.stop_recording()
            logger.debug("Recording stopped", module=self.LOG_MODULE)
        except Exception as exc:
            logger.debug(f"stop_recording error: {exc}", module=self.LOG_MODULE)

    async def _start_recording(self):
        """Restart the remote arecord process to resume mic input."""
        try:
            await open_xiaoai_server.start_recording()
            logger.debug("Recording started", module=self.LOG_MODULE)
        except Exception as exc:
            logger.debug(f"start_recording error: {exc}", module=self.LOG_MODULE)

    # ---- TTS ----

    async def _play_tts_with_barge_in(self, text: str) -> bool:
        """播放 TTS 的同时监听麦克风，检测到用户说话就掐断播放。

        返回 True 表示被用户打断；False 表示正常播完。
        """
        from core.services.audio.stream import MyAudio

        threshold = float(self.config.get_app_config("barge_in.rms_threshold", 1200))
        need_frames = int(self.config.get_app_config("barge_in.frames", 8))
        grace = float(self.config.get_app_config("barge_in.grace_ms", 500)) / 1000.0

        audio = MyAudio.create()
        stream = audio.open(
            format=1, channels=1, rate=16000, input=True,
            frames_per_buffer=512, start=True,
        )

        play_task = asyncio.create_task(self._play_tts(text))
        started = self._loop.time()
        hits = 0
        interrupted = False
        peak = 0.0
        try:
            while not play_task.done():
                data = stream.read(512)
                if not data:
                    await asyncio.sleep(0.02)
                    continue
                arr = np.frombuffer(data, dtype=np.int16)
                if arr.size:
                    rms = float(np.sqrt(np.mean(arr.astype(np.float32) ** 2)))
                    peak = max(peak, rms)
                    if self._loop.time() - started >= grace:
                        if rms >= threshold:
                            hits += 1
                            if hits >= need_frames:
                                interrupted = True
                                logger.info(
                                    f"检测到用户说话 rms={rms:.0f} (peak={peak:.0f}, 阈值={threshold:.0f})",
                                    module=self.LOG_MODULE,
                                )
                                speaker = get_speaker()
                                if speaker:
                                    await speaker.stop_device_audio()
                                break
                        else:
                            hits = 0
                await asyncio.sleep(0.01)
        finally:
            try:
                stream.close()
            except Exception:
                pass

        if not interrupted:
            try:
                await asyncio.wait_for(play_task, timeout=30)
            except Exception:
                play_task.cancel()
        else:
            try:
                await asyncio.wait_for(play_task, timeout=3)
            except Exception:
                play_task.cancel()
            logger.debug(f"barge-in peak rms={peak:.0f}", module=self.LOG_MODULE)
        return interrupted

    async def _play_tts(self, text: str):
        """Play text via Doubao TTS (blocks until playback finishes)."""
        self._playback_token = open_xiaoai_server.begin_playback_session()
        try:
            await self.backend._play_response_with_tts(
                text,
                tts_speaker=self.backend.get_tts_speaker_for_session_key(),
                playback_token=self._playback_token,
            )
        except Exception as exc:
            logger.error(
                f"TTS playback error: {exc}",
                module=self.LOG_MODULE,
            )
            speaker = get_speaker()
            if speaker:
                await speaker.play(text=text)
        finally:
            self._playback_token = None

    async def _play_notify(self):
        """Play the listening-ready notification sound via PCM buffer."""
        if not _NOTIFY_PCM:
            return
        speaker = get_speaker()
        if speaker:
            try:
                await speaker.play(buffer=_NOTIFY_PCM)
                # Wait for playback to finish: PCM is int16 at 24000Hz
                duration = len(_NOTIFY_PCM) / (24000 * 2)
                await asyncio.sleep(duration)
            except Exception as exc:
                logger.debug(f"Notify sound error: {exc}", module=self.LOG_MODULE)

    async def _play_send_sound(self):
        """Play the send notification before waiting for backend response."""
        if not _SEND_PCM:
            return
        speaker = get_speaker()
        if speaker:
            try:
                await speaker.play(buffer=_SEND_PCM)
                # 等待播放完成：PCM 为 int16，24000Hz
                duration = len(_SEND_PCM) / (24000 * 2)
                await asyncio.sleep(duration)
            except Exception as exc:
                logger.debug(f"Send sound error: {exc}", module=self.LOG_MODULE)

    @staticmethod
    def _audio_stats(pcm: bytes) -> tuple[float, float, float]:
        """返回 (峰值, RMS, 削顶比例)，均归一化到 0-1。

        削顶比例 = 贴近满幅的样本占比。该设备麦克风增益偏高，原始音频常已
        满幅，削顶会造成语音失真、影响识别，因此单独统计以便判断。
        """
        try:
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            if not arr.size:
                return 0.0, 0.0, 0.0
            peak = float(np.abs(arr).max())
            rms = float(np.sqrt(np.mean(arr ** 2)))
            clip = float(np.mean(np.abs(arr) >= peak * 0.999)) if peak > 0 else 0.0
            return peak, rms, clip
        except Exception:
            return 0.0, 0.0, 0.0

    @staticmethod
    def _dump_debug_audio(pcm: bytes, keep: int = 20) -> None:
        """把识别为空的音频存到 ~/.cache，方便事后分析（自动轮转，只留最近 keep 个）。"""
        try:
            import time as _t
            import wave
            from pathlib import Path

            d = Path.home() / ".cache" / "open-xiaoai-bridge" / "asr-empty"
            d.mkdir(parents=True, exist_ok=True)
            files = sorted(d.glob("*.wav"))
            for old_f in files[: max(0, len(files) - keep + 1)]:
                try:
                    old_f.unlink()
                except OSError:
                    pass
            out = d / f"{_t.strftime('%Y%m%d-%H%M%S')}.wav"
            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(pcm)
        except Exception:
            pass

    async def _call_after_wakeup(self, reason: str | None = None):
        """Call the user-defined after_wakeup hook.

        The hook is user-supplied config; guard it so a bug in the callback
        (e.g. an IndexError while parsing session_key) never tears down the
        conversation exit flow.
        """
        after_wakeup = self.config.get_app_config("wakeup.after_wakeup")
        if after_wakeup:
            speaker = get_speaker()
            if speaker:
                try:
                    await after_wakeup(
                        speaker,
                        source=self.WAKEUP_SOURCE,
                        session_key=self.backend._session_key,
                        reason=reason,
                    )
                except Exception as exc:
                    import traceback
                    logger.error(
                        f"after_wakeup hook error: {type(exc).__name__}: {exc}\n"
                        f"{traceback.format_exc()}",
                        module=self.LOG_MODULE,
                    )
