import os
from pathlib import Path

from core.utils.env_config import get_env_config


def _secret_alias(primary: str, *aliases: str, default: str = "") -> str:
    """按顺序尝试多个键名，返回第一个非空值。

    用于密钥改名后的平滑过渡：新名优先，旧名兜底，并对旧名告警一次。
    """
    value = _secret(primary)
    if value:
        return value
    for alias in aliases:
        legacy = _secret(alias)
        if legacy:
            logger_warn(
                f"[Config] 密钥仍用旧名 {alias}，请改成 {primary}（下次启动仍可工作）"
            )
            return legacy
    return default


def logger_warn(msg: str) -> None:
    try:
        from core.utils.logger import logger

        logger.warning(msg, module="Config")
    except Exception:
        print(msg)


def _secret(name: str, default: str = "") -> str:
    """从 ~/.config/open-xiaoai-bridge/secrets.env 或环境变量读密钥。"""
    value = os.environ.get(name, "")
    if value:
        return value
    path = Path.home() / ".config" / "open-xiaoai-bridge" / "secrets.env"
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                return v.strip().strip('"').strip("'")
    except OSError:
        pass
    return default


# 每次唤醒生成独立 Session，对话互不干扰
# 适合以下场景：
#   - "提问 → 回答"式交互，不需要 Agent 记住上下文
#   - 长期使用同一 Session 导致 Agent 上下文窗口堆积过长，影响响应质量和速度
# def new_session_key():
#     return f"agent:main:session-{uuid.uuid4().hex[:8]}"


async def before_wakeup(speaker, text, source, app):
    """
    处理收到的用户消息，并决定是否唤醒 AI。

    参数：
        speaker : SpeakerManager，可调用 play/abort_xiaoai/wake_up 等方法
        text    : 识别到的文字内容
        source  : 唤醒来源
                    'kws'    — 本地关键词唤醒（用户说了唤醒词）
                    'xiaoai' — 小爱同学收到用户语音指令
        app     : MainApp 实例，可调用 send_to_openclaw / send_to_openai / send_to_qwenpaw 等方法

    返回值：
        "openclaw" — 进入 OpenClaw 连续对话流程
        "openai"   — 进入 OpenAI 兼容服务连续对话流程（例如 Hermes Agent API Server）
        "qwenpaw"  — 进入 QwenPaw 连续对话流程
        "xiaozhi"  — 进入小智 AI 流程
        None       — 不做额外处理（可在此自行调用 app.send_to_openclaw 等）

    ---
    动态切换 session_key：
        每次进入此函数前，框架会自动将 session_key 重置为配置文件中的默认值。
        如需路由到其他 Agent，在 return "openclaw" 之前调用：
            app.set_openclaw_session_key("agent:main:xxx")
        不调用则自动使用 openclaw.session_key 的默认值，无需手动重置。
    """
    if source == "kws":
        # 角色驱动路由：唤醒词由各角色自己持有（config.env 的 ROLE.<id> 第三段）。
        from core.role import load_roles, role_by_wakeword, session_key_for

        roles = load_roles()
        role_id = role_by_wakeword(text, roles)
        if role_id:
            app.set_openai_session_key(session_key_for(role_id))
            return "openai"
        return None

    if source == "xiaoai":
        # 小爱原生指令入口：兼容「召唤/呼叫/找/叫/让」+ 角色名，按角色路由
        from core.role import load_roles, session_key_for

        roles = load_roles()
        for role_id, spec in roles.items():
            name = str(spec.get("name") or "")
            if not name:
                continue
            summon = (f"召唤{name}", f"呼叫{name}", f"叫{name}",
                      f"找{name}", f"{name}在吗", f"让{name}")
            hit = next((k for k in summon if k in text), None)
            if hit:
                await speaker.abort_xiaoai()
                app.set_openai_session_key(session_key_for(role_id))
                stripped = text.replace(hit, "").strip()
                if stripped:
                    await app.send_to_openai_and_play_reply(stripped)
                    return None
                return "openai"
        return None


async def after_wakeup(speaker, source=None, session_key=None, reason=None):
    """
    退出唤醒状态

    - source: 退出来源
        - 'xiaozhi': 小智对话超时退出
        - 'openclaw': OpenClaw 连续对话退出
        - 'openai': OpenAI 兼容服务连续对话退出
        - 'qwenpaw': QwenPaw 连续对话退出
    - session_key: 当前 OpenClaw/OpenAI/QwenPaw 后端 session_key
        可据此区分是哪个 Agent 退出，例如播放不同的退出提示语
    - reason: 退出原因
        - 'exit'    用户说了退出词（主动让它退下）
        - 'timeout' 静默超时（它自己退下）
    """
    if source == "openclaw":
        # 示例：退出 OpenClaw 时播放服务端本地结束语
        # await speaker.play(server_file="/path/to/openclaw_bye.wav")

        # 示例：按 agentId 区分退出提示语
        # 所有后端的 session_key 已统一为 agent:<agentId>:<rest> 格式，第二段即 agentId。
        # 仍建议做越界防护，以兼容自定义的非标准 session_key。
        # parts = session_key.split(":") if session_key else []
        # agent_id = parts[1] if len(parts) > 1 else None
        # if agent_id == "assistant":
        #     await speaker.play(text="助手，再见")
        # elif agent_id == "xiaomei":
        #     await speaker.play(text="小美，再见")
        # else:
        #     await speaker.play(text="再见")
        await speaker.play(text="龙虾，再见")
    if source == "openai":
        # 区分两种退出：用户主动让它退下 vs 它自己静默超时退下
        bye_text = _env_cfg.get(
            "EXIT_TEXT_TIMEOUT" if reason == "timeout" else "EXIT_TEXT_KEYWORD",
            "溜了溜了" if reason == "timeout" else "好，我退下",
        )
        # 用豆包音色播报，避免和小爱原生音色混在一起
        try:
            from core.services.tts.router import TTSRouter

            await TTSRouter.play(
                bye_text,
                configured_provider="doubao_v3",
                tts_speaker="zh_male_kailangdidi_uranus_bigtts",
                log_prefix="Prompt",
            )
        except Exception:
            await speaker.play(text=bye_text)
    if source == "qwenpaw":
        await speaker.play(text="小爪，再见")
    if source == "xiaozhi":
        await speaker.play(text="小智，再见")

_env_cfg = get_env_config()


def _derive_wakewords() -> list[str]:
    """从角色定义汇总所有唤醒词，供 KWS 生成关键词文件。"""
    try:
        from core.role import all_wakewords, load_roles

        words = all_wakewords(load_roles())
        return words
    except Exception:
        return []


APP_CONFIG = {
    "wakeup": {
        # 唤醒词列表：从各角色的 ROLE.<id> 第三段汇总而来（不再单独配置）
        "keywords": _derive_wakewords(),
        # 静音多久后自动退出唤醒（秒）
        "timeout": _env_cfg.get_int("WAKEUP_TIMEOUT", 10),
        # 语音识别结果回调
        "before_wakeup": before_wakeup,
        # 退出唤醒时的提示语（设置为空可关闭）
        "after_wakeup": after_wakeup,
    },
    "kws": {
        # 唤醒词置信度加成（越高越难误触发，越低越灵敏）
        "keywords_score": _env_cfg.get_float("KWS_KEYWORDS_SCORE", 2.5),
        # 唤醒词检测阈值（越低越灵敏，越高越难触发）
        "keywords_threshold": _env_cfg.get_float("KWS_KEYWORDS_THRESHOLD", 0.12),
        # 唤醒词检测时的最小静默时长（ms），静默超过该时长则判定为说完
        "min_silence_duration": 480,
    },
    "vad": {
        # 语音检测阈值（0-1，越小越灵敏）
        "threshold": _env_cfg.get_float("VAD_THRESHOLD", 0.05),
        # 最小语音时长（ms）：越小越早触发 on_speech（保住开头音节），
        # 但太小会把咳嗽/杂音当语音。150ms 是中文单音节下限。
        "min_speech_duration": _env_cfg.get_int("VAD_MIN_SPEECH_DURATION", 150),
        # 最小静默时长（ms）
        "min_silence_duration": _env_cfg.get_int("VAD_MIN_SILENCE_DURATION", 1100),
    },
    "barge_in": {
        # 播报时是否允许"用户说话即打断"（实测该机型无有效 AEC，回声会误触发，默认关闭）
        "enabled": _env_cfg.get_bool("BARGE_IN_ENABLED", False),
        # 判定为说话的音量阈值（16bit RMS，麦克风已乘 gain）
        "rms_threshold": _env_cfg.get_float("BARGE_IN_RMS_THRESHOLD", 1200),
        # 连续多少帧（512 采样 ≈ 32ms/帧）超过阈值才判定打断
        "frames": _env_cfg.get_int("BARGE_IN_FRAMES", 8),
        # 播报开始后的保护期，避免提示音/TTS 起播被误判
        "grace_ms": _env_cfg.get_int("BARGE_IN_GRACE_MS", 500),
    },
    "audio_input": {
        # Input gain multiplier before VAD/KWS/ASR. Use 1.0 to disable.
        "gain": _env_cfg.get_float("AUDIO_INPUT_GAIN", 0.6),
    },
    "asr": {
        # 支持 "sense_voice"、"paraformer"、"fire_red_asr" 或 "doubao"
        "model": _env_cfg.get("ASR_MODEL", "doubao"),
        "whisper": {
            "model": "small",
            "compute_type": "int8",
            "language": "zh",
            "beam_size": 1,
        },
        # 是否优先使用 INT8 量化模型（仅本地模型生效）
        "int8": True,
        # 可选：显式指定 core/models/ 下的模型目录名（仅本地模型生效）
        # "model_dir": "",
        "doubao": {
            # "standard": 录音文件识别标准版，调用 /submit + /query
            # "flash": 录音文件极速版，调用 /recognize/flash
            "mode": _env_cfg.get("ASR_DOUBAO_MODE", "flash"),
            "api_key": _secret_alias("VOLC_API_KEY", "VOLC_TTS_API_KEY"),
            # 火山 X-Api-Resource-Id：
            # standard 可选：
            #   "volc.bigasr.auc"  - 豆包录音文件识别模型 1.0
            #   "volc.seedasr.auc" - 豆包录音文件识别模型 2.0
            # flash 可选：
            #   "volc.bigasr.auc_turbo" - 录音文件极速版
            "resource_id": _env_cfg.get("ASR_DOUBAO_RESOURCE_ID", "volc.seedasr.auc"),
            "language": _env_cfg.get("ASR_DOUBAO_LANGUAGE", ""),
            "submit_timeout": 10,
            "query_timeout": 10,
            "poll_interval": 0.5,
            "max_wait_seconds": 20,
        },
    },
    "xiaozhi": {
        "OTA_URL": "http://127.0.0.1:8003/xiaozhi/ota/",
        "WEBSOCKET_URL": "ws://127.0.0.1:8000/xiaozhi/v1/",
        "WEBSOCKET_ACCESS_TOKEN": "", #（可选）一般用不到这个值
        "DEVICE_ID": "7d:31:bd:e6:a8:74", #（可选）默认自动生成
        "VERIFICATION_CODE": "", # 首次登陆时，验证码会在这里更新
    },
    "xiaoai": {
        "continuous_conversation_mode": True,
        "exit_command_keywords": ["停止", "退下", "退出", "下去吧"],
        "max_listening_retries": 2,  # 最多连续重新唤醒次数
        "exit_prompt": "再见，主人",
        "continuous_conversation_keywords": ["开启连续对话", "启动连续对话", "我想跟你聊天"]
    },
    # TTS (Text-to-Speech) Configuration
    "tts": {
        # 豆包语音合成大模型 2.0（新版 API Key 鉴权，流式 PCM）
        "doubao_v3": {
            "api_key": _secret_alias("VOLC_API_KEY", "VOLC_TTS_API_KEY"),
            "resource_id": _env_cfg.get("TTS_DOUBAO_V3_RESOURCE_ID", "seed-tts-2.0"),
            "speaker": "zh_male_kailangdidi_uranus_bigtts",
            "format": "pcm",
            "sample_rate": _env_cfg.get_int("TTS_DOUBAO_V3_SAMPLE_RATE", 24000),
            "speech_rate": 0,
            "output_gain": _env_cfg.get_float("TTS_DOUBAO_V3_OUTPUT_GAIN", 2.2),
            "public_base_url": _env_cfg.get("TTS_PUBLIC_BASE_URL", ""),
            "timeout": 60,
        },
        "doubao": {
            # 豆包语音合成 API 配置
            # 文档地址: https://www.volcengine.com/docs/6561/1598757?lang=zh
            # 产品地址: https://www.volcengine.com/docs/6561/1871062
            "app_id": "xxxx",         # 你的 App ID
            "access_key": "xxxxxx",       # 你的 Access Key
            "default_speaker": "zh_female_vv_uranus_bigtts",  # 音色 https://www.volcengine.com/docs/6561/1257544?lang=zh
            "audio_format": "pcm",  # 推荐默认值：局域网稳定环境下首音更快、播放更顺
            "stream": True,  # 推荐默认值：边合成边播放，首音延迟更低
        }
    },
    # OpenClaw Configuration
    "openclaw": {
        "url": "ws://127.0.0.1:18789",  # OpenClaw WebSocket 地址
        "token": "your_openclaw_token",  # OpenClaw 认证令牌
        # 输入模式：
        #   - "local_asr": 现有链路，使用本地 VAD + SherpaASR
        #   - "xiaoai_asr": 实验链路，唤醒小爱后接管原生 ASR 结果给 OpenClaw
        "input_mode": "local_asr",
        # session_key 格式：agent:<agentId>:<rest>
        #   agentId: OpenClaw 中配置的 Agent ID（默认为 main）
        #   rest:    会话标识，可自由命名，用于区分不同来源/场景 （默认为 open-xiaoai-bridge)
        # 也可在运行时动态切换（下一条消息即刻生效，无需重连）：
        #   app.set_openclaw_session_key("agent:assistant:open-xiaoai-bridge")
        "session_key": "agent:main:open-xiaoai-bridge",
        "identity_path": "/app/openclaw/identity/device.json",  # 设备身份文件路径；容器部署时建议挂载持久化目录
        "tts_speed": 1.0,  # TTS 语速 (0.5-2.0)，仅豆包 TTS 生效，小爱原生 TTS 不支持调速
        "tts_speaker": "xiaoai",  # "xiaoai" = 小爱原生 TTS；填豆包音色 ID 则用豆包 TTS；不设置则使用 tts.doubao.default_speaker
        # 可按 agentId 单独覆盖音色，优先级高于 tts_speaker
        # agentId 来自 session_key，格式为：agent:<agentId>:<rest>
        # 示例：
        # "agent_tts_speakers": {
        #     "assistant": "zh_female_vv_uranus_bigtts",
        #     "xiaomei": "zh_female_shuangkuaisisi_moon_bigtts",
        #     "butler": "xiaoai",
        # },
        "agent_tts_speakers": {},
        "response_timeout": 120,  # 等待 OpenClaw agent 响应的超时时间（秒）
        "exit_keywords": ["退出", "停止", "再见"],  # 退出连续对话的关键词
        # rule_prompt: 用于「自动播放」和「连续对话」场景
        #   - send_to_openclaw_and_play_reply() 会自动追加
        #   - OpenClawConversationController 会自动追加
        "rule_prompt": "注意：将结果处理成纯文字版，不要返回任何 markdown 格式，也不要包含任何代码块，并将字数控制在300字以内",
        # rule_prompt_for_skill: 用于「Agent 自主播报」场景（方式三）
        #   - send_to_openclaw() 会自动追加
        #   - 告诉 Agent 需要调用 xiaoai-tts skill 来播报，因为服务端不会自动播放
        "rule_prompt_for_skill": "注意：这条消息是主人通过小爱音箱发送的，他看不到你回复的文字，调用 `xiaoai-tts` skill 播报出来。字数控制在300字以内"
    },
    # OpenAI-compatible Service Configuration
    # 可接入 Hermes Agent API Server、OpenAI、Ollama、LM Studio 等兼容 /v1/chat/completions 的服务
    # OpenAI 兼容服务（任意支持 /v1/chat/completions 的服务）
    # 实际取值来自 config.env；人设与音色按角色（ROLES）自动解析。
    "openai": {
        "base_url": _env_cfg.get("LLM_BASE_URL", "http://127.0.0.1:9100/v1"),
        "api_key": _secret_alias("LLM_API_KEY", "DEEPSEEK_API_KEY"),
        "model": _env_cfg.get("LLM_MODEL", "deepseek-flash"),
        # 输入模式：
        #   - "local_asr": 使用本地 VAD + SherpaASR
        #   - "xiaoai_asr": 接管小爱原生 ASR 结果
        "input_mode": "local_asr",
        # session_key 由角色决定（agent:<role>），
        # 这里的值仅作缺省兜底（未配置 ROLES 时使用）。
        "session_key": "agent:main",
        # 不发送厂商专用头
        "session_header": "",
        # 缺省人设（config.env 未配置角色、或角色无 AGENTS.md 时使用）
        "system_prompt": "",
        "temperature": _env_cfg.get_float("LLM_TEMPERATURE", 0.6),
        "max_tokens": _env_cfg.get_int("LLM_MAX_TOKENS", 400),
        "history_max_messages": _env_cfg.get_int("LLM_HISTORY_MAX_MESSAGES", 100),
        "response_timeout": _env_cfg.get_int("LLM_RESPONSE_TIMEOUT", 60),
        "tts_speed": 1.0,
        "tts_provider": _env_cfg.get("TTS_PROVIDER", "doubao_v3"),
        "tts_speaker": "zh_male_kailangdidi_uranus_bigtts",
        "session_tts_speakers": {},
        "exit_keywords": _env_cfg.get_list(
            "EXIT_KEYWORDS",
            ["退出", "再见", "闭嘴", "结束对话", "不聊了", "拜拜", "退下", "下去吧"],
        ),
        "rule_prompt": "注意：将结果处理成纯文字版，不要返回任何 markdown 格式，也不要包含任何代码块，并将字数控制在300字以内",
        "rule_prompt_for_skill": "注意：这条消息是主人通过小爱音箱发送的，他看不到你回复的文字。字数控制在300字以内",
        # 思考档：low / high / max（由 LLM_REASONING_EFFORT 控制）
        "extra_body": {
            "reasoning_effort": _env_cfg.get("LLM_REASONING_EFFORT", "low")
        },
        # 记忆压缩用的思考档
        "memory_compress_reasoning_effort": _env_cfg.get(
            "MEMORY_COMPRESS_REASONING_EFFORT", "high"
        ),
    },
    # QwenPaw Configuration
    # 需先启动 QwenPaw: qwenpaw app
    "qwenpaw": {
        "base_url": "http://127.0.0.1:8088",
        # agent_id 仅作为回退：当 session_key 不含 agentId 时才使用。
        # 正常情况下 agentId 直接从 session_key 的第二段解析，无需单独配置。
        "agent_id": "default",
        "user_id": "open-xiaoai-bridge",
        # 输入模式：
        #   - "local_asr": 使用本地 VAD + SherpaASR
        #   - "xiaoai_asr": 接管小爱原生 ASR 结果
        "input_mode": "local_asr",
        # session_key 采用 agent:<agentId>:<sessionId> 格式：
        #   - 第二段 agentId 作为 X-Agent-Id 请求头发给服务端
        #   - 第三段起为 sessionId，作为请求体 session_id 发给服务端
        # 例如 agent:default:open-xiaoai-bridge -> agent=default, session=open-xiaoai-bridge
        "session_key": "agent:default:open-xiaoai-bridge",
        # QwenPaw 当前推荐使用后台任务接口：
        # POST /api/console/chat/task -> GET /api/console/chat/task/{task_id}
        "send_path": "/api/console/chat/task",
        "task_status_path": "/api/console/chat/task/{task_id}",
        # 认证（可选）：非空时默认使用 Authorization 认证头
        "auth_token": "",
        "response_timeout": 120,
        "poll_interval": 0.5,
        "tts_speed": 1.0,
        "tts_speaker": "xiaoai",
        "session_tts_speakers": {},
        "exit_keywords": ["退出", "停止", "再见"],
        "rule_prompt": "注意：将结果处理成纯文字版，不要返回任何 markdown 格式，也不要包含任何代码块，并将字数控制在300字以内",
        "rule_prompt_for_skill": "注意：这条消息是主人通过小爱音箱发送给 QwenPaw 的，他看不到你回复的文字。字数控制在300字以内",
    },
}
