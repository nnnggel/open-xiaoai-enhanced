"""配置加载：从 config.env 读取所有标量配置。

约定：
- 密钥（api key / token）不放这里，放 ~/.config/open-xiaoai-bridge/secrets.env，
  由 config.py 的 _secret() 读取。
- 这里只放非敏感的部署配置。
- 格式为标准 dotenv：KEY=VALUE，# 开头为注释。

角色相关：
    ROLES=xiaohei,xiaobai
    ROLE.xiaohei=小黑|zh_male_kailangdidi_uranus_bigtts
    ROLE.xiaobai=小白|zh_female_shuangkuaisisi_moon_bigtts

    每个角色对应 ~/.config/open-xiaoai-bridge/roles/<role_id>/：
        AGENTS.md   人设（可选，缺省用内置默认）
        memory/     长期记忆（自动创建）
"""

import os
from pathlib import Path
from typing import Any


_ENV_FILENAME = "config.env"
_SYSTEM_ENV_FILENAME = "system.env"

# 架构类键：只从仓库的 system.env 读，用户文件里写了也不生效（会告警）。
# 两类配置严格分开，不做「覆盖」，避免同一项两处有值导致排查困难。
SYSTEM_KEYS: frozenset[str] = frozenset({
    "TOOLS_PROXY_PORT",
    "LLM_BASE_URL",
    "LLM_UPSTREAM_URL",
    "ASR_MODEL",
    "ASR_DOUBAO_MODE",
    "ASR_DOUBAO_RESOURCE_ID",
    "ASR_DOUBAO_LANGUAGE",
    "TTS_PROVIDER",
    "TTS_DOUBAO_V3_RESOURCE_ID",
    "TTS_DOUBAO_V3_SAMPLE_RATE",
    "TTS_PUBLIC_BASE_URL",
})


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def system_env_path() -> Path:
    """system.env 的位置：架构配置。

    优先 ~/.config/open-xiaoai-bridge/system.env（安装时生成，用户可改）；
    回落到仓库目录（便于在仓库里直接开发调试）。
    安装目录（~/.open-xiaoai-bridge/app）里不留这个文件，保持「纯程序」。
    """
    override = os.environ.get("CONFIG_SYSTEM_ENV_FILE", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    user_copy = Path.home() / ".config" / "open-xiaoai-bridge" / _SYSTEM_ENV_FILENAME
    if user_copy.is_file():
        return user_copy
    return _project_root() / _SYSTEM_ENV_FILENAME


def env_path() -> Path:
    """用户 config.env：~/.config/open-xiaoai-bridge/config.env（从模板复制而来）。"""
    override = os.environ.get("CONFIG_ENV_FILE", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".config" / "open-xiaoai-bridge" / _ENV_FILENAME


def parse_env_file(path: Path) -> dict[str, str]:
    """解析 dotenv 文件。支持引号、行内 # 注释、空行。"""
    data: dict[str, str] = {}
    if not path.is_file():
        return data
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        # 去掉成对引号
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        elif " #" in value:
            # 未加引号时，行尾 " #" 之后视为注释
            value = value.split(" #", 1)[0].strip()
        if key:
            data[key] = value
    return data


class EnvConfig:
    """配置只读访问器（带类型转换）。

    两类配置严格分离，互不覆盖：
      - system.env（仓库内）：架构类键，见 SYSTEM_KEYS
      - config.env（~/.config）：用户可调键

    get() 会按 key 自动路由到对应来源；如果把架构键写进用户文件，
    会记一条警告并且**不生效**，避免两处有值导致排查困难。
    """

    def __init__(self) -> None:
        self._system_path = system_env_path()
        self._user_path = env_path()
        self._system: dict[str, str] = {}
        self._user: dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        self._system = parse_env_file(self._system_path)
        self._user = parse_env_file(self._user_path)
        # 用户文件里误写了架构键 -> 告警（不覆盖 system 值）
        misplaced = [k for k in self._user if k in SYSTEM_KEYS]
        if misplaced:
            from core.utils.logger import logger as _lg

            _lg.warning(
                f"[Config] 以下键属于 system.env（架构配置），写在用户 config.env 里不生效: "
                f"{', '.join(sorted(misplaced))}",
                module="Config",
            )

    def reload(self) -> None:
        self._system_path = system_env_path()
        self._user_path = env_path()
        self._load()

    def _source(self, key: str) -> dict[str, str]:
        return self._system if key in SYSTEM_KEYS else self._user

    @property
    def path(self) -> Path:
        return self._path

    def get(self, key: str, default: Any = None) -> Any:
        value = self._source(key).get(key)
        if value is None or value == "":
            return default
        return value

    def get_int(self, key: str, default: int = 0) -> int:
        try:
            return int(str(self.get(key, default)).strip())
        except (TypeError, ValueError):
            return default

    def get_float(self, key: str, default: float = 0.0) -> float:
        try:
            return float(str(self.get(key, default)).strip())
        except (TypeError, ValueError):
            return default

    def get_bool(self, key: str, default: bool = False) -> bool:
        raw = self.get(key)
        if raw is None:
            return default
        return str(raw).strip().lower() in ("1", "true", "yes", "on")

    def get_list(self, key: str, default: list[str] | None = None) -> list[str]:
        """逗号分隔列表，自动去空格、去空项。"""
        raw = self.get(key)
        if raw is None:
            return list(default or [])
        return [item.strip() for item in str(raw).split(",") if item.strip()]

    def get_roles(self) -> dict[str, dict[str, Any]]:
        """解析角色定义。

        ROLES=xiaohei,xiaobai
        ROLE.xiaohei=小黑|zh_male_kailangdidi_uranus_bigtts|小黑小黑;你好小黑

        字段（用 | 分隔）：
          1. 角色名 —— 用于原生指令「召唤小黑」等，也是默认唤醒关键词
          2. TTS 音色 ID（可留空，用全局默认）
          3. 唤醒词列表（用 ; 分隔，至少一个，每个至少 3 字）
             留空会导致该角色无法被唤醒——校验会报错。

        返回 {role_id: {"name": ..., "voice": ..., "wakewords": [...]}}
        """
        roles: dict[str, dict[str, Any]] = {}
        for role_id in self.get_list("ROLES"):
            spec = self.get(f"ROLE.{role_id}")
            if not spec:
                continue
            parts = [p.strip() for p in str(spec).split("|")]
            name = parts[0] if parts else ""
            voice = parts[1] if len(parts) > 1 else ""
            raw_words = parts[2] if len(parts) > 2 else ""
            wakewords = [w.strip() for w in raw_words.split(";") if w.strip()]
            if not name:
                continue
            roles[role_id] = {
                "name": name,
                "voice": voice,
                "wakewords": wakewords,
            }
        return roles


_env_config: EnvConfig | None = None


def get_env_config() -> EnvConfig:
    global _env_config
    if _env_config is None:
        _env_config = EnvConfig()
    return _env_config


def validate_roles(roles: dict[str, dict[str, Any]]) -> list[str]:
    """校验角色契约，返回错误列表（空=通过）。"""
    import re

    errors: list[str] = []
    all_words: list[tuple[str, str]] = []  # (role_id, wakeword)

    if not roles:
        errors.append(
            "config.env 里没有可用角色。请至少配置一行，"
            "例如：ROLES=xiaohei 与 ROLE.xiaohei=小黑|<音色>|小黑小黑"
        )
        return errors

    for role_id, spec in roles.items():
        if not re.fullmatch(r"[a-z0-9_]+", role_id):
            errors.append(f"角色ID {role_id!r} 非法：只能用 [a-z0-9_]")
        name = (spec.get("name") or "").strip()
        if len(name) < 2:
            errors.append(f"角色 {role_id} 的名称 {name!r} 太短（至少 2 字）")
        if not spec.get("wakewords"):
            errors.append(
                f"角色 {role_id} 没有唤醒词。请在 ROLE.{role_id} 的第三段填写，"
                f"例如 ROLE.{role_id}={name}|<音色>|{name}{name}"
            )
        for w in spec.get("wakewords") or []:
            if len(w) < 3:
                errors.append(f"角色 {role_id} 的唤醒词 {w!r} 太短（至少 3 字，否则易误触发）")
            all_words.append((role_id, w))

    # 唤醒词不能跨角色重复，也不能互相包含（否则路由歧义）
    for i, (rid_a, wa) in enumerate(all_words):
        for rid_b, wb in all_words[i + 1 :]:
            if rid_a == rid_b:
                continue
            if wa == wb or wa in wb or wb in wa:
                errors.append(
                    f"唤醒词冲突：{rid_a}({wa!r}) 与 {rid_b}({wb!r}) 重复或互相包含"
                )

    return errors
