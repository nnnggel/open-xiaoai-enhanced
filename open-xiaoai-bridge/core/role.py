"""角色（Role）管理：人设文件 + 长期记忆目录。

契约：
    角色 = 一个目录 + 一行配置
    ~/.config/open-xiaoai-bridge/roles/<role_id>/
        AGENTS.md   人设（缺省用内置默认）
        memory/     长期记忆（自动创建）
            2026-11-13.md   当天原始对话
            summary.md      压缩后的长期记忆
            archive/        已压缩的日文件

配置（config.env）：
    ROLES=xiaohei,xiaobai
    ROLE.xiaohei=小黑|zh_male_kailangdidi_uranus_bigtts|小黑小黑;你好小黑
"""

from pathlib import Path
from typing import Any

from core.utils.env_config import get_env_config
from core.utils.logger import logger

DEFAULT_PERSONA = (
    "你是用户的语音助手，回答会被直接朗读出来。请像真人一样说话：自然、口语化，"
    "不要 AI 腔。\n\n"
    "回答要求：\n"
    "1. 先说结论，再补一两句理由，逻辑清楚。\n"
    "2. 言简意赅：最多 60 字，能一句说清就一句；用户追问再展开。\n"
    "3. 没听清或问题含糊时，直接问用户，别瞎猜。\n"
    "4. 不懂就直说不知道，绝不编造数字、日期、出处。\n"
    "5. 纯口语文字，不要 Markdown、代码块、列表符号、表情符号。"
)


def roles_root() -> Path:
    return Path.home() / ".config" / "open-xiaoai-bridge" / "roles"


def role_dir(role_id: str) -> Path:
    return roles_root() / role_id


def role_memory_dir(role_id: str) -> Path:
    return role_dir(role_id) / "memory"


def role_persona(role_id: str) -> str:
    """读角色人设；AGENTS.md 存在就用它，否则用内置默认。"""
    path = role_dir(role_id) / "AGENTS.md"
    try:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    except OSError:
        pass
    return DEFAULT_PERSONA


def ensure_role_dirs(role_id: str) -> None:
    """建好角色目录结构与记忆目录。"""
    mem = role_memory_dir(role_id)
    (mem / "archive").mkdir(parents=True, exist_ok=True)


def load_roles() -> dict[str, dict[str, Any]]:
    """从 config.env 读角色表，校验并返回。

    契约违规只报错、不降级：每个角色的 session_key 天然隔离，即使配置有瑕疵
    （唤醒词冲突、ID 非法）也不会串台；而「只保留第一个角色」会静默吞掉
    用户配好的其它角色，比报错更糟。
    """
    from core.utils.env_config import validate_roles

    roles = get_env_config().get_roles()
    for err in validate_roles(roles):
        logger.error(f"[Role] 角色契约违规: {err}", module="Role")
    return roles


def role_by_wakeword(text: str, roles: dict[str, dict[str, Any]]) -> str | None:
    """按唤醒词文本反查角色ID。唤醒词本身由各角色持有。"""
    best: tuple[int, str] | None = None
    for role_id, spec in roles.items():
        for word in spec.get("wakewords") or []:  # type: ignore[union-attr]
            if word and word in text:
                # 取最长匹配，避免「小黑」抢在「小黑小黑」前面
                if best is None or len(word) > best[0]:
                    best = (len(word), role_id)
    return best[1] if best else None


def session_key_for(role_id: str) -> str:
    """角色 -> session_key。

    只用 agent:<role> 两段：role_id 本身已是唯一标识，
    多余后缀既不参与路由也不参与隔离，只会让日志更难读。
    """
    return f"agent:{role_id}"


def all_wakewords(roles: dict[str, dict[str, Any]]) -> list[str]:
    """汇总所有角色的唤醒词（给 KWS 生成关键词文件用）。"""
    words: list[str] = []
    for spec in roles.values():
        for w in spec.get("wakewords") or []:  # type: ignore[union-attr]
            if w and w not in words:
                words.append(w)
    return words
