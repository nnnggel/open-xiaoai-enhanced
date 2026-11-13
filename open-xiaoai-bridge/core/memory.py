"""长期记忆：按天记录对话 + 定时压缩成 summary。

设计：
- 每个角色独立目录：~/.config/open-xiaoai-bridge/roles/<role>/memory/
- 当天对话追加到 <YYYY-MM-DD>.md
- 压缩：把「已过天」的日文件并入 summary.md，原文件移到 archive/
- 触发：bridge 常驻进程内每天定时压缩；启动时补压漏掉的
- 对话路径只读 summary.md（带缓存），永不触发压缩，不拖慢对话

时间权重：压缩 prompt 里要求「近期保留细节，远期只留结论」。
"""

import asyncio
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from core.role import role_memory_dir
from core.utils.env_config import get_env_config
from core.utils.logger import logger

SUMMARY_FILENAME = "summary.md"

# summary 缓存：{role_id: (mtime, text)}
_summary_cache: dict[str, tuple[float, str]] = {}


def _today() -> date:
    return date.today()


def daily_log_path(role_id: str, day: date | None = None) -> Path:
    day = day or _today()
    return role_memory_dir(role_id) / f"{day.isoformat()}.md"


def summary_path(role_id: str) -> Path:
    return role_memory_dir(role_id) / SUMMARY_FILENAME


def archive_dir(role_id: str) -> Path:
    return role_memory_dir(role_id) / "archive"


def append_turn(role_id: str, user_text: str, reply_text: str) -> None:
    """记录一轮对话到当天文件。退出类对话不记录。"""
    if not user_text and not reply_text:
        return
    try:
        path = daily_log_path(role_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%H:%M")
        is_new = not path.exists()
        with path.open("a", encoding="utf-8") as f:
            if is_new:
                f.write(f"# {_today().isoformat()}\n\n")
            f.write(f"## {stamp}\n")
            f.write(f"- 用户：{user_text.strip()}\n")
            if reply_text:
                f.write(f"- 回复：{reply_text.strip()}\n")
            f.write("\n")
    except OSError as exc:
        logger.debug(f"[Memory] 写入失败: {exc}", module="Memory")


def read_summary(role_id: str) -> str:
    """读长期记忆摘要（带 mtime 缓存）。"""
    path = summary_path(role_id)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return ""
    cached = _summary_cache.get(role_id)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    _summary_cache[role_id] = (mtime, text)
    return text


def pending_days(role_id: str, include_today: bool = False) -> list[Path]:
    """待压缩的日文件。

    默认只含今天之前的（当天还在写，压了会丢后续内容）。
    include_today=True 用于手动强制压缩（如「现在就记住」）。
    """
    mem = role_memory_dir(role_id)
    if not mem.is_dir():
        return []
    today_name = f"{_today().isoformat()}.md"
    out: list[Path] = []
    for f in sorted(mem.glob("*.md")):
        if f.name == SUMMARY_FILENAME:
            continue
        if f.name == today_name and not include_today:
            continue
        if f.name.startswith("."):
            continue
        out.append(f)
    return out


COMPRESS_PROMPT = """你是记忆整理助手。把「新增对话」并入「已有记忆」，输出更新后的完整记忆。

规则：
1. 只保留对长期有用的事实：用户偏好、习惯、重要经历、待办、人际关系、反复提到的话题。
2. 时间权重：近期（7 天内）保留细节，远期只留结论或一句话概括。
3. 原文中重复、寒暄、客套、无信息量的内容直接丢弃。
4. 不编造。原文没有的不补充；不确定的标注「（不确定）」。
5. 保持时间线可追溯：用日期做小标题，如「## 2026-11-13」。
6. 已是结论的内容不要改写，只做必要的合并去重。
7. 输出纯 Markdown，不要代码块包裹，不要任何解释性开场白。"""


def _build_compress_messages(existing: str, new_logs: str) -> list[dict[str, str]]:
    user = (
        f"已有记忆：\n{existing or '（暂无）'}\n\n"
        f"新增对话：\n{new_logs}"
    )
    return [
        {"role": "system", "content": COMPRESS_PROMPT},
        {"role": "user", "content": user},
    ]


async def compress_role(role_id: str, force: bool = False) -> bool:
    """把一个角色积压的日文件压缩进 summary.md。返回是否有改动。

    用当前聊天模型 + 高档思考（config.env 的 MEMORY_COMPRESS_REASONING_EFFORT）。
    force=True 时连当天的文件一起压（手动触发「现在就记住」）。
    注意：force 压缩后当天文件会被归档，后续对话会重新开一个当天文件。
    """
    files = pending_days(role_id, include_today=force)
    if not files:
        return False

    from core.openai import OpenAIManager

    existing = read_summary(role_id)
    chunks: list[str] = []
    for f in files:
        try:
            chunks.append(f"### 文件 {f.stem}\n{f.read_text(encoding='utf-8')}")
        except OSError:
            continue
    if not chunks:
        return False

    new_logs = "\n\n".join(chunks)
    messages = _build_compress_messages(existing, new_logs)

    env = get_env_config()
    effort = env.get("MEMORY_COMPRESS_REASONING_EFFORT", "high")
    max_chars = env.get_int("MEMORY_SUMMARY_MAX_CHARS", 2000)

    logger.info(
        f"[Memory] 开始压缩 {role_id}：{len(files)} 个日文件，"
        f"原文 {len(new_logs)} 字",
        module="Memory",
    )
    try:
        text = await OpenAIManager.complete_raw(
            messages,
            reasoning_effort=effort,
            # max_chars 是「字符数」，max_tokens 是「token 数」；
            # 中文约 1 字≈1.5 token，按 2 倍留余量，避免摘要被截断。
            max_tokens=max(1000, int(max_chars * 2)),
            temperature=0.3,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[Memory] 压缩调用失败: {exc}", module="Memory")
        return False

    if not text:
        logger.warning(f"[Memory] 压缩返回空，跳过", module="Memory")
        return False

    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n\n（已达长度上限，更早细节已省略）"

    try:
        sp = summary_path(role_id)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(text + "\n", encoding="utf-8")
        _summary_cache.pop(role_id, None)
        ad = archive_dir(role_id)
        ad.mkdir(parents=True, exist_ok=True)
        for f in files:
            try:
                # 同名归档已存在时加序号，避免同日多次压缩互相覆盖
                # （如 force 压缩后当天继续对话再压一次）。
                target = ad / f.name
                if target.exists():
                    stem, suffix = f.stem, f.suffix
                    n = 1
                    while True:
                        cand = ad / f"{stem}.{n}{suffix}"
                        if not cand.exists():
                            target = cand
                            break
                        n += 1
                f.replace(target)
            except OSError:
                pass
    except OSError as exc:
        logger.error(f"[Memory] 写入 summary 失败: {exc}", module="Memory")
        return False

    logger.info(
        f"[Memory] {role_id} 压缩完成：summary {len(text)} 字，归档 {len(files)} 个日文件",
        module="Memory",
    )
    return True


async def compress_all(roles: dict[str, dict[str, Any]]) -> None:
    for role_id in roles:
        try:
            await compress_role(role_id)
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[Memory] {role_id} 压缩异常: {exc}", module="Memory")


# 轮询间隔：不直接 sleep 十几小时，而是每分钟检查一次「是否该压了」。
# 原因：asyncio.sleep 基于单调时钟，macOS 休眠期间不前进，长 sleep 会让
# 压缩无限期延后；短轮询还能兼容 NTP 校时导致的时间跳变。
_COMPRESS_POLL_SECONDS = 60


def _passed_time(hour: int, minute: int) -> bool:
    """当前是否已过今天的 hour:minute。"""
    now = datetime.now()
    return now.hour > hour or (now.hour == hour and now.minute >= minute)


def _should_compress_now(hour: int, minute: int, last_run_day: date | None) -> bool:
    """此刻是否该执行压缩：已过点 且 今天还没执行过。"""
    return _passed_time(hour, minute) and last_run_day != date.today()


async def daily_compress_loop() -> None:
    """常驻任务：每天固定时间压缩一次；启动时先补压漏掉的。"""
    env = get_env_config()
    hour = env.get_int("MEMORY_COMPRESS_HOUR", 3)
    minute = env.get_int("MEMORY_COMPRESS_MINUTE", 0)

    from core.role import load_roles

    # 启动补压（后台异步，不阻塞任何对话）
    try:
        await compress_all(load_roles())
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[Memory] 启动补压失败: {exc}", module="Memory")

    # 启动补压已覆盖「昨天及更早」，若今天也已过点，直接记为今天已执行，
    # 避免轮询立即重复触发一次空压缩。
    last_run_day: date | None = date.today() if _passed_time(hour, minute) else None

    logger.info(
        f"[Memory] 每日压缩时间 {hour:02d}:{minute:02d}，启动补压已完成",
        module="Memory",
    )
    while True:
        await asyncio.sleep(_COMPRESS_POLL_SECONDS)
        if not _should_compress_now(hour, minute, last_run_day):
            continue
        try:
            await compress_all(load_roles())
            last_run_day = date.today()
            logger.info("[Memory] 今日定时压缩完成", module="Memory")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"[Memory] 定时压缩失败: {exc}", module="Memory")
