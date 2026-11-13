"""内嵌的 OpenAI 兼容工具代理（由 bridge 主进程启动，不再单独常驻）。

作用：在 LLM 前加一层，提供 get_weather / web_search 两个工具，
让音箱能回答天气、新闻、比分、价格等实时问题。

绑定 127.0.0.1:<TOOLS_PROXY_PORT>（默认 9100，仅本机可访问），
bridge 的 LLM_BASE_URL 指向它即可。

配置来源（优先级从高到低）：
- 环境变量：SEARCH_API_KEY / BRAVE_API_KEY（旧名，兼容）/ TOOLS_PROXY_PORT
- system.env：LLM_UPSTREAM_URL（上游地址）、TOOLS_PROXY_PORT
- secrets.env：SEARCH_API_KEY（或旧名 BRAVE_API_KEY）
"""

import json
import os
import time
from pathlib import Path

import aiohttp
from aiohttp import web

# 运行期由 start_tools_proxy() 注入，避免模块级读配置造成循环依赖
DEEPSEEK_BASE = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
BRAVE_KEY = (
    os.environ.get("SEARCH_API_KEY", "")
    or os.environ.get("BRAVE_API_KEY", "")
).strip()
PORT = int(os.environ.get("TOOLS_PROXY_PORT", "9100"))
MAX_TOOL_ROUNDS = 3
UPSTREAM_TIMEOUT = 60
SEARCH_TIMEOUT = 15

TOOL_GUIDANCE = (
    "你有两个工具：get_weather（查天气，结构化准确）和 web_search（查新闻、比分、价格等实时信息）。"
    "凡涉及天气、气温、下雨、穿衣，必须用 get_weather，不要用 web_search 查天气；"
    "其它实时信息用 web_search。结果只作依据，回答里不要出现网址和 Markdown，"
    "用口语直接说结论，控制在 80 字内。查不到就直说没查到，不要编。"
)

USER_LOCATION = ""
LOCATION_TS = 0.0


async def fetch_location(session: aiohttp.ClientSession) -> str:
    """Best-effort IP geolocation via ipip.net (works from mainland China)."""
    global USER_LOCATION, LOCATION_TS
    if USER_LOCATION and time.time() - LOCATION_TS < 6 * 3600:
        return USER_LOCATION
    try:
        async with session.get(
            "https://myip.ipip.net", timeout=aiohttp.ClientTimeout(total=6)
        ) as resp:
            text = (await resp.text())[:300]
        marker = "来自于："
        if resp.status == 200 and marker in text:
            USER_LOCATION = text.split(marker, 1)[1].strip()
            LOCATION_TS = time.time()
            log(f"location: {USER_LOCATION}")
    except Exception as exc:  # noqa: BLE001
        log(f"location error: {type(exc).__name__}: {exc}")
    return USER_LOCATION


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "查询指定城市的实时天气和未来几天预报（结构化数据，准确可靠）。"
                "凡涉及天气、气温、下雨、穿衣建议等，优先用这个，不要用 web_search。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，中文，如「上海」「杭州」"},
                    "days": {
                        "type": "integer",
                        "description": "预报天数，1-7，默认 3",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "联网搜索实时信息。适合新闻、比分、价格、最新事件等；天气请用 get_weather。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词，简洁具体"},
                },
                "required": ["query"],
            },
        },
    },
]


# WMO 天气代码 -> 中文（Open-Meteo 用 WMO code）
WMO_CODE_ZH = {
    0: "晴", 1: "晴间多云", 2: "多云", 3: "阴",
    45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    56: "冻毛毛雨", 57: "强冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "强阵雪",
    95: "雷阵雨", 96: "雷阵雨伴小冰雹", 99: "雷阵雨伴大冰雹",
}


def log(msg: str) -> None:
    """统一加 [ToolProxy] 前缀，方便与 bridge 主日志区分（现同进程、同一日志文件）。"""
    print(time.strftime("%H:%M:%S"), "[ToolProxy]", msg, flush=True)


async def get_weather(
    session: aiohttp.ClientSession, city: str, days: int = 3
) -> str:
    """用 Open-Meteo（免费、无需 key）查结构化天气。

    先地理编码把城市名转经纬度，再查实时 + 每日预报。返回纯文本给 LLM。
    """
    city = (city or "").strip()
    if not city:
        return "缺少城市名。"
    days = max(1, min(int(days or 3), 7))

    try:
        async with session.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "zh", "format": "json"},
            timeout=aiohttp.ClientTimeout(total=8),
        ) as resp:
            if resp.status != 200:
                return f"查不到城市「{city}」的位置（HTTP {resp.status}）。"
            geo = await resp.json(content_type=None)
    except Exception as exc:  # noqa: BLE001
        log(f"geocode error: {type(exc).__name__}: {exc}")
        return "天气服务暂时不可用。"

    results = geo.get("results") or []
    if not results:
        return f"查不到城市「{city}」，请换个更常见的城市名。"
    place = results[0]
    lat, lon = place["latitude"], place["longitude"]
    resolved = place.get("name", city)
    admin = place.get("admin1") or ""
    country = place.get("country") or ""

    try:
        async with session.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,weather_code,relative_humidity_2m,wind_speed_10m,apparent_temperature",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "Asia/Shanghai",
                "forecast_days": days,
            },
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            if resp.status != 200:
                return f"天气接口返回错误（HTTP {resp.status}）。"
            data = await resp.json(content_type=None)
    except Exception as exc:  # noqa: BLE001
        log(f"weather error: {type(exc).__name__}: {exc}")
        return "天气服务暂时不可用。"

    cur = data.get("current") or {}
    code = cur.get("weather_code")
    desc = WMO_CODE_ZH.get(code, f"天气码{code}")
    lines = [
        f"{resolved}{('（' + admin + '）') if admin else ''} 实时天气："
        f"{desc}，{cur.get('temperature_2m')}℃，"
        f"体感 {cur.get('apparent_temperature')}℃，"
        f"湿度 {cur.get('relative_humidity_2m')}%，"
        f"风速 {cur.get('wind_speed_10m')} 公里/小时"
    ]

    daily = data.get("daily") or {}
    dates = daily.get("time") or []
    codes = daily.get("weather_code") or []
    tmax = daily.get("temperature_2m_max") or []
    tmin = daily.get("temperature_2m_min") or []
    pop = daily.get("precipitation_probability_max") or []
    labels = ["今天", "明天", "后天"]
    for i, d in enumerate(dates):
        label = labels[i] if i < len(labels) else d
        c = codes[i] if i < len(codes) else None
        dsc = WMO_CODE_ZH.get(c, "") if c is not None else ""
        seg = f"{label}：{dsc}"
        if i < len(tmax) and i < len(tmin):
            seg += f"，{tmin[i]}~{tmax[i]}℃"
        if i < len(pop) and pop[i] is not None:
            seg += f"，降水概率 {pop[i]}%"
        lines.append(seg)

    out = "\n".join(lines)
    log(f"weather {city} -> {len(out)} chars")
    return out



async def brave_search(session: aiohttp.ClientSession, query: str) -> str:
    if not BRAVE_KEY:
        return "搜索功能未配置（缺少 SEARCH_API_KEY），请直接回答或说明无法查询。"
    url = "https://api.search.brave.com/res/v1/web/search"
    params = {"q": query, "count": 5, "search_lang": "zh-hans", "country": "cn"}
    headers = {"Accept": "application/json", "X-Subscription-Token": BRAVE_KEY}
    try:
        async with session.get(
            url, params=params, headers=headers, timeout=aiohttp.ClientTimeout(total=SEARCH_TIMEOUT)
        ) as resp:
            if resp.status != 200:
                body = (await resp.text())[:200]
                log(f"brave {resp.status}: {body}")
                return f"搜索失败（HTTP {resp.status}）。"
            data = await resp.json(content_type=None)
    except Exception as exc:  # noqa: BLE001
        log(f"brave error: {type(exc).__name__}: {exc}")
        return "搜索服务暂时不可用。"

    results = (data.get("web") or {}).get("results") or []
    if not results:
        return "没有搜到相关结果。"
    lines = []
    for item in results[:5]:
        title = (item.get("title") or "").strip()
        desc = (item.get("description") or "").strip()
        age = (item.get("age") or "").strip()
        suffix = f"（{age}）" if age else ""
        lines.append(f"- {title}{suffix}：{desc}")
    return "\n".join(lines)


async def call_upstream(session: aiohttp.ClientSession, payload: dict, auth: str) -> dict:
    headers = {"Content-Type": "application/json"}
    if auth:
        headers["Authorization"] = auth
    async with session.post(
        f"{DEEPSEEK_BASE}/chat/completions",
        json=payload,
        headers=headers,
        timeout=aiohttp.ClientTimeout(total=UPSTREAM_TIMEOUT),
    ) as resp:
        body = await resp.json(content_type=None)
        if resp.status >= 400:
            raise web.HTTPBadGateway(text=json.dumps(body, ensure_ascii=False))
        return body


async def handle_chat(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
    except Exception:
        raise web.HTTPBadRequest(text="invalid json")

    messages = list(payload.get("messages") or [])
    auth = request.headers.get("Authorization", "")
    started = time.time()

    async with aiohttp.ClientSession() as session:
        location = await fetch_location(session)
        location_hint = (
            f"用户大概位置：{location}（按 IP 判断，可能不精确；问本地天气/位置时以此为准）。"
            if location
            else ""
        )
        extra = "\n".join(x for x in (TOOL_GUIDANCE, location_hint) if x)
        if messages and messages[0].get("role") == "system":
            messages[0] = {
                "role": "system",
                "content": messages[0].get("content", "") + "\n" + extra,
            }
        else:
            messages.insert(0, {"role": "system", "content": extra})


        for round_no in range(MAX_TOOL_ROUNDS + 1):
            body = await call_upstream(
                session,
                {
                    "model": payload.get("model", "deepseek-flash"),
                    "messages": messages,
                    "temperature": payload.get("temperature", 0.6),
                    "max_tokens": payload.get("max_tokens", 400),
                    "reasoning_effort": payload.get("reasoning_effort", "low"),
                    "tools": TOOLS,
                    "tool_choice": "auto",
                    "stream": False,
                },
                auth,
            )
            choice = (body.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls or round_no >= MAX_TOOL_ROUNDS:
                if not (msg.get("content") or "").strip():
                    msg["content"] = "这个问题我暂时查不到。"
                    choice["message"] = msg
                log(f"done in {time.time() - started:.2f}s, rounds={round_no}")
                return web.json_response(body)

            messages.append(
                {"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls}
            )
            for call in tool_calls:
                fn = (call.get("function") or {}).get("name")
                raw_args = (call.get("function") or {}).get("arguments") or "{}"
                try:
                    args = json.loads(raw_args)
                except Exception:
                    args = {}
                if fn == "get_weather":
                    city = (args.get("city") or "").strip()
                    days = args.get("days", 3)
                    log(f"tool=get_weather city={city!r} days={days}")
                    result = await get_weather(session, city, days)
                else:
                    query = (args.get("query") or "").strip()
                    log(f"tool={fn} query={query!r}")
                    result = await brave_search(session, query) if query else "缺少查询关键词。"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id"),
                        "content": result,
                    }
                )

    raise web.HTTPInternalServerError(text="tool loop exhausted")


async def handle_health(_: web.Request) -> web.Response:
    return web.json_response({"status": "ok", "brave": bool(BRAVE_KEY)})


def load_secrets() -> None:
    """从 secrets.env 读搜索密钥（SEARCH_API_KEY，兼容旧名 BRAVE_API_KEY）。"""
    global BRAVE_KEY
    path = Path.home() / ".config" / "open-xiaoai-bridge" / "secrets.env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key in ("SEARCH_API_KEY", "BRAVE_API_KEY") and not BRAVE_KEY:
            BRAVE_KEY = value
            os.environ["SEARCH_API_KEY"] = value


_runner: web.AppRunner | None = None


def build_app() -> web.Application:
    app = web.Application()
    app.router.add_post("/v1/chat/completions", handle_chat)
    app.router.add_get("/health", handle_health)
    return app


async def start_tools_proxy(host: str = "127.0.0.1", port: int | None = None) -> None:
    """在当前事件循环里启动工具代理（由 bridge 启动流程调用）。"""
    global _runner, PORT

    from core.utils.env_config import get_env_config

    if port is None:
        port = get_env_config().get_int("TOOLS_PROXY_PORT", PORT)
    PORT = port

    load_secrets()
    # 上游 LLM 地址：config.env 的 LLM_UPSTREAM_URL 优先，否则用默认
    global DEEPSEEK_BASE
    upstream = get_env_config().get("LLM_UPSTREAM_URL", "")
    if upstream:
        DEEPSEEK_BASE = str(upstream).rstrip("/")

    app = build_app()
    _runner = web.AppRunner(app, access_log=None)
    await _runner.setup()
    site = web.TCPSite(_runner, host, port)
    await site.start()
    log(f"tool proxy on {host}:{port}, upstream={DEEPSEEK_BASE}, "
        f"brave={'configured' if BRAVE_KEY else 'MISSING'}")


async def stop_tools_proxy() -> None:
    """关闭工具代理（bridge 退出时调用）。"""
    global _runner
    if _runner is not None:
        await _runner.cleanup()
        _runner = None
        log("tool proxy stopped")


def main() -> None:
    """保留独立运行能力，便于调试。"""
    load_secrets()
    app = build_app()
    log(f"tool proxy on 127.0.0.1:{PORT}, brave={'configured' if BRAVE_KEY else 'MISSING'}")
    web.run_app(app, host="127.0.0.1", port=PORT, print=None)


if __name__ == "__main__":
    main()
