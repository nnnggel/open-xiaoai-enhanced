#!/bin/sh
# /data/init.sh —— 小爱音箱开机自启脚本（由补丁固件的 /etc/rc.local 调用）
# 作用：等桥接服务可达 → 常驻守护 open-xiaoai client，断线/崩溃 5 秒内重连
#
# 注意：SERVER_URL / PING_HOST 里的 IP 要改成运行 bridge 服务端所在机器的局域网 IP。
# 下面 192.168.1.100 只是示例占位，务必改成你自己的服务器 IP。

SERVER_URL="ws://192.168.1.100:4399"
PING_HOST="192.168.1.100"
WORK_DIR="/data/open-xiaoai"
CLIENT_BIN="$WORK_DIR/client"
LOG_FILE="/tmp/open-xiaoai-client.log"
LOG_MAX_BYTES=524288  # 日志超过 512KB 就清空，防止 tmpfs 被撑爆

mkdir -p "$WORK_DIR"

logger -t open-xiaoai "init.sh start, server=$SERVER_URL"

# 等 bridge 所在机器可 ping 通（不依赖外网）
while ! ping -c 1 -W 2 "$PING_HOST" >/dev/null 2>&1; do
    sleep 2
done

logger -t open-xiaoai "server reachable, starting client"

# 轮转日志：超过上限即清空，避免日志无限增长
if [ -f "$LOG_FILE" ] && [ "$(wc -c < "$LOG_FILE")" -gt "$LOG_MAX_BYTES" ]; then
    : > "$LOG_FILE"
fi

(
    while true; do
        # 每个守护周期检查一次大小，超限清空
        if [ -f "$LOG_FILE" ] && [ "$(wc -c < "$LOG_FILE")" -gt "$LOG_MAX_BYTES" ]; then
            : > "$LOG_FILE"
        fi
        if ! pgrep -f "$CLIENT_BIN" >/dev/null 2>&1; then
            "$CLIENT_BIN" "$SERVER_URL" >>"$LOG_FILE" 2>&1 &
        fi
        sleep 5
    done
) &
