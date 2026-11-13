#!/bin/bash
#
# Open-XiaoAI Bridge 安装脚本
# ----------------------------------------------------------------------------
# 把本仓库安装成一台机器上的常驻服务：
#
#   仓库目录（本脚本所在处）  --安装-->  ~/.open-xiaoai-bridge/app
#   装完本仓库可直接删除，安装目录独立存在。
#
# 用法：
#   ./install.sh            # 安装 / 升级（保留已有配置与记忆）
#   ./install.sh --uninstall  # 卸载服务与程序（配置会保留）
#
# 产物位置：
#   程序     ~/.open-xiaoai-bridge/app/        （代码 + .venv + models）
#   配置     ~/.config/open-xiaoai-bridge/     （config.env / secrets.env / roles/）
#   服务     ~/Library/LaunchAgents/com.user.openxiaoai.bridge.plist
#
# 依赖：uv、Rust 工具链（cargo）、仅首次需要联网下载 Python 包。
# ----------------------------------------------------------------------------

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_ROOT="$HOME/.open-xiaoai-bridge"
APP_DIR="$INSTALL_ROOT/app"
CONFIG_DIR="$HOME/.config/open-xiaoai-bridge"
PLIST_NAME="com.user.openxiaoai.bridge.plist"
PLIST_SRC="$REPO_DIR/../deploy/$PLIST_NAME"
PLIST_DST="$HOME/Library/LaunchAgents/$PLIST_NAME"
LABEL="com.user.openxiaoai.bridge"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
info()  { echo -e "${GREEN}✓${NC} $*"; }
warn()  { echo -e "${YELLOW}⚠${NC} $*"; }
die()   { echo -e "${RED}✗${NC} $*" >&2; exit 1; }

# ---------------------------------------------------------------- 卸载
if [[ "${1:-}" == "--uninstall" ]]; then
    echo "卸载 Open-XiaoAI Bridge"
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null && info "服务已停止" || warn "服务未在运行"
    rm -f "$PLIST_DST" && info "launchd 配置已移除"
    rm -rf "$INSTALL_ROOT" && info "程序目录已删除: $INSTALL_ROOT"
    echo
    echo "配置与记忆已保留在: $CONFIG_DIR"
    echo "如需彻底清除: rm -rf $CONFIG_DIR"
    exit 0
fi

echo "安装 Open-XiaoAI Bridge"
echo "  仓库: $REPO_DIR"
echo "  程序: $APP_DIR"
echo "  配置: $CONFIG_DIR"
echo

# ---------------------------------------------------------------- 检查依赖
# uv / cargo 通常装在 ~/.local/bin、~/.cargo/bin，非交互 shell 里可能不在 PATH
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
command -v uv >/dev/null 2>&1 || die "未找到 uv。安装: curl -LsSf https://astral.sh/uv/install.sh | sh"
command -v cargo >/dev/null 2>&1 || die "未找到 cargo（编译原生模块需要）。安装: https://rustup.rs"
info "依赖检查通过（uv $(uv --version | awk '{print $2}'), $(cargo --version | awk '{print $2}'))"

# ---------------------------------------------------------------- 复制代码
mkdir -p "$APP_DIR"
info "复制代码到 $APP_DIR ..."
rsync -a --delete \
    --exclude='.git' \
    --exclude='.venv' \
    --exclude='target' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.DS_Store' \
    --exclude='core/models' \
    --exclude='release' \
    --exclude='deploy' \
    --exclude='system.env' \
    --exclude='tests' \
    --exclude='docs' \
    --exclude='skills' \
    --exclude='Dockerfile' \
    --exclude='docker-compose.yml' \
    --exclude='.dockerignore' \
    "$REPO_DIR"/ "$APP_DIR"/
info "代码复制完成"

# ---------------------------------------------------------------- 复制模型
# 只复制运行必需的模型：VAD + 关键词唤醒（KWS）。
# 本地 ASR 模型（sherpa-onnx-*）不复制——当前用豆包云端识别。
MODELS_SRC="$REPO_DIR/core/models"
MODELS_DST="$APP_DIR/core/models"
REQUIRED_MODELS=(silero_vad.onnx encoder.onnx decoder.onnx joiner.onnx tokens.txt bpe.model)
# 模型不进 git（encoder.onnx 105MB 超过 GitHub 单文件 100MiB 上限），
# 所以 clone 下来通常没有。策略：本地有就复制，没有就下载后只保留必需文件。
MODELS_URL="https://github.com/coderzc/open-xiaoai-bridge/releases/download/vad-kws-asr-models/models.zip"

have_all_models() {
    local dir="$1"
    for m in "${REQUIRED_MODELS[@]}"; do
        [[ -f "$dir/$m" ]] || return 1
    done
    return 0
}

# 模型缓存：避免每次重装都重新下载 460M。
# 查找顺序：仓库 core/models → ~/.cache/open-xiaoai-bridge/models → 下载
MODELS_CACHE="$HOME/.cache/open-xiaoai-bridge/models"

copy_models_from() {
    local src="$1"
    mkdir -p "$MODELS_DST"
    for m in "${REQUIRED_MODELS[@]}"; do
        cp -f "$src/$m" "$MODELS_DST/$m"
    done
}

if have_all_models "$MODELS_SRC"; then
    copy_models_from "$MODELS_SRC"
    info "模型已从仓库复制（$(du -sh "$MODELS_DST" | cut -f1)）"
elif have_all_models "$MODELS_CACHE"; then
    copy_models_from "$MODELS_CACHE"
    info "模型已从缓存复制（$(du -sh "$MODELS_DST" | cut -f1)）"
else
    warn "本地缺少模型，开始下载（约 460M，只需一次）..."
    command -v unzip >/dev/null 2>&1 || die "需要 unzip 来解压模型包"
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "$TMP_DIR"' EXIT
    ZIP="$TMP_DIR/models.zip"
    if command -v curl >/dev/null 2>&1; then
        curl -L --fail -o "$ZIP" "$MODELS_URL" || die "模型下载失败，请检查网络"
    else
        wget -O "$ZIP" "$MODELS_URL" || die "模型下载失败，请检查网络"
    fi
    unzip -q -o "$ZIP" -d "$TMP_DIR/x" || die "模型解压失败"
    mkdir -p "$MODELS_DST"
    # 下载包里可能多一层 models/ 目录
    SRC_ROOT="$TMP_DIR/x"
    [[ -d "$SRC_ROOT/models" ]] && SRC_ROOT="$SRC_ROOT/models"
    for m in "${REQUIRED_MODELS[@]}"; do
        if [[ -f "$SRC_ROOT/$m" ]]; then
            cp -f "$SRC_ROOT/$m" "$MODELS_DST/$m"
        else
            die "下载包中缺少 $m"
        fi
    done
    info "模型已就绪（$(du -sh "$MODELS_DST" | cut -f1)，已跳过用不到的本地 ASR 模型）"
    # 回填缓存，下次重装不必再下载
    mkdir -p "$MODELS_CACHE"
    for m in "${REQUIRED_MODELS[@]}"; do
        cp -f "$MODELS_DST/$m" "$MODELS_CACHE/$m"
    done
    info "模型已缓存到 $MODELS_CACHE（下次安装免下载）"
fi

# ---------------------------------------------------------------- 编译依赖
echo
info "安装 Python 依赖并编译原生模块（首次约 2-5 分钟）..."
cd "$APP_DIR"
if ! CMAKE_POLICY_VERSION_MINIMUM=3.5 uv sync; then
    die "uv sync 失败，请检查网络与 Rust 工具链"
fi
info "依赖安装完成"

# 清理 Rust 编译缓存：原生模块已装进 .venv，target/ 只是中间产物（约 340M）
if [[ -d "$APP_DIR/target" ]]; then
    rm -rf "$APP_DIR/target"
    info "已清理编译缓存 target/（约 340M）"
fi

# ---------------------------------------------------------------- 配置
mkdir -p "$CONFIG_DIR"
if [[ -f "$CONFIG_DIR/config.env" ]]; then
    info "用户配置已存在，保留: $CONFIG_DIR/config.env"
else
    cp "$REPO_DIR/config.env.example" "$CONFIG_DIR/config.env"
    chmod 600 "$CONFIG_DIR/config.env"
    info "已从模板创建用户配置: $CONFIG_DIR/config.env"
fi

# 架构配置也放 ~/.config：安装目录保持「纯程序」，不留可编辑配置
if [[ -f "$CONFIG_DIR/system.env" ]]; then
    info "架构配置已存在，保留: $CONFIG_DIR/system.env"
else
    cp "$REPO_DIR/system.env" "$CONFIG_DIR/system.env"
    chmod 600 "$CONFIG_DIR/system.env"
    info "已安装架构配置: $CONFIG_DIR/system.env"
fi
# 安装目录里不应有 system.env（代码会优先读 ~/.config 那份）
rm -f "$APP_DIR/system.env"

if [[ -f "$CONFIG_DIR/secrets.env" ]]; then
    info "密钥文件已存在，保留"
else
    cat > "$CONFIG_DIR/secrets.env" <<'EOF'
# 密钥配置。填好后重启 bridge 生效。
# LLM（任意 OpenAI 兼容服务）——必填
LLM_API_KEY=
# 火山引擎 ASR + TTS 共用一个 key——必填
VOLC_API_KEY=
# 联网搜索（Brave）——可选，不填则只能查天气、不能搜新闻
SEARCH_API_KEY=
EOF
    chmod 600 "$CONFIG_DIR/secrets.env"
    warn "已创建密钥模板，请填入 $CONFIG_DIR/secrets.env 后再启动"
fi

# ---------------------------------------------------------------- 角色人设
# 为 config.env 里声明的每个角色补一份 AGENTS.md（人设），已存在则保留。
# 不补的话程序会退回内置通用人设，角色的「性格」就丢了。
PERSONA_TPL="$REPO_DIR/assets/role-persona.example.md"
if [[ -f "$CONFIG_DIR/config.env" && -f "$PERSONA_TPL" ]]; then
    ROLES_LIST=$(grep -E '^ROLES=' "$CONFIG_DIR/config.env" | cut -d= -f2- | tr ',' ' ')
    for rid in $ROLES_LIST; do
        rid=$(echo "$rid" | tr -d ' ')
        [[ -z "$rid" ]] && continue
        rdir="$CONFIG_DIR/roles/$rid"
        mkdir -p "$rdir/memory/archive"
        if [[ -f "$rdir/AGENTS.md" ]]; then
            info "角色 $rid 的人设已存在，保留"
        else
            cp "$PERSONA_TPL" "$rdir/AGENTS.md"
            chmod 600 "$rdir/AGENTS.md"
            info "已为角色 $rid 创建人设: $rdir/AGENTS.md（可自行修改）"
        fi
    done
else
    warn "跳过人设创建（缺少 config.env 或模板）"
fi

# ---------------------------------------------------------------- launchd
[[ -f "$PLIST_SRC" ]] || die "找不到 plist: $PLIST_SRC"
mkdir -p "$HOME/Library/LaunchAgents"
# plist 里的路径要指向安装目录
sed -e "s#__APP_DIR__#$APP_DIR#g" -e "s#__HOME__#$HOME#g" "$PLIST_SRC" > "$PLIST_DST"
plutil -lint "$PLIST_DST" >/dev/null || die "生成的 plist 格式非法: $PLIST_DST"
info "launchd 配置已安装: $PLIST_DST"

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_DST"
info "服务已启动"

# ---------------------------------------------------------------- 健康检查
echo
info "等待服务就绪..."
ok=0
for _ in $(seq 1 30); do
    sleep 2
    if curl -sf http://127.0.0.1:9092/api/health >/dev/null 2>&1; then ok=1; break; fi
done
if [[ $ok -eq 1 ]]; then
    info "服务健康: $(curl -s http://127.0.0.1:9092/api/health)"
    if curl -sf http://127.0.0.1:9100/health >/dev/null 2>&1; then
        info "工具代理健康: $(curl -s http://127.0.0.1:9100/health)"
    else
        warn "工具代理未就绪（不影响主链路，天气/搜索可能暂不可用）"
    fi
else
    warn "服务未在 60 秒内就绪，查看日志: tail -f ~/Library/Logs/open-xiaoai-bridge.log"
fi

echo
echo "============================================"
echo " 安装完成"
echo "============================================"
echo " 程序目录: $APP_DIR"
echo " 配置目录: $CONFIG_DIR"
echo " 日志:     ~/Library/Logs/open-xiaoai-bridge.log"
echo
echo " 常用命令:"
echo "   重启: launchctl kickstart -k gui/$(id -u)/$LABEL"
echo "   停止: launchctl bootout gui/$(id -u)/$LABEL"
echo "   状态: launchctl list | grep openxiaoai"
echo
echo " 别忘了填密钥: $CONFIG_DIR/secrets.env"
echo " 仓库目录现在可以安全删除: $REPO_DIR"
echo
