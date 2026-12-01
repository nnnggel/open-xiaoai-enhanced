# Open-XiaoAI Enhanced — 小爱音箱接入 AI 大模型

把小米小爱音箱（OH2P）改造成接入 **任意 OpenAI 兼容大模型** 的语音助手。

- 唤醒词：**小黑小黑** / 你好小黑
- 打断：系统原生「小爱同学」
- LLM 可换：DeepSeek、OpenAI、Ollama、vLLM、LM Studio、通义千问、Kimi……只要支持 `/v1/chat/completions`

本仓库包含**被我们深度改造的 server 端**，以及**上游 client 源码 + 一处必要修补**。

| 目录 | 角色 | 运行位置 | 说明 |
| --- | --- | --- | --- |
| [`open-xiaoai-bridge/`](./open-xiaoai-bridge) | server | 本机（与音箱同局域网） | Python bridge：VAD→KWS→ASR→LLM→TTS 全链路（**已深度改造**） |
| [`open-xiaoai-client/`](./open-xiaoai-client) | client | 音箱（刷机后） | 上游源码 + 1 处录音自愈修补（见下） |
| [`deploy/`](./deploy) | 部署 | 本机 + 音箱 | launchd 服务配置 + 音箱自启脚本 |
| [`docs/`](./docs) | 文档 | — | 使用说明、维护说明 |
| `release/` | 产物 | 本机（**不进 git**） | 编译好的 musl client、刷机固件 |

### 关于 `open-xiaoai-client/` 为什么留一份

上游项目 <https://github.com/idootop/open-xiaoai> **已停止维护**（其 README 顶部标注「本项目已停止
维护，不再提供更新与支持」）。这个 client 是音箱能跑起来的前提——它负责连服务端、上传麦克风
音频、播放 TTS，一旦上游仓库消失，重新刷机、重编译都会失去依据。

所以这里保存一份快照（上游 commit `bc3396c`，2026-04-04，已移除其 `.git`）：

- **只有一处必要修补**：`packages/client-rust/src/services/audio/record.rs` 的录音线程
  改为「监督任务」——`arecord` 退出或卡死时 1 秒后自动重拉。上游原逻辑是直接停录、
  等 server 重新下发 `start_recording`，而该指令幂等，与状态回落竞争会被短路成空操作，
  导致录音永久停摆（表现为「唤醒正常、说话却检测不到、超时退出」）。
- **不参与服务端安装**：安装 bridge 时不会被复制进安装目录
- **备份 + 可重建**：将来重编 client 或重新刷机时，源码就在手边

本仓库 `release/client-musl/client` 就是用这份源码编译的（musl 静态交叉编译，
二进制不进 git），编译与刷机步骤见
[`docs/维护说明.md`](./docs/维护说明.md#二音箱端open-xiaoai--client)。

## 架构速览

```
音箱(OH2P)                         本机(局域网)
┌─────────────────────┐   WebSocket   ┌──────────────────────────┐
│ Rust client (musl)  │ ────────────► │ bridge (:4399)           │
│  上传麦克风 PCM/事件  │               │  VAD → KWS(小黑小黑)      │
│  aplay 播放 TTS      │ ◄──────────── │  ASR(豆包 flash)          │
└─────────────────────┘   播放/录音命令 │  LLM(OpenAI 兼容,经代理)  │
                                      │  TTS(豆包 Seed 2.0)        │
                                      │  内嵌工具代理 (:9100)      │
                                      │    └ 天气 + Brave 搜索    │
                                      └──────────────────────────┘
```

- 唤醒词：**小黑小黑 / 你好小黑**（唤醒词归角色，写在 `~/.config/open-xiaoai-bridge/config.env` 的 `ROLE.<id>` 第三段）。
- 打断播报：喊系统原生 **小爱同学**（固件写死，不可换）。
- 退出对话：说 **退出 / 再见 / 闭嘴 / 结束对话 / 不聊了 / 拜拜 / 退下 / 下去吧**。

## 快速开始

1. **刷机（一次性）**：用上游 [`open-xiaoai`](https://github.com/idootop/open-xiaoai) 的 `packages/client-patch/` 制作 patched 固件，再用 `packages/flash-tool/` 烧录到音箱 system0。烧完 SSH `root@<音箱IP>`（默认密码 `open-xiaoai`）。
2. **部署 client**：把 `release/client-musl/client` 和 `deploy/init.sh` 传到音箱 `/data/open-xiaoai/client` 与 `/data/init.sh`。
3. **启动 server**：在本机 `open-xiaoai-bridge/` 下装好依赖、配置密钥，跑 `scripts/start.sh`（或用 `deploy/` 里的 launchd plist 常驻）。工具代理已内嵌，无需单独启动。
4. **建用户配置**：`cp open-xiaoai-bridge/config.env.example ~/.config/open-xiaoai-bridge/config.env`（按需修改）。
5. **配置密钥**：建 `~/.config/open-xiaoai-bridge/secrets.env`，写入 `LLM_API_KEY` / `VOLC_API_KEY` / `SEARCH_API_KEY`（详见 [`docs/维护说明.md`](./docs/维护说明.md)）。
   - 注意：`LLM_BASE_URL` 指向的本机 `127.0.0.1:9100` 只是 bridge **内嵌的工具代理**（加天气/搜索工具），它会把请求转发到 `LLM_UPSTREAM_URL`（默认为 DeepSeek 官方，可改成任何 OpenAI 兼容服务）。所以 `LLM_API_KEY` **必须配置且账户有余额**。

详细步骤见 [`docs/使用说明.md`](./docs/使用说明.md) 与 [`docs/维护说明.md`](./docs/维护说明.md)。

## 给 AI 助手的说明

本仓库 = 一个可运行的小爱音箱「第三方大脑」部署（server 端）。`open-xiaoai-bridge/README.md` 顶部有更细的 AI 说明，改造前先读。三条硬约束：

1. **密钥不进 git**：所有 key 走 `secrets.env` 或环境变量，禁止硬编码到 `config.py` 或任何源码。
2. **别打断运行链路**：server 靠 launchd 常驻、靠 Rust `native/` 扩展与设备 `aplay`/`arecord` 交互；改 `core/`/`native/` 后要重启服务，改 `config.env` 也要重启（启动时读一次），改角色 `AGENTS.md` 则下次对话即生效。
3. **产物不进 git**：固件 `.bin/.squashfs`、编译出的 musl client、`target/`、`.venv/`、`core/models/` 一律本地保留或放 `release/`，不要提交。

## 许可证

bridge 保留原项目 LICENSE（MIT）。本仓库的私有改造部分仅作个人使用参考。
