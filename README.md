# Rosemary

简体中文 | [English](README_EN.md)

> *"There's rosemary, that's for remembrance; pray, love, remember."* — William Shakespeare, *Hamlet*
>
> 迷迭香的花语是「回忆与铭记」。Rosemary 想做的不是冷冰冰的数据库，而是给你的 AI 一本可以翻页、白盒可控、真正记得住彼此的记忆手账。

Rosemary 是一个开源、可自托管的 AI 长期记忆库（支持 MCP 协议）。它把 AI 记住的每一天日记、长期专题、重要人物与跨窗留话，收进一本打开浏览器就能亲手翻阅和修改的活页手账里——日常与私密严格分界，单文件本地存储，彻底告别“黑盒记忆越聊越乱、想删删不掉、私密内容串台”的烦恼。

> 想把 Rosemary 教给你的 AI 用，请看操作手册 [PROMPT.md](PROMPT.md)；想了解系统架构与设计细节，请看 [DESIGN.md](DESIGN.md)。

| 白昼视图（日常明聊） | 夜色视图（完整视野） |
| :---: | :---: |
| ![Rosemary 白昼手账视图](docs/images/dashboard-day.png) | ![Rosemary 夜色手账视图](docs/images/dashboard-night.png) |

---

## 核心亮点

1. **活页手账风 Web Dashboard，白盒看得见、改得了**
   部署完打开浏览器就是一本带封面锁的活页手账（自适应桌面端与手机端）。内置 **7 个核心页签**——**Daily**（月历、周摘要、半年大事年表与单日详情编辑）、**桶**（长期主题与项目本）、**人物**（关系星图与关联日记）、**留话**（跨窗口交接明信片）、**开机底色**（人设、规则与喜好雷区）、**召回**（自动浮现日志与在线试测）、**设置**（回收站、队列监控、导出与数据迁移）；右上角还有 **锚点 / 提醒 / 待审** 3 枚随时可翻开的顶部便签，以及全局搜索框。AI 记了什么、为什么被召回，你都能随时亲眼核对、亲手修改。

2. **严格明暗隔离，外加清净写代码模式**
   内置三种开机视角：日常聊天用 `day`（纯明区，暗区记忆彻底隐形——连日期、标题、书签、提醒和统计数字都不会露馅）；完整陪伴用 `night`（明+暗完整视野，加载私密底色与私密专题）；专注干活用 `code`（只带基础信息、编码规范和代码项目本，不塞日常流水账）。

3. **自然日/周分层摘要 + 可控自动浮现**
   过往日记按自然日和自然周自动沉淀成清晰概览，每次开新对话既省上下文又记得牢，需要细节时再按需翻原文。搭配自动浮现接口与 Hook 模板，聊到熟悉的话题、人物或喜好忌口时，AI 会自然想起相关旧事，绝不生硬抢话，也不靠猜来编造细节。

4. **克制的 8 个 MCP 工具**
   全部能力收敛在 8 个边界清晰的工具里，模型学得快、调用稳，完整用法与避坑指南见 [PROMPT.md](PROMPT.md)：

   | 工具 | 一句话说明 |
   | :--- | :--- |
   | `wake` | 开新窗口时只读加载开机底色、近期日/周摘要与活跃近况（支持 `day` / `night` / `code`） |
   | `ink` | 写下新的日记、主题本进展或开机底色，写入即刻可搜 |
   | `recall` | 搜旧记忆（自然语言混合检索、精确匹配，或随机闪回一条旧日记） |
   | `leaf` | 精确翻阅整本或单条原文、列目录、查看后台状态与待审冲突 |
   | `mend` | 局部改字、重写、撤回、调密级、移入回收站、还原或归档主题本 |
   | `bookmark` | 记录持续近况锚点（正计时天数、倒计时、进行中事项与多窗接力进度） |
   | `remind` | 管理待办与定时/周期提醒（未到期或延后时不打扰开机视野） |
   | `postcard` | 按频道留下跨窗口交接话，保留历史、不阅后即焚 |

5. **单 SQLite 文件自托管，30 天回收站防误删**
   全部数据存放在一个 SQLite 文件中，搬家和备份都很轻松。AI 执行删除只会把记忆移进 30 天回收站，随时可一键还原；**不可逆的永久物理删除仅限人类在 Web 设置页或命令行二次确认执行**，也支持一键按明暗分开导出纯 Markdown 归档。

---

## 5 分钟快速上手

> **零外部 API 也能先跑起来**：Rosemary 不强制绑定任何外部大模型或 Embedding 服务。哪怕把 LLM 和 Embedding 配置全部留空，只要填好访问密钥，就能直接用本地中文关键词检索 + 规则摘要跑起完整服务与 Web Dashboard；后续想升级语义检索、自动摘要和自动浮现过滤，再随时补上兼容 OpenAI 格式的模型接口即可（支持 DeepSeek、硅基流动、Gemini、OpenRouter、Ollama 等）。

### 第一步：选择一种方式启动服务

#### 方式 1：Railway 云端部署（最省心）

1. 将本仓库导入或部署到 [Railway](https://railway.app/)（会自动识别仓库根目录的 [`Dockerfile`](Dockerfile)）。
2. 在项目的 **Variables** 中配置以下核心环境变量：
   - `ROSEMARY_AUTH_TOKENS`：**必填**，访问密钥（建议用 `openssl rand -hex 32` 生成一串长随机字符，多个密钥用英文逗号分隔）。
   - `ROSEMARY_DB_PATH=/data/rosemary.db`：**必填**，指向持久化目录。
   - `ROSEMARY_USER_TZ=Asia/Shanghai`：按你的所在时区填写。
   - `ROSEMARY_MCP_STATELESS_HTTP=true`：**云端推荐开启**，避免远程代理或无粘性 MCP 客户端断连报错。
   - `PORT=8000`：容器默认监听 `8000` 端口（在 Railway Networking 中将公开域名指向 `8000`）。
3. **务必挂载持久化 Volume**：在服务设置里新增一个 Volume，挂载路径填写 **`/data`**。如果不挂载 Volume，每次重新部署容器重置，SQLite 数据库都会丢失。
4. 部署成功后，打开 Railway 分配的域名即可看到 Web 手账封面，输入 `ROSEMARY_AUTH_TOKENS` 解锁使用。

#### 方式 2：Docker 单容器

```bash
cp .env.example .env
# 编辑 .env，至少修改 ROSEMARY_AUTH_TOKENS

docker build -t rosemary:latest .
docker run -d \
  --name rosemary \
  -p 8000:8000 \
  --env-file .env \
  -v rosemary_data:/data \
  rosemary:latest
```

#### 方式 3：本地 Python（3.11+）

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env
# 编辑 .env，至少修改 ROSEMARY_AUTH_TOKENS（本地运行可把 ROSEMARY_DB_PATH 改为 data/rosemary.db）

rosemary serve --host 0.0.0.0 --port 8000
```

启动后，常用入口如下：
- **Web Dashboard（记忆手账）**：`http://127.0.0.1:8000/`（或 `/dashboard`）
- **健康检查**：`http://127.0.0.1:8000/health`（公开接口，不含敏感信息）
- **MCP 远程端点**：`http://127.0.0.1:8000/mcp`

---

### 第二步：连上你的 AI

#### 接入方式 A：MCP Streamable HTTP（云端部署 / 远程连接推荐）

将支持远程 MCP（Streamable HTTP）的客户端指向 `/mcp`，鉴权支持两种方式：
- **推荐**：通过请求头传递 `Authorization: Bearer <你的token>`
- **兼容**：若客户端不支持自定义 Header，可直接拼接查询参数 `https://<你的域名>/mcp?token=<你的token>`

通用 MCP JSON 配置示例：

```json
{
  "mcpServers": {
    "rosemary": {
      "url": "https://<你的域名>/mcp",
      "headers": {
        "Authorization": "Bearer <你的token>"
      }
    }
  }
}
```

> **远程连接提示**：部署在 Railway、反向代理后面，或使用不保持会话状态的 MCP 客户端时，请务必在服务端环境变量中设置 `ROSEMARY_MCP_STATELESS_HTTP=true`。

#### 接入方式 B：MCP stdio（纯本地客户端直连）

如果你在本地直接运行支持 stdio 的 MCP 客户端（如 Claude Desktop、Claude Code、Cursor 等）：

```json
{
  "mcpServers": {
    "rosemary": {
      "command": "rosemary",
      "args": ["stdio"],
      "env": {
        "ROSEMARY_DB_PATH": "/你的路径/data/rosemary.db",
        "ROSEMARY_USER_TZ": "Asia/Shanghai"
      }
    }
  }
}
```

#### 关键一步：把 `PROMPT.md` 喂给你的 AI

连上 MCP 工具后，强烈建议把仓库里的 [**`PROMPT.md`**](PROMPT.md) 放进 AI 的系统提示词（System Prompt）、项目指令或自定义 Skill 中。这份手册用最精简的话教会 AI 什么时候该 `wake`、跨午夜怎么归日期、怎么拆分明暗记忆以及如何避免常见误用，能显著提升日常陪伴与记录体验。

---

## 进阶与运维

以下内容面向有长期自托管、定时备份、自动浮现或旧数据迁移需求的用户，按需展开查看。

<details>
<summary><strong>常用运维 CLI 命令表</strong></summary>

所有子命令均支持通过 `--db <path>` 临时覆盖 `ROSEMARY_DB_PATH`。

| 命令 | 说明 |
| :--- | :--- |
| `rosemary serve [--host 0.0.0.0] [--port 8000]` | 启动单进程 HTTP 服务（包含 Web Dashboard、`/mcp`、REST API、`/recall-hook` 及内置后台维护线程） |
| `rosemary stdio` | 通过 stdio 协议运行本地 MCP 服务 |
| `rosemary worker [--once \| --drain] [--max-jobs 100]` | 手动运行异步切片、向量化与摘要任务队列 |
| `rosemary backup --output <path.db>` | 生成经完整性校验的热备份快照，记录最近备份时间并打印 SHA-256 |
| `rosemary export --output <dir> [--include-dark] [--no-archived]` | 明暗分开导出纯 Markdown 目录（`<dir>/light/` 与可选 `<dir>/dark/`） |
| `rosemary purge --entry-id <id> --yes` | **仅限人类**：立即永久物理清除某条记录及其派生数据（必须带 `--yes`） |
| `rosemary gc-trash` | 清理回收站中已超过保留期（默认 30 天）的条目 |
| `rosemary reindex-embeddings [--batch-size 32] [--clear-old-models]` | 更换 Embedding 模型时在线重建向量，期间自动平滑回退到关键词检索 |
| `rosemary migrate-ob --source <path> [--dry-run] [--split-mode rule\|llm]` | 预览或执行旧版 OB 归档迁移（支持断点续传与多种导出格式） |
| `rosemary seal-summaries [--force-days N]` | 手动对过往未封账的每日与自然周摘要执行汇总封账 |

</details>

<details>
<summary><strong>关键环境变量速查表（完整说明见 <code>.env.example</code>）</strong></summary>

完整模板与注释请直接查看 [`.env.example`](.env.example)。下表列出最常用的配置项：

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `ROSEMARY_DB_PATH` | `data/rosemary.db` | SQLite 数据库文件路径（容器内默认为 `/data/rosemary.db`） |
| `ROSEMARY_AUTH_TOKENS` | 空 | 访问密钥，支持英文逗号分隔多个密钥以便轮换 |
| `ROSEMARY_USER_TZ` | `Asia/Shanghai` | 用户时区，决定日记归属日期与提醒时间 |
| `ROSEMARY_DAY_CUTOFF` | `00:00` | 业务日切天点（`HH:MM`），夜猫子可设为 `03:00` 或 `04:00` |
| `ROSEMARY_TRASH_RETENTION_DAYS` | `30` | 回收站保留天数 |
| `ROSEMARY_MCP_STATELESS_HTTP` | `false` | 无状态 MCP 模式；云端托管或反代后建议设为 `true` |
| `ROSEMARY_EMBEDDED_WORKER` | `true` | `rosemary serve` 是否启用内置后台线程（注意：仅单进程运行，勿配多 worker） |
| `ROSEMARY_LLM_BASE_URL` / `API_KEY` / `MODEL` | 空 | 兼容 OpenAI 接口的通用派生大模型（留空则纯本地规则运行） |
| `ROSEMARY_GATE_LLM_*` / `ROSEMARY_SUMMARY_LLM_*` | 空 | 可选双槽位拆分：分别用于「召回过滤/冲突判断」与「摘要/切段」，留空自动回退通用 LLM |
| `ROSEMARY_EMBED_BASE_URL` / `API_KEY` / `MODEL` | 空 | 兼容 OpenAI 接口的 Embedding 模型（留空则纯中文关键词检索） |
| `ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION` | `true` | 是否允许暗区正文发往外部模型；设为 `false` 可让暗区原文绝对留在本地 |
| `ROSEMARY_RECALL_HOOK_GATE_ENABLED` | `true` | 是否开启 `/recall-hook` 自动浮现相关性过滤闸 |
| `ROSEMARY_CONFLICT_DETECTION_ENABLED` | `true` | 是否开启后台事实冲突检测 |
| `ROSEMARY_BACKUP_MONITOR_ENABLED` | `false` | 开启后，超过 48 小时未成功备份会在 `wake` 中提醒 |
| `ROSEMARY_TRUSTED_PROXY_IPS` | 空 | 反向代理可信 IP/CIDR 列表（留空则忽略客户端伪造的转发头） |

</details>

<details>
<summary><strong>热备份与 <code>age</code> 加密安全提醒</strong></summary>

> **安全红线**：Rosemary 的 SQLite 数据库同时存有日常与私密记忆。**切勿直接 `cp` 正在运行中的 `.db` 文件**（可能损坏数据），也**切勿将明文备份上传到任何网盘或公开/私有代码仓库**。

1. **推荐方案：本地脚本热备 + `age` 公钥加密**
   - 直接使用仓库自带的 [`scripts/backup.sh`](scripts/backup.sh) 配合 `cron` 或 `systemd timer` 定时运行：自动完成热快照、完整性校验、`gzip` 压缩、`age` 公钥加密并上传到私有仓库 / `rclone` / 本地归档目录。
   - 请在**离线环境**生成 `age` 密钥对（`age-keygen -o rosemary-backup.key`）：
     - 服务器上**只放公钥**（`AGE_RECIPIENT=age1...`）。
     - **私钥严禁留在服务器上**，请离线保存在至少 2 处不同介质中（如加密 U 盘 + 密码管理器或纸质备份）。
2. **定期演练恢复（每月一次）**
   ```bash
   age -d -i /offline/rosemary-backup.key rosemary-YYYYMMDDTHHMMSSZ.db.gz.age | gunzip > test-restore.db
   sqlite3 test-restore.db "PRAGMA integrity_check;"
   ```
   > **恢复注意**：正式替换数据库文件前，**必须先停止 Rosemary 服务，并删除旧的 `.db-wal` 和 `.db-shm` 文件**，再移入恢复后的 `.db`，避免旧日志回放导致损坏。
3. **关于远程备份接口**
   - `GET /api/backup/v1/snapshot` 默认处于关闭状态（`ROSEMARY_BACKUP_ENDPOINT_ENABLED=false`）。只有在无 SSH 权限的云托管环境才建议显式开启，并为其单独配置不同于主密钥的 `ROSEMARY_BACKUP_TOKEN`。

</details>

<details>
<summary><strong>自动浮现 Hook 模板指引（<code>examples/hooks/</code>）</strong></summary>

如果你想让 AI 在每轮聊天前自动根据当前话题翻出相关旧记忆（无需手动调 `recall`），可以直接接入服务端 `POST /recall-hook` 接口，或复用仓库 [`examples/hooks/`](examples/hooks/) 下开箱即用的两个模板：

- [**`claude_code_recall_hook.py`**](examples/hooks/claude_code_recall_hook.py)：面向 Claude Code `UserPromptSubmit` 的 Hook 脚本。自动跳过心跳、斜杠命令与纯寒暄，按对话与明暗模式隔离近期上下文，并在本地缓存已浮现条目避免反复刷屏。
- [**`telegram_bridge_recall_hook.py`**](examples/hooks/telegram_bridge_recall_hook.py)：面向 Telegram 桥接机器人的辅助脚本，除常规自动浮现外，还支持在纯问候场景下按本地冷却和低概率触发一次随机旧日记闪回。

两个模板均遵循**故障放行（fail-open）**原则：服务超时、未配置密钥或网络异常时静默跳过，绝不卡住正常聊天。常用环境变量：
- `ROSEMARY_URL`：Rosemary 服务地址（默认 `http://127.0.0.1:8000`）
- `ROSEMARY_TOKEN`：访问密钥（`ROSEMARY_AUTH_TOKENS` 中的任一值）
- `ROSEMARY_RECALL_MODE`：`light`（默认，仅明区）或 `dark`（明+暗完整模式）

完整参数列表见两个脚本文件顶部注释；如需微调检索门槛，也可参考 [`scripts/eval_retrieval.py`](scripts/eval_retrieval.py) 进行离线评估。

</details>

<details>
<summary><strong>旧版 OB 数据迁移指引</strong></summary>

如果你此前使用过旧版 OB 记忆库，Rosemary 原生支持读取 `.obplain.tar`、解压目录、`JSON`、`JSONL` 与 `SQLite` 导出包，提供**可视化界面**和**命令行**两种迁入方式：

- **方式 1（推荐新手）：Web Dashboard 可视化导入**
  进入手账的 **设置** 页签，上传旧版归档包即可先预览合并方案与明暗分类，确认无误后再一键提交导入。
- **方式 2：命令行 Dry-Run 预览 + 断点续传导入**
  ```bash
  # 1. 只读预览（不改动数据库，检查分类与待确认项）
  rosemary migrate-ob --source /path/to/backup.obplain.tar --dry-run

  # 2. 正式执行导入（默认低成本规则切分，重复运行安全幂等，可断点续传）
  rosemary migrate-ob --source /path/to/backup.obplain.tar --split-mode rule
  ```
  默认情况下，从完整归档包迁入的历史主题本会自动设为归档态（可正常被 `recall` 搜到，但不挤占开机上下文）；如需保留活跃状态，可附加 `--keep-topics-active`，或用 `--exclude-id <id>` 排除指定条目。

</details>

---

## 更多文档

- [PROMPT.md](PROMPT.md) — 写给 AI 的 8 工具实战操作手册（建议放进系统提示词或 Skill）
- [DESIGN.md](DESIGN.md) — 完整架构设计、明暗隔离机制与数据模型说明
- [.env.example](.env.example) — 完整环境变量配置模板
