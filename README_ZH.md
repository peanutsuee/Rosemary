# Rosemary

[English](README.md) | 简体中文

本地优先、白盒可控的纯 SQLite MCP 记忆库——内置严格明暗隔离、自然周无缝阶梯摘要、中文双路检索（BM25 + 向量 RRF + 跨话题联想线索 `cues`）、1.5 期陪伴与多窗协作工具、v1.1 伴侣判据闸 `/recall-hook` 自动浮现、内置六环手账风格 Web Dashboard 以及单容器自托管方案。

完整架构规格见 [DESIGN.md](DESIGN.md)，面向大模型的工具操作手册见 [PROMPT.md](PROMPT.md)。

---

## 核心概念与特性

- **三类本子，各管各的**：
  - `diary:YYYY-MM-DD`（每日日记）：按**事件实际发生时间**（`occurred_start` + `recorded_tz`）与可自定义切天点 `DAY_CUTOFF`（默认 `00:00`）归属业务日。日/周摘要严格只扫 `diary`，绝不混入主题本。
  - `topic:<slug>`（长期主题/项目本）：支持轻分类 `category`（默认 `code`，可选 `idea` / `personal` 等）、单向锁定密级 `fixed_sensitivity`（`light` | `dark`）、手动结项（`archived`）以及再次写入自动复活。暗区主题本在 `day`、`code` 和所有 `include_dark=False` 调用下彻底隐形，仅在 `wake(mode="night")` 中列出。
  - `boot:*`（内置开机底色本）：默认包含 `boot:profile` 与 `boot:rules`（明区，适用 `day`/`night`/`code`）、`boot:code_rules`（明区，适用 `code`）以及 `boot:intimate`（暗区单密级隔离，仅在 `night` 加载）；另支持可选明区 `boot:preferences` 承载零向量确定性喜好/雷区便签。所有 `boot:*` 均禁止通过 `mend(soft_delete)` 删除。
- **三种 `wake` 开机模式（`day` / `night` / `code`）**：
  - `day`（默认，白昼明聊）：纯明区视图，零暗区存在性泄露（不露暗区日期戳、暗区主题本名、暗区书签/提醒/明信片、暗区告警数或暗区裁剪 ID）。
  - `night`（夜色完整聊）：明+暗完整视图，加载 `boot:intimate`、合并 `full` 轨摘要、活跃暗区主题本目录以及明+暗书签/提醒/明信片。
  - `code`（清净写代码模式）：加载 `boot:profile` + `boot:rules` + `boot:code_rules` + 活跃明区 `code` 主题本、精简单行 `global` 书签、`code` 书签（带近期打卡记录）与代码频道明信片，不灌日常流水账且零暗区泄露。
- **完整 8 个 MCP 工具（封顶不膨胀；不可逆 `purge` 仅限人类命令行）**：
  - **一期（5 个基础工具）**：
    - `wake`：只读 Prompt-Cache 友好开机视图（严格静态前缀 → `---动态区---` → 动态后缀）。MCP 出口严格瘦身为 `{"mode", "rendered_text", "truncated"}`（不重复吐 3 份原文，不在 `rendered_text` 前放 `current_time` 等动态字段），默认 `lazy_seal=False` 不阻塞同步封账；静态摘要段附「仅为压缩概览、核对原话请调 `leaf`」声明；动态区为每条兜底片段/书签/提醒/明信片直接附带可操作 ID，并在今日兜底超 10 条、脏日超 5 条/超 160 字、书签日志超 5 条、待处理冲突超 5 条或超出 `token_budget` 裁剪极限时明报省略与续读入口；开启可选 `ROSEMARY_RESPONSE_SEAL` 时仅在动态区最末尾追加 `seal: ...`；REST `/api/v1/wake` 保留完整结构。
    - `ink`：秒落盘写入并同步建立 FTS5 索引；支持 `idempotency_key`（同 key 不同内容报 409，暗→明冲突隐藏暗区 `existing_entry_id`）、5 分钟窗口防重与透明回执 `dedup_reason`（`"idempotency_key"` | `"recent_window"`）、`allow_duplicate=False`（需要时显式强写）以及非 `verbatim` 正文含成对中文引号时的 `quote_reminder` 提醒（fresh/幂等/窗口防重均一致返回）。
    - `leaf`：精确翻页读取原文、文档目录、派生状态与冲突清单（`action`: `"get_doc"` | `"list_docs"` | `"get_entry"` | `"derivation_status"` | `"list_conflicts"`，支持 `status`: `"pending"` / `"superseded"` / `"dismissed"` / `"all"`），严格校验按 `action` 参数白名单（`400 unsupported_parameters`），每条原文固定返回 `occurred_start`、`recorded_tz`、`diary_date` 与 `created_at`。
    - `recall`：中文 BM25（内置停用词过滤，长口语句自动走实词 `OR`）+ 向量 RRF（融合正文与跨话题 `cues` 向量，按 Embedding 模型标定表自动匹配余弦门槛，未标定模型安全退化为仅参与排序不单独入榜，允许 0 召回；`embed_texts` 在 SQLite 读事务外执行并采用 `math.sumprod` 加速），支持 `mode="flashback"`（`scope` 为空时默认仅抽 `diary` 且仅抽 `allow_resurface=1`，无更早记录直接返回 `[]` 不硬抽近 7 天）；返回 `total`（本页）、`total_matched`（真实匹配总数）、`has_more`、每条命中的 `author` 来源字段及可选 `response_seal`；日记按 `diary_date` 过滤，默认 `include_dark=False`，自动排除 `boot` 与沉底片段。
    - `mend`：严格匹配的 `patch_entry`、`edit_entry`、`undo_entry`（重跑词表与明区 `boot` 分词同步）、`set_sensitivity`、`set_resurface`（切换主动浮现资格 `allow_resurface`）、30 天回收站 `soft_delete`、`restore`、`set_doc_status`、冲突治理 `supersede_part`（重拆片段自动保留过期沉底标记）/`dismiss_conflict` 与 `retry_derivation`。**写路径默认 `include_dark=False`**（纯暗对象隐藏为 404，修改混合条目暗段需 `include_dark=True`）；4 类高危操作（暗→明降密、`edit_entry`/`undo_entry` 移降暗段、`soft_delete(doc_id=...)` 整本软删）实行**两阶段预览 + 300 秒一次性 `confirm_token`**；`soft_delete`/`restore` 禁止同时传 `entry_id` 与 `doc_id`；禁止软删任何 `boot:*`；修改 `author="user_quote"` 正文时自动降级为 `"mixed"` 并附引号提醒；严格校验按 `action` 参数白名单。**绝不提供 `purge`**。
  - **1.5 期（3 个陪伴与多窗协作工具，均执行严格 `action` 参数白名单与写路径 `include_dark=False` 404 隔离）**：
    - `bookmark`：活状态书签（`since` 过切天自动 `+1` 且超 30 天未动温和提醒、`countdown` 截止日锚点到期自动收起、`ongoing`），独立 `bookmark_logs` 表实现多窗并发安全 `append_log`（开机展示最近 5 条，传 `bookmark(action="list", bookmark_id=...)` 可查全部未截断可见 `logs`；未传 `idempotency_key` 时自带 600 秒短窗防重），支持 `scope`（`global` | `talk` | `code`）隔离与 `idempotency_key` 409 防重（自动升暗/继承暗后同参重试可正确幂等放行）。
    - `remind`：独立待办与定时/周期提醒（`daily` / `weekly` / `monthly` / `yearly` / `every_n_days`），周期提醒持久化 `anchor_due_at` 防止月末 31 日 / 闰日 2/29 多次完成后日期漂移；`complete` 支持可选 `idempotency_key`（重试绝不跳两期），一次性提醒重复 `complete` 幂等返回 `already_completed=True`；未到期或延后（`snooze`）期间不占 `wake` 视野，支持软删除与 `upsert` `idempotency_key` 409 防重。
    - `postcard`：按频道（`talk` / `code` / 自定义频道，不区分大小写）隔离的跨窗交接明信片——`write` 永远追加不互顶，支持 `idempotency_key`、600 秒短窗防重与成对引号 `quote_reminder`；`list`/`wake` 严格只读不阅后即焚；`archive` 归档但保留历史。
- **工程可靠性与隐私铁律**：
  - **读写双向明暗隔离与单向棘轮**：全写入面单事务露骨词表硬底线、`source_entry_id` + `sensitivity_links` 暗属性自动继承、`light -> dark` 原子零空窗抹空明摘要、全工具 `idempotency_key` 严防暗→明冲突泄露暗 ID、`export_markdown` 自动清理过时 `.md` 残留并转义 Windows 保留文件名，以及全链路单向联动升暗。
  - **双槽位 LLM 与单容器内置后台维护线程**：支持将「小闸/分类与冲突核验」（`ROSEMARY_GATE_LLM_*`）与「摘要/切段写作」（`ROSEMARY_SUMMARY_LLM_*`）拆成独立模型槽位（留空自动回退 `ROSEMARY_LLM_*`）；`rosemary serve`（严格单进程 uvicorn，禁止 `--workers > 1`）默认开启内置后台守护线程（`ROSEMARY_EMBEDDED_WORKER=true`，`create_app()` 默认关闭以免污染单测），定时驱动 `DerivationWorker.drain()`、`seal_overdue_summaries`、`purge_expired_trash`、`purge_old_recall_logs`（30 天滚动清理）与安全超时（默认 `>= 900s` / 15 分钟）僵尸 `running` 任务回收；启动即挂 `install_log_redaction_filter` 覆盖 `uvicorn.access`/`uvicorn.error`/`rosemary.access`。
  - **暗区外部派生边界与双门冲突检测隔离**：`ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION`（默认 `true`）控制暗区是否发往外部模型/向量服务（设为 `false` 时强制本地 `rule_split`、跳过暗区外部向量与外发小闸，并走本地规则 `full` 摘要）；后台冲突检测支持独立开关（`ROSEMARY_CONFLICT_DETECTION_ENABLED`）、可配向量门槛（`ROSEMARY_CONFLICT_MIN_SIMILARITY=0.68`）与 `same_fact` + `conflict` 双布尔门控，并在 `worker.py` 中独立 `try/except` 容错，失败绝不连坐 `derive_entry` 重试或标 `failed`；LLM JSON 解析自动剥离推理模型的 `<think>...</think>` 思考块。
  - **摘要源哈希与未完结自然周防护**：日摘要与周摘要（`light` / `full` 双轨）落库前均在 `BEGIN IMMEDIATE` 内重核 `source_hash`；**绝不对未完结的当前自然周封账**，且周封账期间任意单日触发 `stale_discarded=True` 时立即中止本周封账并重入队。
  - **SQLite 启动、读锁与平滑迁移**：仅在 `init_db()` 执行一次 `PRAGMA journal_mode = WAL` 并探测 FTS5 可用性；只读连接 `read_conn()` 强制 `PRAGMA query_only = ON` 且不执行写类 PRAGMA；写事务统一 `BEGIN IMMEDIATE`；当前 Schema 版本为 **`PRAGMA user_version = 6`**（`v1 → … → v6` 全增量平滑迁移，零数据损失；`v5` 新增 `reminders.lead_days`，`v6` 新增 `topic_entry_links`）。
  - **断网不失忆**：`ink` 原文落盘同事务写入直通 FTS5 索引，即使外部派生模型完全不可达，刚写入的内容也能立刻搜到。
- **内置 Web Dashboard（`/` 与 `/dashboard`，同进程托管、零新增依赖）**：
  - **封面鉴权与严格明暗隔离**：静态页壳（`/`、`/dashboard`、`/dashboard/assets/*`）免鉴权直出，打开为 3D 硬壳手账封面，输入 `ROSEMARY_AUTH_TOKENS` 中的 Token 解锁；全部 `/api/v1/dashboard/*` 数据接口统一走 Bearer / `?token=` 鉴权并严格执行 `include_dark` / `dark_only` 隔离（白昼模式零暗区泄露，夜色模式支持「明+暗」与「仅暗区」切换）。
  - **6 页签 + 顶部 3 枚便签 + 全局搜索**：
    - **Daily**：月历、封账周摘要、近 180 天 `keep_longer` 半年年表、当天详情抽屉（白盒直改 `cues`/`keep_longer`/`allow_resurface`、手动刷选切段/重切、手动挂载日记到主题桶 `topic_entry_links`）。
    - **桶（`topic:*`）**：主题桶新建、编辑、归档，并与关联日记双向跳转。
    - **人物**：基于 `boot:people` / `boot:intimate` 的人物关系星图（触发词零向量命中、不占开机字数）及提及日记反查。
    - **开机底色**：查看/编辑 `boot:*` 各小节、翻阅历史修订版本、软删自定义底色。
    - **召回**：按日期筛选 `recall_logs` 观测记录，并支持页面内直调真实 `/recall-hook` 试测。
    - **设置**：30 天回收站浏览与两阶段 `confirm_token` 物理清除、派生队列监控与失败重试、明暗隔离 Markdown ZIP 导出、OB 老桶可视化导入预览与提交，以及字号偏好持久化与移动端自适应布局。
  - 顶部 3 枚便签随时查看 **锚点（书签）**、**提醒（含 `lead_days` 预告）** 与 **待审（冲突记录）**，顶栏支持 ID 优先全局搜索。
- **可控端自动浮现（v1.1 五步精挑 `POST /recall-hook` 与 CC / TG Hook 模板）**：
  - 服务端五步管线：① 确定性零向量喜好/雷区便签匹配（`boot:preferences`，暗模式额外纳入 `boot:intimate` 与暗书签）；② 短句/指代句结合 `recent_turns` 补全；③ Top-12 宽候选混合检索（融合正文与 `cues` 向量，强制排除 `boot`/软删/`superseded`/`allow_resurface=0`/近 `exclude_recent_days` 天与越权暗区，叠加 `<60` 行纯正则明确过去日期最多 1 条补充）；④ 伴侣判据小闸（`ROSEMARY_RECALL_HOOK_GATE_ENABLED=true`，`temp=0`、关思考、6 秒超时安全降级放行）；⑤ 单条截断（默认 `max_chars_per_item=120` 并附 `[节选 shown/orig字]`）+ 来源标签（`[原话/...]` 仅用于 `is_verbatim` 或非 `llm_split` 的 `user_quote`，改写段标 `[llm_split/...]`）+ 反脑补提示语，无论命中或 0 召回均轻量落 `recall_logs`（`GET /api/v1/recall-logs` 可查）。
  - [`examples/hooks/claude_code_recall_hook.py`](examples/hooks/claude_code_recall_hook.py)（默认 `seen` TTL `12h`）与 [`examples/hooks/telegram_bridge_recall_hook.py`](examples/hooks/telegram_bridge_recall_hook.py)（默认 `seen` TTL `2h`）：内置纯寒暄/纯动作/短情绪整句精确拦截（遇 `还记得`/`上次`/`那次`/`之前说过` 等关键词强制放行）、`<20` 字短指代句按 `(chat_id, mode)` 严格隔离传近 1–2 句上下文；TG Hook 在纯寒暄被常规召回拦截时按客户端本地冷却（默认 `24h`，`(chat_id, mode)` 隔离）+ 低概率（默认 `10%`）只读复用 `POST /api/v1/recall(mode="flashback", limit=1)`。

---

## 快速开始

### 1. 本地 Python（3.11+）

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
cp .env.example .env
# 编辑 .env，配置 ROSEMARY_AUTH_TOKENS 以及可选的 LLM / Embedding 端点
rosemary serve --host 0.0.0.0 --port 8000
```

HTTP、Web Dashboard 与 MCP 接口（数据接口与 MCP 支持 `Authorization: Bearer <token>` 或 `?token=<token>` 鉴权）：
- **Web Dashboard（记忆手账）**：`http://<host>:8000/` 或 `http://<host>:8000/dashboard`（静态页免鉴权，进入后输入 `ROSEMARY_AUTH_TOKENS` 中的 Token 解锁，数据走 `/api/v1/dashboard/*`）
- **MCP Streamable HTTP**：`http://<host>:8000/mcp`（远程反代或无粘性连接器建议开启 `ROSEMARY_MCP_STATELESS_HTTP=true`）
- **MCP stdio**：`rosemary stdio`
- **统一 REST API**：`POST /api/v1/{wake,ink,leaf,recall,mend,bookmark,remind,postcard}`、`GET /api/v1/conflicts` 及 `GET /api/v1/recall-logs`
- **自动浮现 Hook**：`POST http://<host>:8000/recall-hook`（Claude Code 与 Telegram Bridge 接入模板见 [`examples/hooks/`](examples/hooks/)）
- **健康检查**：`GET http://<host>:8000/health`（公开接口，不含任何敏感信息）

### 2. 单容器 Docker

```bash
docker build -t rosemary:latest .
docker run -d \
  --name rosemary \
  -p 8000:8000 \
  --env-file .env \
  -v rosemary_data:/data \
  rosemary:latest
```

---

## 运维命令行（`rosemary`）

| 命令 | 说明 |
|---|---|
| `rosemary serve [--host 0.0.0.0] [--port 8000]` | 启动单进程 FastAPI HTTP + Web Dashboard（`/` 与 `/dashboard`）+ `/mcp` + `/api/v1/*` + `/recall-hook` 服务（自动安装访问日志脱敏、清理 `.backup_tmp/` 残留，按 `ROSEMARY_MCP_STATELESS_HTTP` 配置传输并按 `ROSEMARY_EMBEDDED_WORKER` 启动内置后台维护线程） |
| `rosemary stdio` | 通过 stdio 运行 MCP 服务 |
| `rosemary worker [--once \| --drain] [--max-jobs 100]` | 运行异步派生与摘要工作进程 |
| `rosemary backup --output <path.db>` | 生成经完整性校验的热备份快照（`VACUUM INTO` + `PRAGMA integrity_check`），更新 `last_backup_at` 并输出 SHA-256 |
| `rosemary export --output <dir> [--include-dark] [--no-archived]` | 明暗分开导出纯 Markdown 日记本目录（`<dir>/light/` 与可选 `<dir>/dark/`） |
| `rosemary purge --entry-id <id> --yes` | **仅限人类**：立即不可逆物理清除条目及其全部派生数据（必填 `--yes`） |
| `rosemary gc-trash` | 物理清理回收站中已满 30 天（超过 `purge_after`）的软删条目 |
| `rosemary reindex-embeddings [--batch-size 32] [--clear-old-models]` | 换 Embedding 模型时在线重建正文与 `cues` 向量，期间自动平滑退化为纯 BM25（遵守 `ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION`） |
| `rosemary migrate-ob --source <path> [--dry-run] [--split-mode rule\|llm] [--skip-superseded] [--archive-topics \| --keep-topics-active] [--exclude-id <id>]` | 预览（Dry-Run）并执行可断点续传的 OB 老桶迁移（原生支持 `.obplain.tar` / 解压目录 / `JSON` / `JSONL` / `SQLite`） |
| `rosemary seal-summaries` | 对过往未封账的日记与自然周执行封账汇总 |

所有子命令均支持 `--db <path>` 覆盖 `ROSEMARY_DB_PATH`。

### 关键环境变量速查（完整列表见 [`.env.example`](.env.example)）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ROSEMARY_MCP_STATELESS_HTTP` | `false` | 启用无状态 Streamable HTTP MCP；远程反代/无粘性连接器建议设为 `true` |
| `ROSEMARY_RESPONSE_SEAL` | `""` | 可选轻量防伪暗语（默认关闭）；非空时仅追加于 `wake` 动态区最末尾并在 `recall` 返回 `response_seal` |
| `ROSEMARY_EMBEDDED_WORKER` | `true` | `rosemary serve` 是否启动内置后台守护线程（严禁配 `--workers > 1`） |
| `ROSEMARY_EMBEDDED_WORKER_POLL_INTERVAL` | `5.0` | 内置线程轮询派生队列间隔（秒） |
| `ROSEMARY_EMBEDDED_WORKER_MAINTENANCE_INTERVAL` | `300.0` | 内置线程执行封账/垃圾回收/日志清理/僵尸回收周期（秒） |
| `ROSEMARY_WORKER_STALE_JOB_TIMEOUT_SECONDS` | `900` | 僵尸 `running` 任务安全回收超时阈值（秒，默认 15 分钟） |
| `ROSEMARY_GATE_LLM_*` / `ROSEMARY_SUMMARY_LLM_*` | `""` | 可选 v1.1 双槽位覆盖（小闸与冲突判定 / 摘要与切段）；留空自动回退 `ROSEMARY_LLM_*` |
| `ROSEMARY_RECALL_HOOK_GATE_ENABLED` / `TIMEOUT_SECONDS` | `true` / `6.0` | 是否开启 `/recall-hook` 伴侣相关性小闸及硬超时秒数（超时自动降级放行） |
| `ROSEMARY_MIN_VECTOR_SIMILARITY` | 按模型标定表 | 可选显式余弦门槛覆盖；未显式设置时查内置模型标定表，未标定模型安全退化为仅参与 RRF 排序 |
| `ROSEMARY_CONFLICT_DETECTION_ENABLED` | `true` | 是否开启后台事实冲突检测（`same_fact` + `conflict` 双门） |
| `ROSEMARY_CONFLICT_MIN_SIMILARITY` | `0.68` | 冲突检测向量候选门槛（无向量或禁外发时自动回退 FTS Top 2） |
| `ROSEMARY_TRUSTED_PROXY_IPS` | `""` | 信任的反代 IP/CIDR（逗号分隔）；留空时优先直连 IP，忽略伪造 `X-Forwarded-For` |
| `ROSEMARY_SEEN_TTL_HOURS`（Hook 客户端） | TG `2` / CC `12` | 客户端 `seen.json` 去重冷却时长（小时） |
| `ROSEMARY_FLASHBACK_PROBABILITY` / `ROSEMARY_FLASHBACK_COOLDOWN_HOURS`（TG Hook） | `0.1` / `24` | TG 纯寒暄低频闪回概率与 `(chat_id, mode)` 本地冷却小时数 |

---

## 离线检索评测与向量阈值标定

不同 Embedding 模型的余弦相似度分布差异较大，仓库内置独立离线评测脚本 [`scripts/eval_retrieval.py`](scripts/eval_retrieval.py) 与示例评测集 [`examples/eval_queries.example.json`](examples/eval_queries.example.json)，用于量化命中率、负样本 0 召回误触发率以及各分位余弦值（`p10`–`p95`）以标定 `ROSEMARY_MIN_VECTOR_SIMILARITY`：

```bash
# 1. 本地零依赖 BM25 自检（使用示例评测集）
python scripts/eval_retrieval.py

# 2. 对真实数据库执行 BM25 评测
python scripts/eval_retrieval.py --db-path data/rosemary.db --queries my_eval.json

# 3. 使用已配置的 OpenAI 兼容 Embedding 模型做多阈值扫描（JSON 输出）
python scripts/eval_retrieval.py --mode embed --thresholds 0.35,0.45,0.55,0.65 --json
```

---

## 热备份与加密安全警告

> **高危提醒**：Rosemary 的 SQLite 数据库同时包含**明区与暗区私密记忆**。严禁在运行期直接 `cp` 拷贝 `.db` 文件，更绝不要把明文备份上传至任何云盘或 GitHub！

1. **推荐备份路线（VPS 本地脚本 + `age` 公钥加密）**：
   - 使用 [`scripts/backup.sh`](scripts/backup.sh) 配合 cron / systemd timer 定时执行：
     `VACUUM INTO → PRAGMA integrity_check → gzip → age -r "$AGE_RECIPIENT" → 上传（私有 GitHub Release / rclone / 本地）→ 清理旧包 → 更新 last_backup_at`。
   - 请在**离线环境**生成 `age` 密钥对（`age-keygen -o rosemary-backup.key`）。
   - 服务器上**只放 `age` 公钥**（`AGE_RECIPIENT=age1...`）。
   - **绝不将 `age` 私钥留在服务器上**；请离线保管在**至少两处独立位置**（如硬件加密 U 盘 + 离线密码管理器 / 纸质备份）。
   - **建议每月演练一次解密与恢复**，确保备份真正可用：
     ```bash
     age -d -i /offline/rosemary-backup.key rosemary-YYYYMMDDTHHMMSSZ.db.gz.age | gunzip > test-restore.db
     sqlite3 test-restore.db "PRAGMA integrity_check;"
     ```
2. **双轨备份失败预警**：
   - 在 [`scripts/backup.sh`](scripts/backup.sh) 中配置可选 `BACKUP_ALERT_WEBHOOK`（支持 Telegram / Discord / 飞书等任意推送），失败即时报警。
   - 开启 `ROSEMARY_BACKUP_MONITOR_ENABLED=true`，超过 48 小时未成功备份时 `wake` 动态区会自动温和提醒。
3. **远端热备份 HTTP 接口默认关闭（`ROSEMARY_BACKUP_ENDPOINT_ENABLED=false`）**：
   - 除非同时显式开启 `ROSEMARY_BACKUP_ENDPOINT_ENABLED=true` 并配置与 `ROSEMARY_AUTH_TOKENS` 完全隔离的 `ROSEMARY_BACKUP_TOKEN`（≥ 32 字节），否则 `GET /api/backup/v1/snapshot` 始终返回 `404`。有 SSH / cron 权限的 VPS 建议永久保持关闭。
   - 服务启动时自动清理 `.backup_tmp/` 下因异常崩溃遗留的明文临时快照；流式下载仅在完整字节发送结束后才更新 `last_backup_at`（中途断流不刷成功时间）；鉴权失败限流默认取直连客户端 IP，仅在显式配置 `ROSEMARY_TRUSTED_PROXY_IPS` 时采信反代 `X-Forwarded-For`。

---

## OB 700+ 老桶迁移指南

正式导入前务必先运行只读 Dry-Run 报告，重点核对分流统计、`boot_merge_plan`（避免未标明暗的 pinned 全部落入 `boot:intimate`）、`conservative_dark` 抽样与无时间戳异常清单：

```bash
# 1. Dry-Run 预览（只读，零改库；原生支持 .obplain.tar / 解压目录 / JSON / JSONL / SQLite）
rosemary migrate-ob --source /path/to/backup.obplain.tar --dry-run

# 2. 执行低成本可续传迁移（默认 rule 切段，<=800 字零 LLM 费用，仅对带有效时间戳的近 35 天补摘要；
#    对 .obplain.tar/目录默认自动归档迁入主题本，可用 --keep-topics-active 覆盖，也可用 --exclude-id 排除指定桶）
rosemary migrate-ob --source /path/to/backup.obplain.tar --split-mode rule
```

迁移内置四重保障：自动过滤 OB 软删记录不复活已删数据；兼容 ISO8601 与 Unix 秒/毫秒时间戳（缺失时间戳的老桶落入专门兜底日期且跳过近 35 天摘要，不污染今天）；写入时自动带 `idempotency_key = "ob_migrate:<ob_id>"` 与 `allow_duplicate=True` 防 5 分钟窗口误吞；向量补齐阶段按库内「当前模型仍缺向量的 part」真正断点续算，429/断网后重跑同一条命令即可无缝继续。
