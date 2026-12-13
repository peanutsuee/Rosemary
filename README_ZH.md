# Rosemary

[English](README.md) | 简体中文

本地优先、白盒可控的纯 SQLite MCP 记忆库——内置严格明暗隔离、自然周无缝阶梯摘要、中文双路检索（BM25 + 向量 RRF）、1.5 期陪伴与多窗协作工具、`/recall-hook` 自动浮现以及单容器自托管方案。

完整架构规格见 [DESIGN.md](DESIGN.md)，面向大模型的工具操作手册见 [PROMPT.md](PROMPT.md)。

---

## 核心概念与特性

- **三类本子，各管各的**：
  - `diary:YYYY-MM-DD`（每日日记）：按**事件实际发生时间**（`occurred_start` + `recorded_tz`）与可自定义切天点 `DAY_CUTOFF`（默认 `00:00`）归属业务日。日/周摘要严格只扫 `diary`，绝不混入主题本。
  - `topic:<slug>`（长期主题/项目本）：支持轻分类 `category`（默认 `code`，可选 `idea` / `personal` 等）、单向锁定密级 `fixed_sensitivity`（`light` | `dark`）、手动结项（`archived`）以及再次写入自动复活。暗区主题本在 `day`、`code` 和所有 `include_dark=False` 调用下彻底隐形，仅在 `wake(mode="night")` 中列出。
  - `boot:*`（内置开机底色本）：默认包含 `boot:profile` 与 `boot:rules`（明区，适用 `day`/`night`/`code`）、`boot:code_rules`（明区，适用 `code`）以及 `boot:intimate`（暗区单密级隔离，仅在 `night` 加载）。
- **三种 `wake` 开机模式（`day` / `night` / `code`）**：
  - `day`（默认，白昼明聊）：纯明区视图，零暗区存在性泄露（不露暗区日期戳、暗区主题本名、暗区书签/提醒/明信片、暗区告警数或暗区裁剪 ID）。
  - `night`（夜色完整聊）：明+暗完整视图，加载 `boot:intimate`、合并 `full` 轨摘要、活跃暗区主题本目录以及明+暗书签/提醒/明信片。
  - `code`（清净写代码模式）：加载 `boot:profile` + `boot:rules` + `boot:code_rules` + 活跃明区 `code` 主题本、精简单行 `global` 书签、`code` 书签（带近期打卡记录）与代码频道明信片，不灌日常流水账且零暗区泄露。
- **完整 8 个 MCP 工具（封顶不膨胀；不可逆 `purge` 仅限人类命令行）**：
  - **一期（5 个基础工具）**：
    - `wake`：只读 Prompt-Cache 友好开机视图（严格静态前缀 → `---动态区---` → 动态后缀）。MCP 出口严格瘦身为 `{"mode", "rendered_text", "truncated"}`（不重复吐 3 份原文，不在 `rendered_text` 前放 `current_time` 等动态字段），默认 `lazy_seal=False` 不阻塞同步封账，今日未摘要兜底片段设条数上限（默认 10 条）；REST `/api/v1/wake` 仍保留完整结构。
    - `ink`：秒落盘写入并同步建立 FTS5 索引；支持 `idempotency_key`（同 key 不同内容报 409）、透明防重回执 `dedup_reason`（`"idempotency_key"` | `"recent_window"`）以及 `allow_duplicate=False`（需要时显式强写）。
    - `leaf`：精确翻页读取原文、文档目录与派生状态（每条固定返回 `occurred_start`、`recorded_tz`、`diary_date` 与 `created_at`）。
    - `recall`：中文 BM25（内置停用词过滤，长口语句自动走实词 `OR`）+ 向量 RRF（受 `ROSEMARY_MIN_VECTOR_SIMILARITY` 硬门槛门控，允许 0 召回；`embed_texts` 在 SQLite 读事务外执行并采用 `math.sumprod` 加速），支持 `mode="flashback"`（`scope` 为空时默认仅抽 `diary`，无更早记录直接返回 `[]` 不硬抽近 7 天；日记按 `diary_date` 过滤，默认 `include_dark=False`，自动排除 `boot` 与沉底片段）。
    - `mend`：严格匹配的 `patch_entry`、`edit_entry`、`undo_entry`（含暗段降密/移除二次确认、重跑词表与明区 `boot` 分词同步）、`set_sensitivity`、30 天回收站 `soft_delete`、`restore`、`set_doc_status`、冲突治理 `supersede_part`（重拆片段自动保留过期沉底标记）/`dismiss_conflict` 与 `retry_derivation`。
  - **1.5 期（3 个陪伴与多窗协作工具）**：
    - `bookmark`：活状态书签（`since` 过切天自动 `+1` 且超 30 天未动温和提醒、`countdown` 截止日锚点到期自动收起、`ongoing`），独立 `bookmark_logs` 表实现多窗并发安全 `append_log`（开机展示最近 5 条），支持 `scope`（`global` | `talk` | `code`）隔离与 `idempotency_key` 409 防重。
    - `remind`：独立待办与定时/周期提醒（`daily` / `weekly` / `monthly` / `yearly` / `every_n_days`，含月末/闰日日历截断），未到期或延后（`snooze`）期间不占 `wake` 视野，支持软删除与 `idempotency_key` 409 防重。
    - `postcard`：按频道（`talk` / `code` / 自定义频道，不区分大小写）隔离的跨窗交接明信片——`write` 永远追加不互顶并支持 `idempotency_key`，`list`/`wake` 严格只读不阅后即焚，`archive` 归档但保留历史。
- **工程可靠性与隐私铁律**：
  - **明暗隔离与单向棘轮**：全写入面单事务露骨词表硬底线、`source_entry_id` + `sensitivity_links` 暗属性自动继承、`light -> dark` 原子零空窗抹空明摘要、1.5 期 `idempotency_key` 严防暗→明重放泄露（一律 409 拒绝）、`export_markdown` 自动清理过时 `.md` 残留并转义 Windows 保留文件名，以及全链路单向联动升暗。
  - **单容器内置后台维护线程与僵尸任务恢复**：`rosemary serve`（严格单进程 uvicorn，禁止 `--workers > 1`）默认开启内置后台守护线程（`ROSEMARY_EMBEDDED_WORKER=true`，`create_app()` 默认关闭以免污染单测），定时驱动 `DerivationWorker.drain()`、`seal_overdue_summaries`、`purge_expired_trash` 与安全超时（默认 `>= 900s` / 15 分钟）僵尸 `running` 任务回收；同时启动即挂 `install_log_redaction_filter` 覆盖 `uvicorn.access`/`uvicorn.error`/`rosemary.access`。
  - **暗区外部派生边界与冲突检测隔离**：`ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION`（默认 `true`）控制暗区是否发往外部模型/向量服务（设为 `false` 时强制本地 600–800 字 `rule_split`、跳过暗区外部向量并走本地规则 `full` 摘要）；后台冲突检测支持独立开关（`ROSEMARY_CONFLICT_DETECTION_ENABLED`）与可配向量门槛（`ROSEMARY_CONFLICT_MIN_SIMILARITY=0.68`），并在 `worker.py` 中独立 `try/except` 容错，失败绝不连坐 `derive_entry` 重试或标 `failed`；LLM JSON 解析自动剥离推理模型的 `<think>...</think>` 思考块。
  - **摘要源哈希与未完结自然周防护**：日摘要与周摘要（`light` / `full` 双轨）落库前均在 `BEGIN IMMEDIATE` 内重核 `source_hash`；**绝不对未完结的当前自然周封账**，且周封账期间任意单日触发 `stale_discarded=True` 时立即中止本周封账并重入队。
  - **SQLite 启动与读锁优化**：仅在 `init_db()` 执行一次 `PRAGMA journal_mode = WAL` 并探测 FTS5 可用性；只读连接 `read_conn()` 不执行任何写类 PRAGMA；写事务统一 `BEGIN IMMEDIATE`；Schema 稳定保持 `PRAGMA user_version = 2`。
  - **断网不失忆**：`ink` 原文落盘同事务写入直通 FTS5 索引，即使外部派生模型完全不可达，刚写入的内容也能立刻搜到。
- **可控端自动浮现（`POST /recall-hook` 与 CC / TG Hook 模板）**：
  - 服务端强制排除 `boot`/软删/`superseded`/近 `exclude_recent_days` 天与越权暗区，支持 `min_vector_similarity` 透传（允许 0 召回）与 `<60` 行纯正则明确过去日期补充通道（`YYYY-MM-DD`、`M月D日/号`、`上周一..日` 且严格早于 `cutoff_date`，最多额外补充 1 条且绝不硬过滤主检索），附松弛提示语（合适就自然提起、不合适可直接忽略；追问旧事本轮未查到坦诚翻不到、不硬编）。
  - [`examples/hooks/claude_code_recall_hook.py`](examples/hooks/claude_code_recall_hook.py)（默认 `seen` TTL `12h`）与 [`examples/hooks/telegram_bridge_recall_hook.py`](examples/hooks/telegram_bridge_recall_hook.py)（默认 `seen` TTL `2h`）：内置纯寒暄/纯动作/短情绪整句精确拦截（遇 `还记得`/`上次`/`那次`/`之前说过` 等关键词强制放行）、`<20` 字短指代句按 `(chat_id, mode)` 严格隔离拼接最近 1–2 句用户原话；TG Hook 在纯寒暄被常规召回拦截时按客户端本地冷却（默认 `24h`，`(chat_id, mode)` 隔离）+ 低概率（默认 `10%`）只读复用 `POST /api/v1/recall(mode="flashback", limit=1)`。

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

HTTP 与 MCP 接口（支持 `Authorization: Bearer <token>` 或 `?token=<token>` 鉴权）：
- **MCP Streamable HTTP**：`http://<host>:8000/mcp`
- **MCP stdio**：`rosemary stdio`
- **统一 REST API**：`POST /api/v1/{wake,ink,leaf,recall,mend,bookmark,remind,postcard}` 及 `GET /api/v1/conflicts`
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
| `rosemary serve [--host 0.0.0.0] [--port 8000]` | 启动单进程 FastAPI HTTP + `/mcp` + `/api/v1/*` + `/recall-hook` 服务（自动安装访问日志脱敏、清理 `.backup_tmp/` 残留并按 `ROSEMARY_EMBEDDED_WORKER` 启动内置后台维护线程） |
| `rosemary stdio` | 通过 stdio 运行 MCP 服务 |
| `rosemary worker [--once \| --drain] [--max-jobs 100]` | 运行异步派生与摘要工作进程 |
| `rosemary backup --output <path.db>` | 生成经完整性校验的热备份快照（`VACUUM INTO` + `PRAGMA integrity_check`），更新 `last_backup_at` 并输出 SHA-256 |
| `rosemary export --output <dir> [--include-dark] [--no-archived]` | 明暗分开导出纯 Markdown 日记本目录（`<dir>/light/` 与可选 `<dir>/dark/`） |
| `rosemary purge --entry-id <id> --yes` | **仅限人类**：立即不可逆物理清除条目及其全部派生数据（必填 `--yes`） |
| `rosemary gc-trash` | 物理清理回收站中已满 30 天（超过 `purge_after`）的软删条目 |
| `rosemary reindex-embeddings [--batch-size 32] [--clear-old-models]` | 换 Embedding 模型时在线重建向量，期间自动平滑退化为纯 BM25（遵守 `ROSEMARY_ALLOW_EXTERNAL_DARK_DERIVATION`） |
| `rosemary migrate-ob --source <file> [--dry-run] [--split-mode rule\|llm] [--skip-superseded]` | 预览（Dry-Run）并执行可断点续传的 OB 老桶迁移（支持 `JSON` / `JSONL` / `SQLite`） |
| `rosemary seal-summaries` | 对过往未封账的日记与自然周执行封账汇总 |

所有子命令均支持 `--db <path>` 覆盖 `ROSEMARY_DB_PATH`。

### 关键环境变量速查（完整列表见 [`.env.example`](.env.example)）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ROSEMARY_EMBEDDED_WORKER` | `true` | `rosemary serve` 是否启动内置后台守护线程（严禁配 `--workers > 1`） |
| `ROSEMARY_EMBEDDED_WORKER_POLL_INTERVAL` | `5.0` | 内置线程轮询派生队列间隔（秒） |
| `ROSEMARY_EMBEDDED_WORKER_MAINTENANCE_INTERVAL` | `300.0` | 内置线程执行封账/垃圾回收/僵尸回收周期（秒） |
| `ROSEMARY_WORKER_STALE_JOB_TIMEOUT_SECONDS` | `900` | 僵尸 `running` 任务安全回收超时阈值（秒，默认 15 分钟） |
| `ROSEMARY_MIN_VECTOR_SIMILARITY` | `0.45` | 向量召回余弦相似度硬门槛（不达标允许 0 召回） |
| `ROSEMARY_CONFLICT_DETECTION_ENABLED` | `true` | 是否开启后台事实冲突检测 |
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
# 1. Dry-Run 预览（只读，零改库）
rosemary migrate-ob --source /path/to/ob_export.json --dry-run

# 2. 执行低成本可续传迁移（默认 rule 切段，<=800 字零 LLM 费用，仅对带有效时间戳的近 35 天补摘要）
rosemary migrate-ob --source /path/to/ob_export.json --split-mode rule
```

迁移内置四重保障：自动过滤 OB 软删记录不复活已删数据；兼容 ISO8601 与 Unix 秒/毫秒时间戳（缺失时间戳的老桶落入专门兜底日期且跳过近 35 天摘要，不污染今天）；写入时自动带 `idempotency_key = "ob_migrate:<ob_id>"` 与 `allow_duplicate=True` 防 5 分钟窗口误吞；向量补齐阶段按库内「当前模型仍缺向量的 part」真正断点续算，429/断网后重跑同一条命令即可无缝继续。
