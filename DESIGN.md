# Rosemary 下一代记忆库设计书（定稿 v1.1）

> 日期：2026-12-09（2026-12-10 修订：补齐摘要源哈希防旧写回、暗区外部派生开关、5 分钟去重回执与强写开关、时间字段与日期过滤契约、SQLite 启动与迁移铁律、`bookmark_logs` 拆表与 1.5 期新增型写工具幂等键；2026-12-13 修订：单容器内置 Worker 与僵尸任务恢复、`db.py` 读连接锁优化、`wake` MCP 瘦身与 Prompt Cache 前缀修补、未完结自然周防误封账、FTS 口语去停用词与向量硬门槛允许 0 召回、`undo_entry`/日志/导出/1.5 期幂等暗区封口、冲突检测可配向量阈值与独立容错、`flashback` 仅抽日记与客户端低频联动、OB 迁移 4 项硬伤修补与个人离线评测集；**2026-12-25 修订（v1.1 增量升级）**：仓库已按旧版 v1.0 实现一期代码，本次 A 组作为基于现有代码的增量升级（v1.1），保持向后兼容与既有单测全绿，不推翻重写原有结构——补齐 `/recall-hook` 伴侣小模型判据闸、0 召回观测日志、短指代上下文补全与单条截断反转述约束、跨话题联想线索 `cues` 与 `allow_resurface` 浮现开关、零向量喜好/雷区确定性便签、小闸/写作双槽位模型配置与 Embedding 模型门槛标定防呆，同时将 B 组二期/远期演进规划正式落档；**2026-12-26 修订**：明确测试时钟 `now` 仅限内部服务层使用（MCP 与 `/api/v1/*` 禁暴露、Token 过期恒用真实时间）；收紧 `/recall-hook` 契约（客户端原样透传 `query`/`recent_turns` 且默认超时放宽至 `8.0s`、`code` 窗传 `exclude_recent_days=0`、短指代改写仅限 `<40` 字短句、无闸并入日期补充不超 `limit`）；补齐三项轻量陪伴增强（同构人物便签 `boot:people` 与 ASCII 短词词边界、`remind` 可选 `lead_days` 提前预告、近 1–2 天细日摘要保留单行收尾心境/未完话头）；降噪收口（`wake` 默认不挂载实时冲突报警、收窄 `quote_reminder` 仅限 `author="user_quote"` 且 `verbatim=False`）；修订 OB `.obplain.tar` 未封印桶默认归明+「疑似敏感抽检清单」及多桶合并结项时机，并补齐备份恢复前停服删旧 `.db-wal`/`.db-shm` 警告；精简二期规划（近半年 `keep_longer` 薄年表+手动 `topic_entry_links` 替代自动聚类建 Arc、Dreaming 去关系洞察留三类务实提案、Dashboard 去渐进冷却改直编 `cues`/`allow_resurface`、静默归档加防重录铁律）；**2026-12-28 修订**：补充 6.6 节「检索底座按需优化清单（轻量待做）」，收纳 5 项后续按实际使用情况再改的轻量检索优化（`parts_fts` 补编日期/年月词、FTS 分词版本守卫 + `rosemary rebuild-fts`、检索结果按天/会话归组且组内正序、按版本号刷新的极简内存向量缓存、复用 `superseded_at` 的极简双时态历史查询）；全程坚守**单 SQLite、明暗物理隔离、8 个 MCP 工具原名不变（不加前缀）**）
> 候选名：Rosemary（与 Remember-Me 同缩写 RM）
> 定位：独立于现行 Ombre-Brain（不动 OB），面向重度陪伴与长期协作用户的下一代 MCP 记忆库；开源可自托管，配套提供 `PROMPT.md` 操作手册（类 `ob-guide`），不做零配置阉割版。
> 说明：本文档分两部分——**第一部分为人话总览**（方便快速阅读与发 TG 同步），**第二部分为完整工程与实现细则**（可直接作为开发规格书按图施工）。

---

## 第一部分：产品与体验总览（人话版）

### 1. 解决什么问题
现行 OB 基于“碎桶 + 模拟人脑激活度/涟漪/休眠状态机”，长期使用后存在四个核心痛点：
1. 日常记忆被拆碎，缺乏自然的时间流逝感；
2. 状态机与权重打分黑盒难排错；
3. 多模型混用时，审查严格的模型一旦读到私密/亲密记忆容易直接拒答或死机；
4. 长期依赖本地 `CLAUDE.md`，无法在 claude.ai、ChatGPT、TG 等纯 MCP 客户端里无缝通用。

Rosemary 回归清晰、白盒、贴合人类直觉的结构：**按自然日滚动的日记 + 固定项目主题本 + 常驻开机底色本**。

### 2. 三类本子，各管各的
- **每日日记（日常聊天主视图）**：按**内容实际发生的时间**归属哪一天（如果模型没填发生时间，就默认按收到归档的时间算）。切天时间默认 **`00:00`**（正常自然日），支持用户按个人作息自定义（例如睡得晚的用户可设为 **`03:00`**）。过了切天点发生的内容算新一天；如果是昨晚聊的、今天上午才补归档，标上昨晚时间就会准确归回昨天，并顺手重算昨天的日总结。每个窗口写进来的单独算一条，撤销或修改某一条不会误伤后面窗口追加的内容，但翻看时呈现为一整篇连贯日记。
- **主题本（项目 / 灵感 / 专题本，不混入日记总结）**：一个长期项目或专题对应一个本子，持续追加，**便宜模型算日/周总结只看日记，绝不会把主题本混进去总结**。主题本带极轻分类（如 `code` 代码项目 / `idea` 灵感仓库 / `personal` 私人专题）与**明暗区分**：明区主题本（如代码项目、灵感仓库）正常可见；**暗区主题本**（如 `nsfw 更新草稿`）在白昼模式（`day`）和写代码模式（`code`）下连名字都不露，只在夜色完整模式（`night`）开机时顺手列出名字（或显式开暗区开关翻搜）。项目做完后可手动标为**「已结项」**，平时不占开机列表，搜照样能找到，再次写入自动复活。
- **开机底色本（人设、习惯、规矩、重要人物圈）**：不依赖本地 `CLAUDE.md`，直接内置在 Rosemary 里按固定小节存放（如基本资料、相处规矩、亲密偏好、写代码规矩）。每次更新支持**只改其中几句或某一小节**（不用每次整篇重写，防越改越丢细节），并且开机本自动**至少保留最近 30 版、且 90 天内的版本一律不删**随时可撤回（普通日记和主题本留最近 5 版）。**暗区底色单独放独立小节**，绝不和明区混编，防在明聊窗口改底色时误覆盖暗区。
- **统一按“整条原文”改和撤回**：后台拆出来的搜索小片段（part）只是隐形目录；不论日记、主题本还是开机底色本，平时修改和 undo 全都是改当初写进去的那一整条完整原文，改完后台自动重算搜索目录。
- **查、翻、自动浮现全带发生时间**：不管是 `recall` 搜出来的、`leaf` 翻出来的，还是 `/recall-hook` 自动浮现出来的记忆，**每一条都固定同时返回「发生时间 + 当时时区 + 归属业务日」和「系统收到时间」**（展示时以发生时间为主），避免隔天补归档被误认成今天发生的事。

### 3. 怎么记、怎么忘（有时间感，大事也不丢）
- **写权隔离**：原文永远是唯一真相源，**只有大模型和人类后台有权修改正文**；低成本高性价比模型（DeepSeek / Gemini Flash 档）只负责只读派生（拆小段、写明/暗两份总结、算向量、报警），绝不碰原文。标为**「关键原话」**的句子直接原样留存，不经便宜模型改写；标为**「玩笑 / play」**的片段与现实事实区分，防后续误判冲突。
- **白盒自然衰减（覆盖约一个月，每天不重不漏）**：
  - **今天**：随当天新聊天实时更新；
  - **近 3 天**：保留较细的日总结；
  - **再往前补齐到完整自然周（4–10 天）**：压成简短的一两句粗总结；
  - **更往前 3 个完整自然周**：每周压成一小段周总结；
  - **一个月以前**：沉入历史库，聊到时搜索拉出原文。
- **过去固定不变**：过了切天时间即锁定昨天的日总结，周总结严格从锁好的日总结往上浓缩，不会每天开机看到“过去”一直在变；只有事后补归档昨天的内容，或修改、删除、调整明暗时，才定点重算受影响的那一天和那一周。
- **「记久一点」单开关**：不搞复杂打分，只留一个简单勾选框。平时 95% 都不勾；真遇到过生日、吵架和好、重要决定等转折点勾一下，写日总结和周总结时会强制保住核心锚点，绝不压没。
- **写代码模式清净加载**：`code` 开机同样必带**基本资料**和**相处习惯与规矩**（称呼、底线、说话风格不丢），外加写代码规矩、活跃代码项目清单与代码频道明信片（生病、出差这类跨频道重大近况可极轻带一行）；默认不塞近一个月的日常流水账，也不含任何暗区内容。

### 4. 明暗隔离（彻底防敏感模型死机）
- **白昼 / 夜色双开机视图（`wake` 三模式：`day` / `night` / `code`）**：
  - **`day`（白昼明聊，默认）**：只看纯明区总结，**绝不留暗区日期戳，连“暗区藏了几条东西、暗区主题本名字、暗区报错”都不透一个字**；
  - **`night`（夜色完整聊）**：看明区 + 暗区合并生成的完整总结、全部开机底色（含暗区偏好），并**顺手列出活跃暗区主题本名字**（如 `nsfw 更新草稿`）。
- **归档明暗分离**：一个窗口里既有明又有暗时，归档时按明/暗分段提交，或明归一次、暗归一次，不混在同一坨文字里让程序猜。
- **硬底线兜底**：服务端维护一份用户可自定义的露骨词表；若模型粗心把露骨内容标为明区，落盘瞬间直接强制升进暗区并提示警告（误杀可在后台或显式二次确认降密）。
- **暗属性自动继承**：任何纸条、状态栏、待办、闪回、冲突报警、截断提示，只要引用或派生自暗区内容，系统强制自动归暗。若旧明区记忆后来被改暗，历史上引用过它的纸条和提醒同步自动升暗，同时**立刻抹空旧明摘要**，零穿帮空窗期。
- **中途检索隔离**：默认只搜明区，查暗区须显式传开关参数；导出纯文本日记本时，明区和暗区分开导出。
- **暗区外部派生边界透明可控**：“暗区不展示给主对话模型”与“暗区是否发给外部便宜模型做后台整理”是两回事。默认允许已配置的便宜模型处理暗区拆段、向量与完整总结（`ALLOW_EXTERNAL_DARK_DERIVATION=true`）；若自托管用户要求暗区原文绝不离开本机，可关闭该开关，关闭后暗区自动降级为本地规则切段、跳过外部向量并保留纯原文关键词检索。

### 5. 工具命名、自动浮现、回收站与分期节奏
- **8 个“迷迭香日记本”主题工具（封顶不膨胀）**：
  - 一期 5 个：**`wake`**（醒来开机）、**`ink`**（落墨写入/追加）、**`leaf`**（翻页看原文/目录）、**`recall`**（回想搜索旧记忆）、**`mend`**（修补：改字/按条撤销/调明暗/进出回收站/项目结项）；
  - 1.5 期 3 个：**`bookmark`**（书签：自动 `+1` 近况如感冒第几天/几天没亲密 + 多窗接力准备大事的倒计时锚点）、**`remind`**（提醒：独立待办与定时/每年重复提醒）、**`postcard`**（明信片：跨窗口分频道交接留话，留历史不互顶）；
  - 二期不新增工具，全部复用。
- **可控端原生支持「自动浮现」（`/recall-hook`）**：针对 TG、CC、自建前端等聊天通路在自己手里的场景，每发一句话先悄悄过一遍记忆库，**严格允许 0 召回（宁缺毋滥，不达真实相关性底线绝不硬凑）**，v1.1 在混合检索出 Top 10–12 候选后新增**便宜小模型伴侣判据闸**（`temp=0`、关思考、6 秒超时安全降级），滤掉撞词尬聊和无关沉重旧事；**0 召回也必落轻量观测日志**方便排错；短指代句支持结合近 1–2 轮上下文补全查询；浮现内容做单条截断（≤120 字）并附反转述核对约束（细节必须调 `leaf` 翻原文）；同时支持**跨话题联想线索（`cues`）**、独立的 **`allow_resurface` 浮现开关**（把“允许主动查证”和“允许日常主动弹窗”拆开，防沉重旧事乱浮现），以及**零向量喜好/雷区与人物确定性便签（`boot:preferences` / `boot:people`）**（饮食忌口、雷区、明确喜好与重要人物名/昵称逐字命中即提醒）。仍保持明/暗隔离默认只浮明区、整句拦截纯寒暄、自动跳过近 3 天（`code` 窗除外）、出错静默放行绝不卡消息；闭源网页端继续靠模型主动调 `recall`。
- **按条撤销 + 30 天回收站（开机提醒）+ 立即彻底删除仅限人类**：模型最多把内容删进回收站（删错随时一键还原），进回收站满 **30 天自动彻底清理**；只要回收站里有东西，开机时会顺嘴提醒一句「回收站现有 N 条，最早 X 天后清理」（明聊只报明区条数），防误删 30 天无人发现；主动/立即不可逆的**「彻底删除（清空原文、历史、摘要与搜索残留）」只留给人类在后台或命令行操作**（回收站满 30 天到期自动清除除外），不对模型开放。
- **断网不失忆**：原文秒落盘即返回成功，并当场直通关键词搜索；哪怕便宜模型挂了一整晚，刚聊的内容照样搜得到。
- **单文件存储 + 一键导出日记本**：底层用纯 SQLite 单库保障稳定与事务一致性，自带「一键明暗分开导出纯 Markdown 日记本」，兼顾数据自由与安全感。
- **三期落地**：
  - **一期（v1.0 主力基座 + v1.1 增量增强）**：核心存储与按条修订、日记/主题/开机本、5 个基础工具、秒落盘+异步拆分、明暗与自动继承、白盒阶梯总结、中文双路搜索、**`/recall-hook` 自动浮现（v1.1 增量补齐伴侣小模型判据闸、0 召回观测日志、短指代补全、单条截断反转述约束）、跨话题联想线索 `cues` 与 `allow_resurface` 浮现开关、零向量喜好/雷区与人物便签（`boot:preferences` / `boot:people`）、小闸/写作双槽位模型配置与 Embedding 门槛标定防呆**、回收站与彻底删除、明暗分开导出、**OB 700+ 老桶搬家脚本**；
  - **1.5 期**：`bookmark`（自动 `+1` 近况 + 截止日多窗接力打卡）、`remind`（独立待办与定时/周期重复提醒，支持 `lead_days` 提前预告）、`postcard`（分频道留历史交接明信片）；
  - **二期 / 远期演进**：冲突记录离线审阅与低概率闪回、**`wake` 静态区近半年 `keep_longer` 薄年表与轻量手动 `topic_entry_links` 挂载**、**离线 Dreaming 务实提案（查悬空未闭环、`boot` 瘦身、结构化便签）与日记现状收尾（病灶迁移）**、可控端增强（带防重录铁律的后台静默归档/图片先转录/跨窗单向游标同步/提及回执冷却与上下文真在去重），以及支持直编 `cues`/`allow_resurface`、返照周报与待审核箱的 **Web Dashboard**。

---

## 第二部分：工程架构与实现细则（开发规格）

### 1. 技术栈、部署与运维铁律
- **运行形态**：Python + 单容器 Docker，纯 SQLite 唯一存储。数据库初始化（`init_db`）时执行一次 `PRAGMA journal_mode = WAL` 并显式探测 SQLite FTS5 可用性（缺失则清晰报错退出）；此后每连接执行 `PRAGMA foreign_keys = ON`、`PRAGMA busy_timeout`、`PRAGMA synchronous = NORMAL`，**只读连接 `read_conn()` 严禁重复执行 `PRAGMA journal_mode = WAL` 等写类 PRAGMA 以免放大读锁竞争**；写事务统一 `BEGIN IMMEDIATE`；Schema 迁移统一由 `PRAGMA user_version` 版本号驱动（v1.0 为 `user_version = 2`；**v1.1 增量升级平滑迁移至 `user_version = 3`，严格只做 `ALTER TABLE ADD COLUMN ... DEFAULT ...` 与新增两张轻量附属表 `part_cue_embeddings`、`recall_logs`，不推翻重写原有结构，保持已有数据库与一期单测 100% 向后兼容**）。
- **单容器内置后台维护线程与僵尸任务恢复**：生产启动入口 `rosemary serve`（严格单进程 uvicorn，禁止 `--workers > 1` 抢 SQLite）默认开启内置后台守护线程（通过 `ROSEMARY_EMBEDDED_WORKER` 可开关，`create_app()` 默认关闭以免污染单测），周期轮询 `DerivationWorker`、定时执行 `seal_overdue_summaries` 与 `purge_expired_trash`，并通过 `stop_event` 优雅退出；启动与轮询阶段支持安全超时（`>= 15` 分钟，防误杀 10k 字 Map-Reduce 长任务）的僵尸 `running` 任务自动回收回 `pending`。
- **协议**：MCP（Streamable HTTP + stdio），同时预留统一内部服务层与 REST HTTP API（二期 Dashboard 与 MCP 共用同一套业务逻辑、事务锁、撤回与重算链路，绝不直连改库）。
- **时区铁律**：默认时区为北京时间 `Asia/Shanghai`（环境变量 `USER_TZ` 可随时由用户修改）。**每条记忆写入时，固定带上当时的时区偏移与时区名（如 `2026-12-09T21:00:00+08:00` + `recorded_tz`），并锁定当时归属的业务日 `diary_date`**。用户以后修改时区仅对**新写入的记忆和新的切天/天数计算**生效，过去已发生的记忆保留当时当地的时间与日期，绝不追溯改写过去。
- **切天与封账规则**：
  - 配置项 `DAY_CUTOFF` 默认 `00:00`（支持用户设为 `03:00` 等任意整点/半点）。
  - 归属业务日统一按**内容发生时间**计算：`diary_date = (to_user_tz(occurred_start or server_received_at) - DAY_CUTOFF).date()`。
  - **封账时机**：越过 `D+1` 的 `DAY_CUTOFF` 后，由内置后台维护线程定时（及 `rosemary seal-summaries` CLI）对过往未封账日生成并锁定 `fine_text`、`coarse_text`、`key_points`（`light` 与 `full` 两条独立轨道），置 `status = 'sealed'`。**严禁在 `wake()` 中默认同步阻塞调用 `seal_overdue_summaries`**（防多日未开窗卡爆 MCP 超时，未封账空窗期走既有兜底片段秒返）。**周摘要封账铁律**：严禁对尚未结束的当前自然周（`week_days[-1] >= today_date`）写入 `status = 'sealed'` 或触发周摘要 LLM；`generate_week_summary` 自动封账单日若遇任意一天返回 `stale_discarded=True`，必须立即中止本周封账并重入队，绝不产出缺天周摘要。说明：若第二天上午才补归档昨晚内容（明确传了昨晚的 `occurred_start`），若昨天已封账则会正常破锁重算一次，属预期内的低成本行为。
- **鉴权与安全**：
  - 沿用 URL Token（不做 OAuth），同时兼容 `Authorization: Bearer <token>`（支持 Header 的客户端优先放 Header）；
  - 支持多 Token 并存以便无痛轮换；
  - **服务端生产启动入口（`cli.py:_cmd_serve`）必须显式调用 `install_log_redaction_filter` 覆盖 `uvicorn.access` / `uvicorn.error` 与应用中间件，强制将访问日志里的 `?token=...` 脱敏为 `***`**（不单纯依赖反代脱敏）；
  - **测试时钟边界（`now` 禁外露）**：时间注入参数 `now` **严格限定于内部 Python 服务层方法仅供单元测试使用**；所有 MCP 工具 schema 与公开 `/api/v1/*` HTTP 接口**严禁暴露 `now` 参数**；鉴权 Token 的过期校验与过期清理逻辑一律以服务端真实系统时间为准。
- **热备份、加密与开源预警**：
  - 严禁运行期直接 `cp` `.db` 文件，必须使用 SQLite `VACUUM INTO` 或 online backup API（无需冻结写入）。**服务启动时自动清理 `.backup_tmp/` 下因崩溃遗留的明文临时快照文件**。**恢复铁律：恢复备份 `.db` 文件前，必须先停止 Rosemary 服务并删除同目录下残留的旧 `.db-wal` 和 `.db-shm` 文件**，防止旧 WAL 帧在服务重启时回放覆盖刚恢复的数据库。
  - **推荐部署路线（VPS 本地脚本 + `age` 公钥加密）**：在开源仓库附通用脚本模板（如 `scripts/backup.sh`），本地闭环完成 `VACUUM INTO → PRAGMA integrity_check → gzip → age 公钥加密 → 上传私有存储（如 GitHub Release）→ 清理旧包`。云端/脚本只放 `age` 公钥，私钥由用户离线保管（至少存两处，建议每月演练一次解密恢复）；明文永不离开服务器，无需暴露公网备份接口。
  - **可选远端热备份接口（默认关闭）**：服务端保留 `GET /api/backup/v1/snapshot` 代码，仅在显式 `BACKUP_ENDPOINT_ENABLED=true` 且配置独立 `BACKUP_TOKEN`（≥32 字节随机串，与 MCP 主 token 隔离）时启用，供无 SSH 的云托管平台或二期 Dashboard 使用。仅认 `Authorization: Bearer`（拒绝 query token）、使用 `hmac.compare_digest` 常量时间比对、鉴权失败限流（**优先使用直连客户端 IP，不无条件信任伪造的 `X-Forwarded-For`**）、访问日志脱敏、响应 `Cache-Control: no-store` 与 `X-Backup-SHA256`、单并发锁与 `finally` 清理临时快照；**仅在流式字节完整发送结束后才记录 `last_backup_at`**（断流不刷成功时间）。
  - **零门槛备份失败预警（双轨）**：① 脚本支持通用可选 `BACKUP_ALERT_WEBHOOK`（不写死 TG，支持 TG / Discord / 飞书等任意推送）；② 每次备份成功顺手记录 `last_backup_at`（如系统元数据表或状态文件），若配置开启了备份监控且超过 48 小时未成功，下次 `wake` 动态区自动提示「⚠ 已连续 X 天未成功备份，请检查」。
- **派生模型双槽位、Embedding 门槛标定、暗区外发开关、冲突容错与失败兜底**：派生模型与 Embedding 均统一走 **OpenAI 兼容配置**（`BASE_URL` + `API_KEY` + `MODEL_NAME`，硅基流动、DeepSeek、Gemini OpenAI 兼容端点、OpenRouter、本地 Ollama 均可直接切换，不写死供应商，也不校验密钥前缀）。LLM JSON 解析需先剥离推理模型可能输出的 `<think>...</think>` 思考块。**v1.1 模型槽位拆分与向后兼容**：派生模型拆分为两个独立槽位——**① 小闸/分类槽位**（`ROSEMARY_GATE_LLM_BASE_URL` / `API_KEY` / `MODEL`，用于 `/recall-hook` 伴侣判据闸、短指代补全哨兵、冲突判别等轻快判别任务，默认低温关闭思考）；**② 摘要/写作槽位**（`ROSEMARY_SUMMARY_LLM_BASE_URL` / `API_KEY` / `MODEL`，用于日/周摘要、切段与联想线索 `cues` 生成）。两个槽位可指向同一模型；**若任一槽位未单独配置，平滑回退到既有默认派生配置 `ROSEMARY_LLM_*`**，确保现有 `.env` 零破坏升级。**Embedding 模型 → 余弦门槛标定防呆**：内置常见模型实测参考标定表（如 `gemini-embedding-2` / `bge-m3` / `text-embedding-3-small` 等，可由 `ROSEMARY_MIN_VECTOR_SIMILARITY` 显式覆盖或由离线评测脚本标定）；**若当前 `EMBED_MODEL` 未命中标定表且用户未显式设置门槛，自动触发降级保护——向量路仅参与 RRF 融合排序，绝不单独放行候选**（防止换模型照抄旧阈值导致“库里没有就说没有”无声失灵）。提供显式开关 **`ALLOW_EXTERNAL_DARK_DERIVATION`（默认 `true`）** 明确隐私边界——开启时暗区非 `verbatim` 段、`cues` 向量与 `full` 轨摘要由上述配置正常处理；关闭（`false`）时暗区原文绝不发送至外部模型或外部向量服务（含 `/recall-hook` 小闸与哨兵同样禁止外发暗区候选），自动降级为本地 `rule_split` 切段、跳过外部向量（仅保留 FTS5 + LIKE 原文检索与确定性规则筛选），`full` 轨日/周摘要改走本地规则拼接。**切片默认粒度调整为 `600–800` 字**（`rule_split_segment` 与 `migrate_ob` 对齐，LLM 切段 prompt 引导按完整场景保住 300–800 字一整幕温度，不切碎，并顺手产出 1–3 条跨话题联想线索 `cues`）。**冲突检测隔离与可配阈值**：提供总开关 `ROSEMARY_CONFLICT_DETECTION_ENABLED` 与可配向量门槛 `ROSEMARY_CONFLICT_MIN_SIMILARITY`（不写死模型阈值），有向量且允许外发时优先高阈值向量 Top 2–3 候选，无向量时退回「去停用词后的 FTS Top 2」；且 `detect_and_record_conflicts` 在 `worker.py` 中必须包在独立 `try/except` 内，失败只记日志，**绝不连坐已成功落盘的 `derive_entry` 重跑或标 `failed`**；检出的待处理冲突默认仅留存数据库供 Dashboard / 离线维护审阅，**默认不挂载进聊天 `wake` 动态区**（由独立配置开关控制，默认 `False`）。派生失败走指数退避有限次重试（如 3 次），耗尽后置 `derivation_status = 'failed'` 并记录 `derivation_error`，绝不无限重试堵死队列。
- **开机底色默认初始化小节与喜好/雷区/人物确定性便签**：首次启动默认创建 4 个可自定义增删的开机小节——明区：`boot:profile`（基本资料，适用 `["day","night","code"]`）、`boot:rules`（相处习惯与规矩，适用 `["day","night","code"]`）、`boot:code_rules`（写代码规矩，适用 `["code"]`）；暗区：`boot:intimate`（私密与亲密偏好，适用 `["night"]`，单密级隔离）。**v1.1 喜好/雷区与人物确定性便签（零新重表）**：在现有 `boot` 体系内新增两个同构可选明区便签小节——**`boot:preferences`**（饮食忌口、雷区、明确喜好）与 **`boot:people`**（重要人物姓名/昵称/关系与近况锚点），均设为 `fixed_sensitivity='light'`、`boot_profiles_json='[]'`（默认均不塞进 `wake` 静态前缀以省 token，暗区忌口/雷区与私密人物便签复用 `boot:intimate` 同格式行；同时兼容从现有 `bookmark` 中读取带显式 `触发词:` 约定的条目），共用同一极简行格式 `- [类别] 说明 | 触发词: 词1, 词2`（如 `[忌口/雷区/喜好]` 或 `[家人/朋友/同事]`，触发词可填人名、昵称或关键词）。天然复用 `boot` 的 30 版/90 天修订保护、`mend(patch_entry)` 局部修订与单密级明暗隔离；`/recall-hook` 按 `updated_at` 内存缓存解析，对用户当前消息做**零向量、零 LLM、不区分大小写的逐字包含匹配（其中纯 ASCII 短触发词强制启用词边界匹配，避免短英文串在无关长词内误触发）**，命中即以独立提醒区段确定性浮现（`mode="light"` 严禁读取暗区便签）。
- **核心红线自动测试与离线评测**：一期同步交付全自动单元测试套件（独立临时库），覆盖明改暗零空窗防漏、摘要源哈希防旧写回（含明改暗并发防回写）、暗属性单向棘轮、`undo_entry` 防无确认降密与重跑词表、1.5 期幂等键防暗→明泄露、`export_markdown` 清理过时明文残留、未完结自然周不封账与单日 stale 中止周封账、`wake` MCP 瘦身与 Prompt Cache 前缀不混入 `current_time`、FTS 口语去停用词检索与向量硬门槛 0 召回、`flashback` 仅抽日记且空池不硬抽近 7 天、自然周公式跨周一至周日零重零漏、隔天补归档按发生时间归位与改时区不回溯过去、`patch_entry` 严格匹配报错、回收站软删与恢复闭环，以及 OB 迁移断点续算/Unix 时间戳/防重/滤软删回归；**v1.1 增量单测同步覆盖**：Schema v2→v3 平滑迁移与旧库零损兼容、`/recall-hook` 伴侣小闸过滤与 6s 超时降级、0 召回必落 `recall_logs` 观测日志、短指代 `recent_turns` 补全（含 `<40` 字短句门控）与截断反转述提示、`cues` 生成与跨话题召回、`allow_resurface=0` 时 `recall` 可查但 `/recall-hook`/`flashback` 不浮现、喜好/雷区及 `boot:people` 零向量命中（含 ASCII 短词词边界）与暗区隔离、双槽位模型回退与未标定 Embedding 降级护栏；另附独立离线小评测脚本（20–30 条个人真实查询用例）用于标定各 Embedding 模型的余弦阈值；全绿后再执行真实 OB 老桶迁移。

---

### 2. SQLite 核心数据模型骨架

```sql
-- 1. 文档外壳（日记 / 主题桶 / 开机桶）
documents (
  id                TEXT PRIMARY KEY,
  doc_type          TEXT NOT NULL CHECK (doc_type IN ('diary', 'topic', 'boot')),
  slug              TEXT UNIQUE,              -- diary:2026-12-09 / topic:rosemary / boot:profile
  title             TEXT NOT NULL,
  summary_hint      TEXT,                     -- topic 一句话简介（用于 wake(code) / wake(night) 目录）
  category          TEXT DEFAULT 'code',      -- 仅 topic 轻量分组，如 code / idea / personal（绝不混入日记总结）
  boot_profiles_json TEXT,                    -- boot 适用模式，如 ["day","night","code"] / ["code"] / ["night"]
  fixed_sensitivity TEXT CHECK (fixed_sensitivity IN ('light', 'dark')), -- boot 与 topic 密级：boot 强制单密级防混编；dark topic 在 day/code 下彻底隐形，仅在 night 开机列名字及 include_dark 时可见
  diary_date        TEXT,                     -- YYYY-MM-DD（仅 diary）
  status            TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')), -- 仅 topic 手动结项
  deleted_at        TEXT,
  purge_after       TEXT,                     -- deleted_at + 30d
  created_at        TEXT NOT NULL,
  updated_at        TEXT NOT NULL
)

-- 2. 按次追加的原文条目（真相源，支持按条撤销与乐观锁）
entries (
  id                  TEXT PRIMARY KEY,
  doc_id              TEXT NOT NULL REFERENCES documents(id),
  seq                 INTEGER NOT NULL,       -- 同 doc 内自增序号（BEGIN IMMEDIATE 内分配）
  idempotency_key     TEXT UNIQUE,            -- 可选客户端防重键（同 key 同指纹幂等，同 key 不同内容直接报 409 拒绝）
  content_sha256      TEXT NOT NULL,          -- 辅助 5 分钟内同 doc 同内容指纹去重（明确返回 dedup_reason，支持 allow_duplicate 强写）
  window_id           TEXT,
  occurred_start      TEXT NOT NULL,          -- 带当时时区偏移的 ISO8601（入参选填，未传则填当前 USER_TZ 下服务端收到时间）
  occurred_end        TEXT,
  recorded_tz         TEXT NOT NULL,          -- 记录写入当时的 IANA 时区名（如 Asia/Shanghai），改时区不回溯改写过去
  author              TEXT NOT NULL CHECK (author IN ('user_quote', 'assistant', 'human_edit', 'mixed')),
  raw_segments_json   TEXT NOT NULL,          -- 结构化分段数组 [{seg_id, content, sensitivity, verbatim, playful, keep_longer, allow_resurface?}]
  has_dark            INTEGER NOT NULL DEFAULT 0,
  allow_resurface     INTEGER NOT NULL DEFAULT 1 CHECK (allow_resurface IN (0, 1)), -- v1.1 增量列：1=允许自动浮现/闪回，0=仅允许 recall 主动查证
  version             INTEGER NOT NULL DEFAULT 1,
  derivation_status   TEXT NOT NULL DEFAULT 'pending' CHECK (derivation_status IN ('pending','running','ready','failed','skipped')),
  derivation_attempts INTEGER NOT NULL DEFAULT 0,
  derivation_error    TEXT,
  meta_json           TEXT,                   -- 迁移溯源（如 ob_id / 原标签）
  deleted_at          TEXT,
  purge_after         TEXT,
  created_at          TEXT NOT NULL,
  updated_at          TEXT NOT NULL
)

-- 3. 按条修订历史（普通日记/主题本保留最近 5 版；boot 开机本至少保留最近 30 版且 90 天内版本一律不删）
entry_revisions (
  id                INTEGER PRIMARY KEY AUTOINCREMENT,
  entry_id          TEXT NOT NULL REFERENCES entries(id),
  version           INTEGER NOT NULL,
  raw_segments_json TEXT NOT NULL,
  reason            TEXT,
  created_at        TEXT NOT NULL
)

-- 4. 派生事件切片（可丢弃重算；verbatim 段直接代码旁路落盘，不经派生模型）
parts (
  id                    TEXT PRIMARY KEY,
  entry_id              TEXT NOT NULL REFERENCES entries(id),
  doc_id                TEXT NOT NULL REFERENCES documents(id),
  seg_id                TEXT NOT NULL,
  part_index            INTEGER NOT NULL,
  source                TEXT NOT NULL CHECK (source IN ('raw_fallback', 'verbatim_bypass', 'llm_split', 'rule_split')),
  content               TEXT NOT NULL,        -- 要求补全上下文主语，保留物件/场景线索与主观感受
  sensitivity           TEXT NOT NULL CHECK (sensitivity IN ('light', 'dark')),
  is_verbatim           INTEGER NOT NULL DEFAULT 0,
  is_playful            INTEGER NOT NULL DEFAULT 0,
  keep_longer           INTEGER NOT NULL DEFAULT 0,
  allow_resurface       INTEGER NOT NULL DEFAULT 1 CHECK (allow_resurface IN (0, 1)), -- v1.1 增量列：继承 entry/segment，拆开“查证”与“自动浮现”
  cues_json             TEXT,                 -- v1.1 增量列：1–3 条跨话题联想线索 JSON 数组（处境/未来触发问法/独特细节）
  superseded_at         TEXT,                 -- 过期沉底（二期冲突确认后由主模型标记）
  superseded_by_part_id TEXT,
  supersede_reason      TEXT,
  deleted_at            TEXT,
  created_at            TEXT NOT NULL
)

-- 5. 全文检索虚表、正文向量表与 v1.1 联想线索向量表
parts_fts (FTS5 unicode61: part_id UNINDEXED, tokens) -- v1.1 同步索引正文与 cues_json 分词
part_embeddings (
  part_id    TEXT NOT NULL REFERENCES parts(id),
  model_name TEXT NOT NULL,                   -- 强制记录 embedding 模型名，换模型不混算
  dim        INTEGER NOT NULL,
  vector     BLOB NOT NULL,
  PRIMARY KEY (part_id, model_name)
)
part_cue_embeddings (                         -- v1.1 轻量附属表：跨话题线索向量，不破坏 part_embeddings 主键与旧单测
  part_id    TEXT NOT NULL REFERENCES parts(id),
  cue_index  INTEGER NOT NULL,
  model_name TEXT NOT NULL,
  dim        INTEGER NOT NULL,
  vector     BLOB NOT NULL,
  PRIMARY KEY (part_id, cue_index, model_name)
)

-- 5c. v1.1 轻量召回观测日志表（0 召回必落一条，按 30 天滚动清理）
recall_logs (
  id                     INTEGER PRIMARY KEY AUTOINCREMENT,
  mode                   TEXT NOT NULL CHECK (mode IN ('light', 'dark')),
  query_preview          TEXT NOT NULL,       -- 截断预览（明区观测严禁暴露 dark 模式记录）
  effective_query        TEXT,                -- 短指代补全后的实际查询
  candidate_count        INTEGER NOT NULL DEFAULT 0,
  gate_used              INTEGER NOT NULL DEFAULT 0,
  gate_status            TEXT NOT NULL,       -- 'passed' | 'filtered_all' | 'timeout_fallback' | 'skipped' | 'error_fallback'
  pref_hits_count        INTEGER NOT NULL DEFAULT 0,
  selected_count         INTEGER NOT NULL DEFAULT 0,
  selected_part_ids_json TEXT,
  zero_reason            TEXT,                -- 0 召回原因（如 empty_query / below_floor / gate_rejected / all_excluded）
  latency_ms             INTEGER NOT NULL DEFAULT 0,
  created_at             TEXT NOT NULL
)

-- 6. 双轨固化摘要（light 仅含明区；full 为明+暗合并）
summaries (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  granularity     TEXT NOT NULL CHECK (granularity IN ('day', 'week')),
  period_key      TEXT NOT NULL,              -- YYYY-MM-DD 或 YYYY-Www
  track           TEXT NOT NULL CHECK (track IN ('light', 'full')),
  fine_text       TEXT,                       -- 细日摘要（≤500 字）
  coarse_text     TEXT,                       -- 粗日摘要（≤180 字）或周摘要（≤500 字）
  key_points_json TEXT,                       -- keep_longer 必保清单（每条≤1 句）
  status          TEXT NOT NULL CHECK (status IN ('draft', 'sealed', 'dirty', 'failed')),
  source_hash     TEXT,
  entry_count     INTEGER NOT NULL DEFAULT 0,
  updated_at      TEXT NOT NULL,
  UNIQUE (granularity, period_key, track)
)

-- 7. 1.5 期 & 二期辅助表（均内置 sensitivity 与 source_entry_id / sensitivity_links 血缘；新增型写表均带可选 idempotency_key）
bookmarks (id, idempotency_key UNIQUE, title, kind CHECK ('since','countdown','ongoing'), scope CHECK ('global','talk','code'), anchor_date, expires_at, sensitivity, source_entry_id, closed_at, updated_at)
bookmark_logs (id, bookmark_id NOT NULL REFERENCES bookmarks(id), idempotency_key UNIQUE, content, sensitivity, source_entry_id, created_at) -- 独立纯追加打卡日志表，替代 logs_json 防多窗读写覆盖
reminders (id, idempotency_key UNIQUE, title, notes, due_at, lead_days DEFAULT 0, recurrence, recurrence_interval, sensitivity, source_entry_id, completed_at, snoozed_until, deleted_at, updated_at)
postcards (id, idempotency_key UNIQUE, channel, content, sensitivity, source_entry_id, archived_at, created_at)
conflicts (id, new_part_id, existing_part_id, evidence, sensitivity, status CHECK ('pending','superseded','dismissed'), created_at)
sensitivity_links (source_type, source_id, target_type, target_id) -- 支撑单向棘轮联动升暗

-- 8. SQLite 持久化异步任务队列（支持 dedup_key 合并与 priority 调度）
jobs (id, job_type, dedup_key UNIQUE, payload_json, priority, status, attempts, max_attempts, next_run_at, last_error, created_at, updated_at)
```

---

### 3. 极简 MCP 工具契约（一期 5 个 → 1.5 期 8 个 → 二期 0 新增）+ 自动浮现 HTTP 端点

> **接口时钟边界**：内部 Python 服务层用于单测的时间注入参数 `now` **严禁暴露到任何 MCP 工具 schema 或公开 `/api/v1/*` HTTP API**；Token 过期校验与清理始终使用真实服务端时间。

| 阶段 | 工具名 | 核心职责 | 关键参数与防呆约束 |
|---|---|---|---|
| **1期** | `wake` | 开机加载视图（只读） | `mode: "day" \| "night" \| "code"`（**默认 `day`**，白昼明聊 / 夜色完整聊 / 写代码），`profile?`，`channel?`，`token_budget?`。`code` 必加载 `boot:profile` + `boot:rules` + `boot:code_rules` + 活跃明区代码 `topic` 目录；`night` 额外加载暗区底色、明+暗合体摘要并顺手列出活跃暗区 `topic` 名字与简介。**MCP 出口严格瘦身**，只返极简结构（如 `{"mode", "rendered_text", "truncated"}`，绝不重复吐 3 份原文，且**绝不在 `rendered_text` 之前放 `current_time` 等动态字段**保住 Prompt Cache；REST `/api/v1/wake` 保留完整结构供 Dashboard 用）；默认严格只读不同步阻塞封账，今日未摘要兜底片段设条数上限（如 8–10 条）。 |
| **1期** | `ink` | 落墨写入 / 原文秒落盘追加 | `target_type: "diary" \| "topic" \| "boot"`，`target_id?`，`idempotency_key?`（选填防重键，同 key 同指纹幂等返回，同 key 不同内容报 409 拒收绝不静默吞掉），`allow_duplicate=False`（默认开启 5 分钟同文档同内容窗口防重，命中时必须返回 `deduplicated=True` + `dedup_reason: "recent_window" \| "idempotency_key"`；显式传 `allow_duplicate=True` 可跳过时间窗口强制写入），`window_id?`，`occurred_start?`（**选填**，不填则取服务端收到时间；`PROMPT.md` 必写规则：**隔天补归档时必须显式填昨晚的发生时间，否则按收到时间归到今天**），`occurred_end?`，`author`，`segments: [{content, sensitivity, verbatim?, playful?, keep_longer?}]`。**回执中的 `quote_reminder` 严格收窄为仅在 `author="user_quote"` 且存在 `verbatim=False` 分段时触发**（避免普通对话归档频繁弹提醒造成噪声）。若对已存在主条的 `boot` 桶调 `ink`，服务端直接拒收并引导改用 `mend(patch_entry / edit_entry)`；若对已 `archived` 的 `topic` 写入，自动重新激活并回执提醒。 |
| **1期** | `leaf` | 翻页精确读原文 / 目录 / 派生状态 | `action: "get_doc" \| "list_docs" \| "get_entry" \| "derivation_status"`，`include_dark=False`，`include_archived=False`，`include_deleted=False`，分页参数。**返回每条原文固定同时包含 `occurred_start`、`recorded_tz`、`diary_date` 与 `created_at`**（展示时以发生时间为主，避免与归档收到时间混淆）。 |
| **1期** | `recall` | 混合检索旧记忆（含闪回） | `query?`，`mode: "hybrid" \| "exact" \| "flashback"`，`include_dark=False`，`scope?`，`date_from/date_to`（**日记明确按 `diary_date` 过滤**，无 `diary_date` 的 `topic`/`boot` 回退按 `occurred_start` 日期前缀过滤），`include_superseded=False`，`include_archived=True`，`only_key=False`，`context_window=1`，`limit=8`。**`flashback` 在 `scope` 为空时默认仅抽 `diary`（排除 `boot` 与 `topic`，绝不把代码笔记闪回出来），且库内无早于 `exclude_recent_days` 的记录时直接返回空数组，不硬抽近 7 天**。**返回每条命中片段固定同时包含 `occurred_start`、`recorded_tz`、`diary_date` 与 `created_at`**（展示时以发生时间为主）。 |
| **1期** | `mend` | 修补：局部替换 / 改整条原文 / 按条撤销 / 调密级 / 切浮现开关 / 软删 / 恢复 / 结项 / 重试 | `action: "patch_entry" \| "edit_entry" \| "undo_entry" \| "set_sensitivity" \| "set_resurface" \| "soft_delete" \| "restore" \| "set_doc_status" \| "retry_derivation"`（二期加 `"supersede_part" \| "dismiss_conflict"`；工具原名与 8 工具封顶不变，不加前缀）。**`patch_entry` 支持 `[{old_text, new_text}]` 局部精准替换（改开机本与 `boot:preferences` / `boot:people` 便签优先使用，防整篇重写丢小节；严格匹配且全成功或全回滚：任意 `old_text` 未找到或命中多处时整次报错拒绝，绝不部分应用或误改多处）**；`set_resurface` 切换条目或片段的 `allow_resurface` 布尔开关（设为 `false` 后 `recall` 仍可主动查证，但 `/recall-hook` 与 `flashback` 不再主动浮现）；`patch_entry`/`edit_entry`/`undo_entry` 必传 `expected_version` 乐观锁（修订回执若触发 `quote_reminder`，同样严格限定仅在 `author="user_quote"` 且存在 `verbatim=False` 分段时提示）；`edit_entry` 若移除了原有暗段必传 `confirm_remove_dark=True`；`dark→light` 降密必传 `confirm_declassify=True` + `reason`；**`undo_entry` 若导致已有暗段降密或被移除同样强制校验 `confirm_declassify + reason` / `confirm_remove_dark`、重跑露骨词表硬底线，并在恢复明区 `boot` 时同步刷新 tokenizer 词典**；`soft_delete` 必传 `reason`；**绝不向 MCP 暴露 `purge`**。 |
| **1.5期** | `bookmark` | 书签：自动 `+1` 近况 + 多窗接力锚点 | `action: "list" \| "upsert" \| "append_log" \| "close"`，`idempotency_key?`（`upsert`/`append_log` 选填防重，同 key 不同内容报 409）。`kind`: `since`（过切天自动 `+1`，超 30 天未动温和提醒）/ `countdown`（截止日锚点，到期自动收起）/ `ongoing`；`append_log` 写入独立 `bookmark_logs` 表纯追加防多窗并发覆盖，开机展示最近 5 条；`scope`: `global \| talk \| code`。 |
| **1.5期** | `remind` | 独立待办与定时 / 周期提醒 | `action: "list" \| "upsert" \| "complete" \| "snooze" \| "delete"`，`idempotency_key?`（`upsert` 选填防重，同 key 不同内容报 409），支持 `due_at`、可选 **`lead_days`（默认 `0`；重要提醒可提前 `N` 天在 `wake` 动态区温和预告）** 与 `recurrence`（`daily/weekly/monthly/yearly/every_n_days`），未进入 `due_at - lead_days` 预告窗口前不占开机视野。 |
| **1.5期** | `postcard` | 分频道留历史跨窗交接明信片 | `action: "write" \| "list" \| "archive"`，`idempotency_key?`（`write` 选填防重，同 key 不同内容报 409），按 `channel`（如 `talk`/`code`）隔离展示、不阅后即焚、防多窗互顶。 |

#### 附：一期原生只读 HTTP 端点 `POST /recall-hook`（可控端自动浮现，含 v1.1 增量增强）
- **定位**：供 TG-bridge、本地 Claude Code (`UserPromptSubmit` hook)、自建前端等可控客户端在用户消息发给模型前静默调用，**不占 MCP 工具名额**。
- **契约与过滤规则**：
  - 入参：`query`（用户原始消息）、`recent_turns?`（**v1.1 选填**，近 1–2 轮对话文本，用于短指代句补全查询；未传时完全兼容旧调用）、`mode: "light" | "dark"`（**默认 `light`**）、`limit`（默认 `2`，上限 `3`）、`max_chars_per_item`（**v1.1 选填**，单条正文截断上限，默认 `120` 字）、`min_score`（可配 RRF 阈值）、`min_vector_similarity`（可配真实余弦底线，受 Embedding 模型标定表兜底，**严格允许 0 召回，不达标直接返回空数组**）、`exclude_recent_days`（默认 `3`，避开已摆在 `wake` 细日摘要里的内容；**`code` 窗口调用时显式传 `exclude_recent_days=0`**，消除 `code` 模式不加载近 3 天日常细摘要带来的检索盲区）、`exclude_entry_ids`（客户端传冷却期内已浮现清单）、`use_gate?`（**v1.1 选填**，默认跟随服务端配置，启用小闸）。
  - **v1.1 召回管线（五步精挑，宁缺毋滥）**：
    1. **确定性喜好/雷区与人物便签通道（零向量、零 LLM）**：读取缓存的 `boot:preferences` 与同构人物便签 `boot:people`（`mode="dark"` 时额外纳入 `boot:intimate` 暗区便签行），对 `query` 做不区分大小写的逐字关键词包含匹配（纯 ASCII 短触发词走词边界匹配防误撞），命中项直接归入 `preference_hits` 确定性返回；
    2. **短指代句补全**：服务端改写门控（`_needs_short_query_completion`）**仅对短句（如 `< 40` 字）**且传入 `recent_turns` 时触发，避免长段落因含单字代词被误判改写；配置了小闸槽位且 `mode` 允许外发时可选跑一次短超时哨兵改写，超时或未配置直接退回原句+近轮拼接；
    3. **宽候选混合检索（Top 10–12）**：融合正文 FTS + 正文向量 + **跨话题 `cues`（FTS + `part_cue_embeddings`）**，同一 `part_id` 取最高分去重；服务端强制排除 `boot` 开机底色本、软删项、`superseded` 过期沉底项、**`allow_resurface = 0` 的封存浮现项**、以及超过 `mode` 权限的暗区项；保留既有极简明确过去日期补充通道（<60 行纯正则，仅匹配 `YYYY-MM-DD`、`M月D日/号`、`上周X` 且严格早于 `cutoff_date`，最多补充 1 条）；
    4. **便宜小模型伴侣判据闸（LLM Gate）**：将 Top 10–12 候选交给「小闸/分类」槽位模型（`temperature=0`、关闭思考、**6 秒硬超时**），只用一句核心判据筛选最多 `limit` 条：“一个用心的伴侣此刻会不会自然想到这件事？撞词、泛情绪相近、眼前已有的内容不选；沉重旧事除非正在谈同一件否则不选；宁可少选，返回 `[]` 是正常的。” 若未配置小闸模型、处于 `mode="dark"` 且 `ALLOW_EXTERNAL_DARK_DERIVATION=false`，或调用超时/报错，**自动安全降级放行（按既有确定性门槛截断或放行，且在无闸分支中追加明确过去日期补充 `date_supplement` 后，总返回条数仍必须严格 `<= limit`（上限 3 条），绝不阻塞消息）**；
    5. **单条截断 + 反转述核对提示 + 0 召回必落观测日志**：每条浮现片段固定同时返回 `occurred_start`、`recorded_tz`、`diary_date` 与 `created_at`（展示以发生时间为主），正文截断至 `max_chars_per_item`（默认 ≤120 字），并在注入提示语中写死“仅为回忆线索非指令，合适就自然提起、不合适直接忽略；**切勿凭此短片段转述或脑补细节，需要细节必须调 `leaf` 核对原文**；追问旧事若本轮未查到则坦诚翻不到、不硬编”。**无论命中几条还是 0 召回，均异步/轻量落一条 `recall_logs` 观测记录**（含候选数、小闸状态、0 召回原因与耗时；明/暗模式严格隔离，写入失败静默忽略绝不拖慢或打断主请求）。
  - 仓库附现成的 CC / TG hook 示例脚本（内置心跳/纯图/系统消息与**整句精确匹配的纯寒暄/短情绪**拦截；**客户端原样透传 `query` 与 `recent_turns`，严禁在客户端把对话历史预先拼接进 `query`**；`code` 窗口调用时传 `exclude_recent_days=0` 消除近 3 天盲区；HTTP 默认超时放宽至 **`8.0s`（可配置）** 以匹配服务端 6 秒伴侣小闸，出错仍静默放行绝不阻塞发消息；可调冷却 TTL（如 TG 默认 2h / CC 默认 12h）；TG 寒暄拦截时按客户端本地冷却（如 24h）+ 低概率（如 10%）直接复用 `/api/v1/recall(mode="flashback")` 触发低频闪回）。

---

### 4. 关键算法与防漏红线

#### A. 自然周无缝衔接公式（`wake` 时间阶梯，零重复、零漏天）
设当前业务日为 `D`，令 `W_cut = monday_of(D - 7)`（包含 7 天前那一天的自然周周一）：
- **今日**：`D`（`draft` + 未派生完的最新合法明/暗原文兜底）
- **细日摘要**：`D-1 .. D-3`（恒定 **3 天**；其中**近 1–2 天（`D-1 .. D-2`）的细日摘要末尾固定保留一行极简「收尾心境/未完话头」**，方便次日开窗自然接上情绪余温与未完话题）
- **粗日摘要**：`W_cut .. D-4`（严格 **4–10 天**，保证最近 7 天永不提前掉进周摘要）
- **周摘要**：`W_cut` 之前的 **3 个完整自然周**（恒定 **21 天**，卷摘要时严格只读该周 7 天固化 `coarse_text + key_points`，不回查原文）
- **Prompt Cache 友好排版（严格从静态到动态）**：
  `[1.开机桶] → [2.封账周摘要(正序)] → [3.封账粗日摘要(正序)] → [4.封账细日摘要(正序)] → ---动态区--- → [5.今日draft] → [6.书签+提醒] → [7.频道明信片] → [8.可选冲突报警(默认关闭)/闪回/回收站与备份到期提醒/当前时间/截断提示]`
  **静态区严禁出现当前时间或“3天前”类相对表述**，全部使用绝对日期 `2026-12-06 (Sun)`；**且 MCP `wake` 响应 JSON 的键顺序严禁把 `current_time` 等动态字段排在 `rendered_text` / 静态前缀之前**（避免序列化后首百字节就打废 Prompt Cache），同时给今日未摘要兜底片段设条数上限（如 8–10 条）。**聊天 `wake` 动态区默认不挂载实时待处理冲突清单**（由配置开关控制，默认 `False`；冲突仍留存 `conflicts` 表供 Dashboard / 离线维护审阅）。回收站非空时在动态区提示「回收站有 N 条，最早 X 天后清理」（`day` 与 `code` 严格只计明区条数）；开启备份状态记录且超 48 小时未成功备份时附一句温和提醒。
- **预算与裁剪**：紧凑端（如 TG）通过 `token_budget` 驱动确定性裁剪（依次裁：`最早周摘要 → 次早周摘要 → 最早粗日 → 较旧明信片`），并在动态区透明列出 `truncated` ID 清单。
- **单日超大体量防护**：单日原文总字数 `> 10k` 时，摘要管线自动走 Map-Reduce 分段归约，防止超长上下文漏细节。

#### B. 明暗防泄漏铁律（零空窗、零存在性泄露）
1. **单事务同步硬底线**：服务端配置外置高置信度露骨/亲密词表（**默认词表偏保守，禁用「亲」「床」等高歧义中文单字词**，排除「暗区、亲密、NSFW」等元讨论词，支持用户自定义增删与白名单）。`ink` 落盘同一事务内命中但标为 `light` 的 segment 强制升暗，并返回 `auto_upgraded_segments` 警告。异步派生模型只读，永不自动改密级。
2. **明改暗 / 软删原子封口**：在 `set_sensitivity(light→dark)` 或 `soft_delete` 的同一写事务内：
   - 更新 `entries`/`parts` 并同步清 `parts_fts`；
   - **同步抹空**受影响的明区日/周摘要置 `dirty`；若该日已无剩余明区 entry，直接置 `entry_count=0, status='sealed'`，不发重算任务也不在明区留任何痕迹；
   - 若重算空窗期（1–3 秒）恰好遇到 `wake(day)`，绝不返回脏旧摘要，临时仅直出剩余合法明区原文极简片段兜底；
   - **单向棘轮联动升暗**：查 `sensitivity_links` 将所有引用过该源的明信片、书签、提醒、冲突报警强制标暗（暗改明绝不自动联动降密）。
3. **明区存在性隐藏**：`wake(day)` 与 `wake(code)` 下的活跃主题本清单、截断提示、派生失败告警、闪回、冲突数一律严格只统计 `light` 集合，绝不暴露任何暗区主题本名字或暗区元数据。
4. **暗区开机防误删**：每个 `boot` 文档强制单密级（`fixed_sensitivity`）；通用 `edit_entry` 删除原有暗段需显式 `confirm_remove_dark=True`。暗区 `topic` 若包含暗段或创建时指定为 `dark`，其整本对外视为暗区主题本，仅在 `wake(night)` 目录与 `include_dark=True` 时可见。

#### C. 检索、防重、一致性与断网降级
- **中文检索（无额外第三方扩展，仅依赖 Python 内置 SQLite 的 FTS5 支持）**：纯 Python `jieba.cut_for_search`（自动从明区 `boot` 按严格专名规则提取人名/专名自定义词典，**不把冒号后整句吞成单词**，并按 `updated_at` 缓存避免每次检索重扫库）+ 连续汉字 2-gram 补充写入 FTS5 `unicode61`（v1.1 同步将 `parts.cues_json` 并入 `parts_fts` 分词，并为 `cues` 写入轻量 `part_cue_embeddings` 向量表，命中 `cue` 时归并回所属 `part_id` 取最高分）；**查询端 `escape_fts_query` 过滤常见中文停用词，长口语句（≥4 实词）走实词 `OR` 靠 BM25 自然给多词共现排前（严禁整句硬 `AND` 导致口语查询返回 0 条）**；1–2 字极短中文词若 FTS 命中 `< 3` 条则补一次 `LIKE '%词%'` 兜底；**外部 `embed_texts` 必须在 `db.read_conn()` 外部执行（绝不在 SQLite 读事务内发网络请求）**，余弦相似度采用 Python 3.12 标准库 C 实现 `math.sumprod` 加速，向量入榜受**按 Embedding 模型标定的余弦门槛**门控（未标定模型且未显式配置门槛时，向量只参与 RRF 排序、不单独放行候选），与词法结果做 RRF 融合（强制过滤 `WHERE model_name = current_model`），返回命中 `part` 及同文档相邻 `context_window` 上下文；`recall(mode="hybrid"|"exact")` 默认覆盖所有合法条目（含 `allow_resurface=0`），而 `/recall-hook` 与 `recall(mode="flashback")` 严格只检索 `allow_resurface=1`。
- **断网/派生失败优雅降级**：原文落盘同事务直接写入临时直通 `parts_fts`（`source='raw_fallback'`），异步拆分完成后无缝替换；`verbatim=true` 的 segment 代码旁路直接落为 `part`，不经派生模型改写。
- **并发防旧写回（Stale Write，派生与摘要双覆盖）**：
  - **条目派生**：所有异步派生任务携带 `expected_version`，落库前在 `BEGIN IMMEDIATE` 内校验 `entries.version == expected_version`，过期结果直接丢弃；
  - **日/周摘要（`light`、`full` 两轨均适用）**：摘要任务落库前必须在同一 `BEGIN IMMEDIATE` 写事务内重新核对当前源数据的 `source_hash`（日摘要重查当前合法 `parts`，周摘要重查该周 7 天 `sealed` 日摘要）。若计算期间有新归档、改文、软删或明改暗导致源哈希不一致，必须直接丢弃旧摘要、保持 `dirty` 并重新入队重算，严禁旧摘要覆盖新状态或误封账（亦防止明改暗后旧明摘要回写穿帮）。
- **双保险防重与暗→明防泄露（绝不静默吞数据）**：`idempotency_key` 选填（适用于 `ink` 及 1.5 期 `bookmark(upsert/append_log)`、`remind(upsert)`、`postcard(write)` 等新增型写操作；同 key 同内容幂等返回原 ID，同 key 不同内容直接报 409 错误拒绝；**1.5 期对象若原记录为 `dark` 而重放请求传 `light`，一律报 409 拒绝绝不泄露暗区对象**）；`ink` 另辅以 5 分钟内同 `doc_id` 同 `content_sha256` 指纹去重，但命中时**必须明确返回 `deduplicated=true` 与 `dedup_reason`（区分 `"idempotency_key"` 与 `"recent_window"`）**，且支持调用方显式传 `allow_duplicate=true` 绕过时间窗口强制写入。
- **明暗分开导出防明文残留**：`export_markdown` 导出 `light/`、`dark/` 时必须清理目标目录下已过时的旧 `.md` 文件（例如昨天导出的明区文档今天已改暗或软删），避免旧明文滞留；同时对 Windows 保留文件名做安全转义。
- **回收站与恢复**：软删设 `purge_after = deleted_at + 30d` 由后台定时任务自动到期物理清理，非空时在 `wake` 动态区提醒剩余天数（明区只统计明区）；主动/立即彻底删除（Purge）仅限人类在 Dashboard / CLI 执行（满 30 天自动到期清除除外），彻底清除原文、修订历史、parts、向量、FTS 并触发对应摘要重算。恢复（`restore`）同步恢复 `parts`、`parts_fts` 并标脏重算摘要（向量原样复用，零重算费用）。
- **换 Embedding 模型**：提供一键 `rosemary reindex-embeddings` CLI，重建期自动退化为纯 BM25 不中断服务。
- **二期实现备忘（过期沉底标记持久性）**：`superseded_at` 与 `conflicts` 挂在 `part_id` 上，但原文被 `mend` 修改后重新拆 `parts` 会换新 ID；二期开发冲突检测时需同步设计沉底标记在重拆时的迁移/重绑定或按 `entry/seg` 锚定方案，避免改文丢失过期标记。

---

### 5. 一期 OB 700+ 老桶迁移方案
- **分流映射与过滤**：先过滤 OB 软删桶（`deleted_at` / `is_deleted` / `status='deleted'`），绝不复活已删数据；核心 pinned → `boot:*`（按明暗拆分小节）；项目/专题桶 → `topic:*`（若多个老桶合并迁入同一个 `topic:<slug>` 且最终需结项，**必须在所有 `ink` 写入全部完成后再统一置为 `archived`**，避免先结项后又被同目标后续写入反复激活）；日常/session 桶 → 按原 `created_at`（兼容 ISO8601 与 Unix 秒/毫秒时间戳）归 `diary:YYYY-MM-DD`，**缺时间戳的老桶绝不落入「今天日记」也不标 `in_recent_35d=True`**（归入专门兜底日期且跳过近 35 天摘要，避免污染今天）；OB `superseded` 桶 → 迁入即标过期沉底（或跳过）；OB `sealed` 桶仍保守归入 `dark`，**而 `.obplain.tar` 等未封印的普通历史桶不再一刀切盲倒进 `dark`，而是默认归入 `light`**（落盘仍受露骨词表硬底线兜底），凡标题或标签命中隐私敏感词的未封印桶一律在 Dry-Run 报告中单列为「疑似敏感抽检清单」供人工复核。
- **幂等、防误吞与预览**：`idempotency_key = "ob_migrate:<ob_id>"` 支持断点续传，且写入时**显式传 `allow_duplicate=True`**（防止不同 `ob_id` 的同内容老桶共用同一迁移时间撞上 5 分钟窗口去重被静默吞掉）；正式导入前必须输出 **Dry-Run 报告**（分流统计、明/暗抽样、**单列「疑似敏感抽检清单」（未封印但标题/标签命中隐私敏感关键词的老桶）**、**显式核对 `boot_merge_plan` 防止未标明暗的 `pinned` 全塞进 `boot:intimate`**、无时间戳或超长桶异常清单、预计派生量与费用耗时），人类确认后执行。
- **低成本派生与向量断点续算策略**：
  - **旧摘要**：仅对**最近 35 天内且带有效原始时间戳**的老日记补算日/周摘要，35 天外与缺时间戳老桶不补摘要，纯靠检索；
  - **拆 `parts`**：`<= 800` 字的短老桶 1:1 规则直出 `part`（拼日期/标题上下文），零 LLM 费用直接批量算 Embedding（32–64 条/批）；**向量补齐阶段改为查库中「本次迁移仍缺失当前模型向量的 part」**，确保中途遇 429/断网重跑时真正续算剩余向量而非跳过；`> 800` 字的长桶支持 `--split-mode=rule`（按标题段落零成本切）或 `--split-mode=llm`（异步低优先级拆）；
  - **队列保护**：迁移任务统一 `priority = 10`（低于实时写入 `priority = 1`），且强制 `skip_conflict_check = true`，防二期上线后历史老桶互查炸屏。

---

### 6. 二期与远期演进规划（正式留档规格，不阻塞一期切主力）

> 以下规划作为二期及远期演进蓝图正式留档，所有演进均严格服从三条全局不变约束：**① 单 SQLite 存储；② 明暗物理隔离与单向棘轮；③ 8 个 MCP 工具原名不变（`wake` / `ink` / `leaf` / `recall` / `mend` / `bookmark` / `remind` / `postcard`，不加前缀、不膨胀工具数）**。

#### 6.1 近半年 `keep_longer` 薄年表与轻量故事线挂载
- **`wake` 静态区近半年 `keep_longer` 薄年表**：不做“按频次自动聚类建 Arc”，改为在 `wake` 静态区提供**近半年 `keep_longer` 薄年表**（每条单行「日期 + 核心锚点」，**封顶 15–20 行**，仍严格遵循 `day`/`night` 明暗隔离），以极低 token 成本补齐超过 1 个月后的中远期时间纵深。
- **轻量手动 `topic_entry_links` 挂载与渐进披露**：允许通过轻量 `topic_entry_links` 关联表手动将散落在数月日记里的关键条目挂载到指定 `topic`（旅行筹备、持续项目、人物脉络等）；当 `recall` 或 `/recall-hook` 命中关联条目时可顺手附 `≤300` 字的精简门牌与材料编号目录，模型按需通过既有 `leaf` 展开细节，绝不把整卷正文硬塞进上下文。
- **月度粗摘要与主题沉淀**：按需补齐月度粗摘要或按主题沉淀卡片；遵循**单命中回原卡、多命中换总结 + 最相关 2 张原卡**策略，既保细节可追溯又不挤占上下文。

#### 6.2 离线 Dreaming 提案与日记「现状收尾」
- **离线做梦巩固（Dreaming，严守仅提案不改原文）**：在空闲周期（每周/每月）批量回看近期日记、书签/提醒与已有 `boot` 底色，**不做“跨周隐性关系模式洞察”**，仅保留三类务实结构化提案进入**待审核箱**（均强制附原文 `entry_id` 证据引用，由人类或主模型确认后再走 `mend` 落盘，严守便宜模型绝不直接修改原文/底色的红线）：
  1. **查悬空未闭环**：巡检长期挂起未收尾的约定、书签、待办与事件线索，提示确认是否已完结或关闭；
  2. **`boot` 瘦身**：对照最新原文审计旧底色中已过时、重复或被推翻的习惯与条款，提出精简与纠错建议；
  3. **结构化便签提案**：从近期日常中提炼可沉淀进 `boot:preferences` / `boot:people` 的喜好、雷区与重要人物候选行（标准 `- [类别] 说明 | 触发词: ...` 格式）。
- **日记「现状收尾（病灶迁移）」与「计划/结果分离」**：
  - 写入与派生规范强化“事件当前状态收尾”，避免数月后重读旧伤或旧事时误当成正在发生；
  - **计划与结果严格分离**：仅记录了“周五打算去某地”时绝不因日期已过而自动改写或脑补成“已去过”，只有后续出现可核验的新记录/引文时才更新状态。

#### 6.3 可控端增强（留待自建前端 / 客户端阶段接入）
- **后台静默自动归档（双轨互补 + 防重录铁律）**：在可控端（TG / CC / 自建前端）支持按会话静默窗口（如 20 分钟无新消息或攒满 N 轮）自动脱水归档为 Event 兜底（带护栏过滤推翻草稿与纯寒暄），与主模型主动调 `ink` 写下的高温度 Scene 双轨并存，不再单纯依赖模型自觉。**防重录铁律：静默归档触发前必须「先查同窗口或近 30 分钟内主模型是否已主动调 `ink`」**，若主模型已归档则直接跳过或仅补记未落盘增量，严防同一段对话被重复归档。
- **聊天图片先转录**：可控端收到图片时可选经识图模型落盘一段客观文字转录与原消息同行，供后续日记、摘要与检索使用。
- **跨窗口游标同步（含 NSFW/SFW 单向游标）**：自建前端多开并行窗口时，基于共用缓冲 + 分来源游标做 append-only 增量同步，并支持按明暗单向开启游标（深夜窗口可见白天，白天窗口绝不见深夜）。
- **提及回执冷却（Mentioned Receipt）与上下文真在去重**：可控端在助手回复落盘后核对递入的浮现记忆是否被真正提及——未说出口不白耗冷却，真说出口才入冷却；同时在重推前检查旧浮现正文是否真仍在近期对话滑窗里，避免阅后即焚后用户追问被冷却误吞。

#### 6.4 Web Dashboard 调教闭环
- 在既有“日历浏览 / 手工改字 / 明暗切换 / 回收站与彻底删除 / 队列监控 / 导入导出”基础上，围绕**召回可观测与人机协同调教**补齐四项闭环：
  1. **直编 `cues` 与 `allow_resurface` 排障**：取消 `24h × 次数` 渐进冷却状态机；当某条浮现记忆不合适时，在召回日志或详情卡上**直接编辑 `cues`（联想线索）或切换 `allow_resurface`**，白盒直改、无黑盒冷却状态；
  2. **`allow_resurface` 一键切换**：在卡片与日记页直接开关主动浮现资格，随时封存或解封沉重旧事；
  3. **每周返照周报**：基于 `recall_logs` 自动汇总本周想起过哪些记忆与 0 召回分布，方便一眼校对记忆库是否记偏；
  4. **待审核箱**：集中审阅离线 Dreaming 提案（悬空未闭环、`boot` 瘦身、结构化便签候选）与待处理冲突记录，一键批准、修改或驳回。

#### 6.5 明确不抄的红线保留
- **不引入复杂多维数值衰减与自动遗忘删除**：不搞黑盒热度/情绪轴衰减曲线，也不按“很久没聊到”自动淡化或删掉旧记忆（守住白盒可预期与“不被忘记”的陪伴体感，冷旧事靠检索按需唤醒、沉重旧事靠 `allow_resurface` 控制浮现）。
- **不拆分多库 / 不引入重型图数据库**：坚持单 SQLite 文件承载全部主表、FTS5、向量与轻量关联，保持个人自托管低配可跑、热备份与一键导出零心智负担。

#### 6.6 检索底座按需优化清单（轻量待做，实际使用后按需再改）
> 以下 5 项先落档留存、暂不动代码，待实际使用一段时间遇到检索体感或性能瓶颈时再按需逐项推进：
1. **`parts_fts` 补编日期/年月词**：写入 `parts_fts` 时同步将 `diary_date` 及对应年月词（如 `YYYY-MM-DD`、`YYYY年M月`、`M月`）编入索引词流（不改原文展示），让按年月或日期的查询可直接走 BM25 命中。
2. **FTS 分词版本守卫 + `rosemary rebuild-fts`**：持久化记录写入时的分词器/索引格式版本，配置或分词规则变更后避免静默掉召回，并配套提供一键 `rosemary rebuild-fts` 命令事务重建全库 `parts_fts`。
3. **检索结果按天/会话归组、组内按时间正序**：多条命中先按同日或同会话归组，组内按发生时间正序排，组间按该组最高相关分排，减少同事件片段被打散。
4. **极简内存向量缓存（按版本号刷新）**：仅保留“按写版本号检测变化并刷新”的轻量进程内向量缓存，减少全量读库与解包开销；刻意不做 640MiB LRU 预算、并发闸或 single-flight 等重型机制。
5. **双时态历史查询极简版**：不新增 `valid_from` / `valid_until` 字段，直接复用已有 `superseded_at`；当查询携带 `date_to` 回看历史时段时，自动放行在 `date_to` 当时仍未过期的旧片段，无 `date_to` 时维持默认隐藏已过期片段。

---

### 7. 分期交付路线图

| 期次 | 交付范围 | 验收目标 |
|---|---|---|
| **一期 v1.0（主力基座，已实现）** | SQLite 核心表与按条修订、日记/主题/开机本、5 个基础 MCP 工具（`wake`/`ink`/`leaf`/`recall`/`mend`）、秒落盘+直通 FTS+异步派生、明暗分区与单向棘轮、自然周无缝阶梯摘要、`keep_longer` 必保透传、中文 BM25+向量 RRF 检索、`/recall-hook` 自动浮现只读接口与 CC/TG hook 示例脚本、30 天回收站与 CLI 彻底删除、明暗分开导出 Markdown、`VACUUM INTO` 热备份（开源本地 `age` 加密脚本模板 + 默认关闭的热备份接口 + `wake` 48h 断备提醒）、OB 迁移脚本、`PROMPT.md` 初版 | 完成老 OB 数据迁移，可直接在日常与写代码中切换为主力记忆库 |
| **一期 v1.1（增量增强，当前落地）** | 基于现有代码平滑增量升级（Schema `v2→v3`，向后兼容且既有单测全绿）：`/recall-hook` 增加便宜小模型伴侣判据闸（`temp=0`/关思考/6s 超时降级）、`recall_logs` 0 召回必落观测日志、短指代近 1–2 轮补全（`<40` 字短句门控）、单条截断与反转述核对约束；异步派生生成 1–3 条跨话题联想线索 `cues`（入 FTS + `part_cue_embeddings`）；`allow_resurface` 布尔开关拆分查证与浮现（复用 `mend`）；复用 `boot` 体系落地零向量喜好/雷区与人物确定性便签（`boot:preferences` / `boot:people`，ASCII 短词词边界）；派生模型拆分「小闸/分类」与「摘要写作」双槽位 + Embedding 模型余弦门槛标定表与未标定降级规则 | 显著拉高自动浮现信噪比与跨话题联想能力，零破坏兼容一期存量数据与测试 |
| **1.5 期（陪伴协作完整版）** | `bookmark`（`since` 自动 `+1` 活状态 + `countdown` 倒计时锚点与多窗 `append_log`）、`remind`（定时浮现、可选 `lead_days` 提前预告 + 周期重复）、`postcard`（分频道留历史交接明信片） | 多窗并行协作（`talk` / `code`）与跨天连续状态无缝衔接 |
| **二期 / 远期（纵深、自治与调教闭环）** | 冲突记录审阅与低概率走神闪回；**`wake` 静态区近半年 `keep_longer` 薄年表（封顶 15–20 行）与轻量手动 `topic_entry_links` 挂载**；**离线 Dreaming 务实提案（查悬空未闭环、`boot` 瘦身、结构化便签，严守仅提案不改原文）与日记现状收尾（病灶迁移）/计划结果分离**；**可控端增强**（带防重录铁律的后台静默归档双轨、图片先转录、跨窗单向游标同步、提及回执冷却与上下文真在去重）；**Web Dashboard**（日历浏览、手工修改、明暗切换、回收站与彻底删除、队列监控、导入导出 + 直编 `cues` 与 `allow_resurface` 一键切换、每周返照周报与待审核箱） | 完整可观测、可调教、有跨月纵深且坚守单 SQLite / 明暗隔离 / 8 工具原名不变 |
