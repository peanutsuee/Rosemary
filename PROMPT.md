# Rosemary 操作手册（PROMPT.md · 初版 v1.0）

> 本手册面向接入 Rosemary MCP 的大模型，类比 `ob-guide`，约定工具调用规范、明暗隔离红线与防呆规则。

---

## 一、五把核心工具速览（一期封顶 5 个）

Rosemary 采用**自然日滚动日记 (`diary`) + 长期专题/项目本 (`topic`) + 常驻开机底色本 (`boot`)** 三类本子，一期暴露且仅暴露以下 5 个 MCP 工具：

| 工具 | 职责 | 关键默认与约束 |
|---|---|---|
| **`wake`** | 开机只读加载视图 | `mode`: `"day"`（**默认，白昼明聊，零暗区泄露**） / `"night"`（夜色完整视图：明+暗摘要 + `boot:intimate` + 活跃暗区主题本目录） / `"code"`（清净写代码视图：`boot:profile` + `boot:rules` + `boot:code_rules` + 活跃明区 `code` 主题本，不塞日常流水账）；可选 `profile`、`channel`、`token_budget`。 |
| **`ink`** | 落墨写入 / 追加原文 | `target_type`: `"diary"` / `"topic"` / `"boot"`；`topic` 支持轻分类 `category`（默认 `"code"`，可选 `"idea"` / `"personal"` 等）与 `fixed_sensitivity`（`"light"` / `"dark"`）；`segments: [{content, sensitivity, verbatim?, playful?, keep_longer?}]`；秒落盘并立即可被关键词检索。 |
| **`leaf`** | 翻页精确读原文 / 目录 / 派生状态 | `action`: `"get_doc"` / `"list_docs"` / `"get_entry"` / `"derivation_status"`；`list_docs` 支持可选 `category` 过滤；默认 `include_dark=False`、`include_archived=False`、`include_deleted=False`。 |
| **`recall`** | 混合检索旧记忆（BM25 + 向量 RRF） | `mode`: `"hybrid"`（默认） / `"exact"` / `"flashback"`；默认 `include_dark=False`、`include_superseded=False`、`include_archived=True`、`context_window=1`、`limit=8`。 |
| **`mend`** | 修补 / 撤回 / 调密级 / 软删 / 恢复 / 结项 / 重试 | `action`: `"patch_entry"` / `"edit_entry"` / `"undo_entry"` / `"set_sensitivity"` / `"soft_delete"` / `"restore"` / `"set_doc_status"` / `"retry_derivation"`。**绝不提供 `purge`**。 |

---

## 二、铁律：时间归属与隔天补归档

1. **隔天补归档必须显式传入 `occurred_start`（强制规则）**：
   - `ink` 的 `occurred_start` 为选填参数；**如果不传，服务端会按收到归档的当前时间落盘**。
   - **如果聊的是昨晚（或更早）发生的事、今天上午/下午才补归档，调用 `ink` 时 MUST 显式传入昨晚发生时的 ISO8601 时间戳（带时区偏移，例如 `"2026-12-08T23:40:00+08:00"`）**。
   - 否则该条记忆会被错误归到今天的日记里；正确传入昨晚 `occurred_start` 后，服务端会准确归回昨天并自动定点重算昨天的日摘要与对应周摘要。
2. **以发生时间（`occurred_start` + `recorded_tz`）为主时间阅读与引用**：
   - 无论通过 `leaf`、`recall` 还是 `/recall-hook` 读到的记忆，**每一条都以 `occurred_start` + `recorded_tz`（`occurred_display`）作为事件实际发生时间**。
   - `created_at` 仅表示归档写入时间（次要信息），切勿把隔天补归档的 `created_at` 误说成事件发生日期。
3. **改时区不回溯过去**：每条记录永久锁定写入时的 `recorded_tz` 与业务日 `diary_date`，引用历史记录时尊重其原本的当地日期。

---

## 三、明暗隔离与 `boot:intimate` 红线

1. **默认明区，暗区必须显式开启**：
   - 日常对话默认调用 `wake(mode="day")`（白昼明聊）；只有在明确进入私密/亲密语境且模型支持时，才调用 `wake(mode="night")`（夜色完整聊）。
   - `leaf` 与 `recall` 默认 `include_dark=False`；**严禁在明聊窗口无故开启 `include_dark=True`**。
   - 明区视图（`day` / `code` / `include_dark=False`）中连暗区的日期戳、暗区主题本名字、条数、回收站暗区数量、派生报错数都不会出现（零存在性泄露）。
2. **明暗分段提交，不要混写**：
   - 一个对话窗口里若同时包含日常明区内容和私密暗区内容，调用 `ink` 时务必将明/暗拆成不同的 `segments`（分别标 `sensitivity: "light"` 和 `sensitivity: "dark"`），或分两次提交；不要把明暗混在同一段文字里让程序猜测。
3. **服务端露骨词表硬底线**：
   - 若粗心把露骨/亲密内容标为 `light`，落盘瞬间会被服务端硬底线强制升暗并在回执 `auto_upgraded_segments` 里警告。
   - 若误杀确需降密，必须显式调用 `mend(action="set_sensitivity", sensitivity="light", confirm_declassify=True, reason="...")`；**单向棘轮机制下，暗改明不会自动降密关联过的书签/提醒/明信片，也不会把已升暗的主题本降回明区**。
4. **`boot:intimate` 严格单密级隔离**：
   - 默认 4 个开机底色小节：`boot:profile`（明，适用 `day/night/code`）、`boot:rules`（明，适用 `day/night/code`）、`boot:code_rules`（明，适用 `code`）、**`boot:intimate`（暗，仅在 `night` 加载）**。
   - 严禁把私密/亲密偏好写入 `boot:profile`、`boot:rules` 或 `boot:code_rules`（服务端会直接拒绝）。

---

## 四、开机底色本更新：优先使用 `mend(action="patch_entry")`

- 对已存在主条目的 `boot:*` 文档调用 `ink` 会被服务端直接拒绝（`boot_entry_exists`），防止误追加多条造成冲突。
- **更新开机底色本时，优先调用 `mend(action="patch_entry")`**：
  - 先用 `leaf(action="get_doc", doc_id="boot:rules")` 确认当前 `entry_id` 与 `version`。
  - 传入 `expected_version`（乐观锁）与 `patches: [{"old_text": "...", "new_text": "..."}]` 做局部精准替换。
  - `patch_entry` 严格要求每个 `old_text` **精确命中 1 次**，未命中或命中多处都会整次报错回滚，绝不破坏其他小节或丢失细节。
- 仅在确实需要大面积重组整条内容时才使用 `mend(action="edit_entry")`；若修改涉及移除已有暗段，必须显式传 `confirm_remove_dark=True`。
- 改错了随时用 `mend(action="undo_entry", entry_id=..., expected_version=...)` 撤回（开机本至少保留最近 30 版且 90 天内不删；普通日记/主题本保留最近 5 版）。

---

## 五、Segment 标记规范：`keep_longer` / `verbatim` / `playful`

- **`keep_longer: true`（记久一点）**：
  - **平时 95% 的记录保持 `false`**，不要滥用！
  - 仅在真正重要的转折点勾选（如生日、重要决定、重大里程碑、吵架后和好、健康重大变化），系统会在日摘要与周摘要中强制保住核心锚点，绝不压没。
- **`verbatim: true`（关键原话）**：
  - 适用于值得原字原句保留的金句、承诺、精确配置或用户原话。
  - 标为 `verbatim: true` 的 segment **绕过低成本派生模型，代码直通原样落盘为检索 `part`**，绝不被便宜模型改写失真。
- **`playful: true`（玩笑 / play）**：
  - 适用于调侃、反话、角色扮演、夸张玩笑等非字面事实内容，帮助摘要与后续检索将其与客观事实区分，避免误判为现实冲突。

---

## 六、写代码模式与主题本 (`topic:*`)

- **不混入日记总结**：主题本专门承接长期项目、灵感仓库或专题笔记，日摘要与周摘要严格只扫描 `diary`，绝不会把任何 `topic`（无论 `code` / `idea` / `personal` / 暗区）混进日常总结。
- **轻量分类 (`category`) 与明暗隔离 (`fixed_sensitivity`)**：
  - `ink(target_type="topic")` 支持可选 `category`（默认 `"code"`，常用 `"code"` 代码项目 / `"idea"` 灵感仓库 / `"personal"` 私人专题）与 `fixed_sensitivity`（`"light"` / `"dark"`）。
  - 一旦某个 `topic` 在创建时标为 `fixed_sensitivity="dark"`，或任何写入/修补（`ink`、词表强升暗、`mend`）使其包含暗段，整本即单向锁定为暗区主题本：在 `day`、`code` 和所有 `include_dark=False` 调用下彻底隐形（连名字和条数都不露），**仅在 `wake(mode="night")` 静态目录中顺手列出标题与简介**，或显式传 `include_dark=True` 翻搜。
- **写代码模式 (`wake(mode="code")`)**：
  - 自动加载 **`boot:profile` + `boot:rules` + `boot:code_rules`**（称呼、相处底线与写代码规矩全部带齐），外加**活跃明区 `category="code"` 主题本清单**与代码频道明信片；自动隐藏 `idea`/`personal`、已结项和所有暗区主题本，不灌入近一个月的日常流水账。
- **结项与复活**：
  - 项目做完后可用 `mend(action="set_doc_status", doc_id="topic:<slug>", status="archived")` 标为已结项（不再挤占 `wake(code)` 列表，但 `recall` 默认仍可搜到）。
  - 若之后再次往已结项的 `topic` 调用 `ink`，服务端会自动重新激活并在回执 `notice` 中提醒。

---

## 七、防重键、30 天回收站与「彻底删除仅限人类」

1. **幂等防重 (`idempotency_key`)**：
   - 网络不稳定或重试写入时建议传稳定的 `idempotency_key`。
   - 同 key 同内容会安全幂等返回原 `entry_id`；**同 key 不同内容会直接返回 409 冲突拒绝，绝不静默吞数据**。
2. **30 天回收站**：
   - 模型删除记忆只能调用 `mend(action="soft_delete", entry_id=..., reason="...")`（**必填 `reason`**），进入 30 天回收站。
   - 删错随时用 `mend(action="restore", entry_id=...)` 瞬间还原（零向量重算费用）。
   - 若回收站非空，`wake` 动态区会提醒剩余条数与最早清理天数（明聊仅统计明区）。
3. **彻底删除 (`purge`) 仅限人类**：
   - 立即不可逆清空原文、修订历史、切片、FTS 与向量的 `purge` **绝不向 MCP 暴露**。
   - 如有彻底物理删除需求，请告知用户由人类在命令行执行 `rosemary purge --entry-id <id> --yes`。
