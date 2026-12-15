# Structured-loop 空正文传输修复

原运行 `structured_feedback_run0007_linked_20261113` 保留为首坐标 provider-content-missing 失败；105 个坐标未执行。没有接纳/最终评分结果。旧日志无法恢复 finish reason 或 token 消耗，不能补造历史根因。

本轮修复：

- ProviderRuntime 对空正文保留实际 HTTP 状态、白名单 finish reason、usage、正文/推理字段字符数；不保存推理正文，不把推理当作答案。畸形 choices 安全拒绝。
- 默认历史行为继续 fail-fast。仅新结构实验显式开启 `retry_empty_content=True`，每请求总 attempts=2；2xx 非截断空正文可在相同参数下重试一次。length/filter/tool termination 仍立即失败。通用传输错误沿原有有界重试机制处理，全部 attempts 均计费并保存。
- Structured adapter 接受空正文失败后最终成功的请求链，但不接受最终失败或将 429 当 abstention。失败日志保存安全的传输诊断。
- max_tokens 仍为4096，reasoning_effort、生成权限、接纳和评分未改。没有根据效果改变参数。
- 人工 preflight 现分别验证 Blind/Local，8 个父公式、5 个输入、32 条人工样例；每种模式一次提案、两次执行。正常共7次名义调用，最多13次provider attempts（含1次transport probe）。
- 新矩阵正常名义调用上限2544，物理 attempts 上限5088；这改变了传输协议，必须生成新 freeze，不覆盖旧记录。

52项相关正确性/回归测试分批通过；无真实provider请求。测试文件位于 `D:/01/666/outputs/structured_transport_repair_20261113/`。

修复验证的是代码行为；真实服务是否恢复应由新的人工preflight确认。旧失败是否因为输出截断仍未知。

后续 r1 人工预检提供明确诊断：HTTP200、finish_reason=length、completion_tokens=4096、reasoning_chars=7294、content_chars=0。确认本次为输出预算耗尽。后续新版本统一设置 max_tokens=16384（预检和正式四臂一致），其余参数不变；不会在看到实验效果后改变预算，length仍立即停止。该证据不能倒推旧运行一定具有同一原因。
# Artificial contract follow-up: bounded plan parsing

The r4 artificial probe completed both Blind execution slots. Its Local
response returned five plans for a four-slot request. The previous exact-count
check discarded the entire array before validating individual entries. Offline
inspection of the saved response confirms all four prefix entries are valid.
No scientific response or provider call was used for this diagnosis.

The new registration explicitly binds
`plan_budget_policy=response-order-prefix-no-refill-v1`. Only the first four
response entries can be parsed for selection. Extra entries stay in the raw
response and are recorded as budget rejections. Missing/invalid/duplicate slots
are not refilled, and no extra requests are made. The same rule applies to
preparation and all experimental arms. The minimum of two valid plans needed
by the paired selector remains unchanged, as do compiler and admission rules.
This is a prospective protocol amendment, not a retroactive pass for r4.

Related artificial-probe fixes also retain their boundaries: material aliases
may be inlined only as exact AST subtrees; ordinary execution rejection remains
a rejected slot, and preparation requires at least one materialized candidate
in each context's original two slots. No replacement calls are made.

Validation: the five structured plan/preparation/loop/matrix/provider test
modules pass all 39 tests under the registered Python environment. A separate
read-only replay of r4 returns four valid prefix plans for each context, with
one excluded surplus Local plan and zero new provider calls. Historical
registration and failure files are unchanged. A new r5 preparation is required
before formal execution; the previous source manifests must not be reused.

# r5 matrix failure and prospective r6 amendment

The r5 run completed two coordinates, failed at coordinate 002 cycle 1,
and left 103 coordinates unexecuted. Its legacy failure_count=104 combines
one attempted failure with those unexecuted allocations. Historical files
remain unchanged. No efficacy scores were used to choose this repair.

All four returned plans had site_expression and site_size annotations. The
strict five-field parser rejected them before selection. The revised parser
allows only these two optional echoes, checking expression AST and node count
against the immutable catalog. Echoes do not enter selector features or plan
identity. Unknown fields and contradictory echoes remain invalid. Read-only
replay of the saved response accepts three plans; the first retains a node
count mismatch rejection. No new provider calls were made.

The new plan_failure_policy is
verified-site-echo-or-reject-insufficient-pair-keeps-bank-v1. Fewer than two
valid plans consumes the generation cycle without execution or replacement
calls, preserves the deployed Bank, and creates no selector observation.
Later cycles continue normally. Transport, numerical, identity and data-role
failures still terminate the run. All arms share this policy. Summary now
separately reports completed, attempted-failure and not-executed counts.

This is an explicit prospective failure-policy amendment. r5 remains incomplete
and must not be relabeled a completed run. New r6 registration and output paths
are required. Tests: 44 passed across structured plan budget, preparation,
feedback loop, matrix and provider recovery modules. Synthetic end-to-end tests
cover zero/one valid plans in either cycle, exact Bank preservation, subsequent
cycle execution and no invented observations or replacement calls.
