# 交接记录格式

使用 new 创建 JSON。case 的 stages 按 question、prior_art、hypothesis、implementation、contract、execution_audit 顺序记录。每个记录包含 role、actor、finding、artifacts。artifacts 为具有 path 和 sha256 的数组，path 相对于 check 传入的工作区。可用 artifact 生成单个引用。证据可指向现有合约或原始结果，避免重复打包。

|阶段|role|代表性材料|
|---|---|---|
|question|scientist|问题与原始发现|
|prior_art|literature_reviewer|论文和官方源码核查|
|hypothesis|scientist|机制假设、失败条件及对照|
|implementation|engineer|源码和正确性证据|
|contract|experiment_lead|原有工具注册的冻结合同，另填写顶层 data_boundary|
|execution_audit|experiment_lead|终态、分母、预算、统计与日志|
|promotion_review|independent_reviewer|反证、批准范围或失败依据|
|delivery|coordinator|交付清单与决定|

actor 使用实际人员或稳定会话身份，同一人或同一会话换角色时保持同一标识。审查额外记录 outcome 和 reviewed_sha256，后者包含问题证据以及已有合同、执行证据的散列。提前的拒绝、阻塞允许在问题阶段直接审查。历史冻结缺口写入 finding，避免伪造流程。

execution_status 使用 NOT_RUN、RUNNING、HOLD、COMPLETE 或 COMPLETE_WITH_FAILURES。evidence_level 使用 null、CORRECTNESS、DEVELOPMENT 或 INDEPENDENT_CONFIRMATION。顶层 status 表示研究处置，与执行状态分开，取 EXPERIMENTAL、BLOCKED、FAILED、ARCHIVED 或 APPROVED。next_action 可写可核验的关闭决定。

```json
{
  "role": "independent_reviewer",
  "actor": "session-identity",
  "finding": "预注册主比较未通过，退出待验证机制。",
  "outcome": "FAILED",
  "reviewed_sha256": ["问题证据散列", "冻结合同散列", "执行证据散列"],
  "artifacts": [{"path": "research_governance/review.md", "sha256": "审查报告散列"}]
}
```

若审查后合同或证据变化，留存原版，使用新记录并重新审查。已有执行合同和独立验证资格规则继续决定是否能够运行或升级。
