# 多 Agent 科研工作流

在主仓根目录启动 Codex。项目级角色位于 .codex/agents，由主会话按任务调用。新会话先读 AGENTS.md，再定位工作区现有的 research_governance/RESEARCH_STATE.md、DECISION_LOG.md、EXPERIMENT_REGISTRY.csv 与 EVIDENCE_RECORDS.csv。仓库单独克隆时，若工作区历史台账不可用，报告缺项并从已提供的合同和交付件恢复。每轮只认一项活跃研究问题。状态与决策回写现有治理入口，不建第二份全局台账。

## 分工与协作

|角色|交付|可以并行的时机|
|---|---|---|
|scientist 首席科学家|瓶颈、竞争解释、一个可证伪假设、退出条件|冻结产物已就绪时，可与文献和架构审查并行|
|literature_reviewer 文献审查|最近论文、源码版本、可比机制、反例和未知项|只读，与架构审查并行|
|architect 软件架构师|入口、调用链、历史依赖、最小变更及回滚|只读，与文献审查并行|
|engineer 算法工程师|授权范围内的最小修改、正确性和回归结果|先确认范围。每个文件只有一个写入者|
|experiment_lead 实验负责人|冻结合同、复算、实际成本、分母、结果边界|可提前检查无标签身份和资源。合同与真实执行保持顺序|
|independent_reviewer 独立审稿人|针对证据的晋升建议、反证、风险和缺项|接收冻结证据后独立核对。提案、实现、注册或执行者不得担任|
|主会话 协调者|统一任务简报、冲突裁决、对用户的交付、状态和 Git 同步|一般同时分派两项独立任务，再汇总。角色不设为常驻|

任务简报只包含目标、阶段、证据路径与权限、可写路径、预算及停止条件。Agent 返回结论、证据定位、未核验范围和建议。普通工程修复、短审计和已有合同内的复算可由主会话直接处理。只有科研主张、方法晋升等确需独立判断时才增加审稿。审查指令约束协作行为，数据隔离和执行权限继续使用原有合同及监督器。

## 从问题到交付

1. 读取原始记录，区分生成、可达性、拟合、选择和审核。并行复核最接近文献与代码依赖。没有依据继续时，形成独立失败或阻塞记录。
2. 明确一个假设、主对照和终止标准。实现时只改分配的机制。失败后先评估旧假设，再决定是否立项。
3. 继续使用工作区 research_governance/research_control.py 的 seal、register、verify、execute 或项目已有冻结入口。真实运行与 API 继续按原合同授权。沿用已有明确的续跑授权。搜索、校准、评价和报告数据保持原角色。测试或参考答案按冻结合同隔离。
4. 独立审查人只读复核原始产物。APPROVED 表示本案记录的晋升范围通过。BLOCKED 写出条件，FAILED 退出当前假设，ARCHIVED 可追溯复现。EXPERIMENTAL 不进入正式默认路径。发布科学主张仍要求相应级别的确认与证据。
5. 完成后汇报版本、证据层级、指标、失败、历史影响、唯一下一步与用户操作。按原合同交付日志、散列、失败和 UNKNOWN。通过验证的代码提交并推送已授权的主仓 main 或项目自有 Benchmark 固定分支。凭据、数据和封存内容留在授权位置。

## 可选交接核对器

跨会话、跨 Agent 和拟晋升案件可用 research_case.py 保存已有材料的引用。它校验文件散列、阶段链、审查人分离和终态一致性。审查人的身份须对应本轮真实会话或人员，协调者负责核对，脚本本身不是签名系统或实验授权器。历史只读审计可直接在 question 后给出有证据的阻塞或退出结论。原有研究状态及实验合同继续生效。

在 Windows CMD 中，从主仓根目录运行。案例文件可置于工作区已有 research_governance 下。

```cmd
python research\governance\research_case.py new ..\research_governance\case.json --id example --question "要证伪的研究问题"
python research\governance\research_case.py artifact ..\research_governance\RESEARCH_STATE.md --root ..
python research\governance\research_case.py check ..\research_governance\case.json --root ..
```

字段与示例见 [交接记录格式](CASE_FORMAT.md)。角色配置格式参考 [Codex 项目级子 Agent](https://developers.openai.com/codex/multi-agent)。
