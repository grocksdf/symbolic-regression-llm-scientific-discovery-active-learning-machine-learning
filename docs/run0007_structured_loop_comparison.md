# 结构方案闭环及 Run 0007 对照

2026-11-13。代码已实现；验证范围为合成 correctness fixtures、历史文件身份与任务分配核查。尚未运行新的真实 LLM 效果实验。

## 本轮实现的闭环

1. 从当前部署的 Bank 构建父公式、可编辑 AST 位置和素材目录。
2. LLM 联合提出 `parent_index + site_path + materials + operation + rationale`。此时禁止返回完整候选公式或自评分数。
3. Random 或 Thompson 工作模型先选 primary/control 两个方案，先写入选择记录。
4. LLM 仅执行选中方案，返回替换子树；程序展开素材别名、按固定操作在指定位置拼接。不能偷偷更换父公式、位置或操作。
5. 编译、定义域检查、训练拟合及搜索交叉评分。control 用于配对学习与诊断，只有 primary 候选可进入接纳集合。
6. 本轮独立 calibration 拟合预测组合权重；独立 admission 决定是否部署。通过则保存实际组合及权重，失败保留本轮基准 Bank。
7. Feedback 臂使用部署组合在拟合数据上的真实预测分布计算下一轮 Local，并允许其结构成为下一轮父公式和素材；全臂完成后打开 reporting。

`new_skeleton` 与其他操作共享方案/执行预算，没有额外的零配额或固定比例；必须在根位置执行。新骨架仍受原安全语法、AST、资源限制和独立接纳约束。改变搜索权限是新方法定义，不能回写历史实验。

每轮 calibration/admission 使用不同的行；旧轮已读行进入下一轮的 generation ancestry。最终 reporting 不进入提议、方案选择、权重拟合或接纳。各臂独立 runtime、选择器状态、历史记录与输出目录；无共享 KnowledgeRuntime 写入。

Thompson 模型仅使用执行前的六个结构描述特征和已执行搜索折的配对增益。它是条件工作回归，不是公式真值概率或经校准的选择器。默认两轮只提供很少的在线学习样本，不能从代码通过推断其会优于随机。

## 四个新实验臂

| 臂 | LLM 可见 Local | 下一轮父公式/诊断 Bank | 方案选择 |
| --- | --- | --- | --- |
| blind_static_random | 无 | 固定 E0 | Random |
| local_static_random | 有 | 固定 E0 | Random |
| local_feedback_random | 有 | 实际独立接纳后的部署组合 | Random |
| local_feedback_thompson | 有 | 实际独立接纳后的部署组合 | Thompson |

各臂每轮同样 1 次方案请求、4 个方案槽、2 次执行请求；共两轮。静态臂也保留其已执行公式历史、累积 primary 候选参与最终评价，只冻结用于下一轮生成的父公式/诊断 Bank。因此“static”准确指 **无部署 Bank 反馈**，不表示完全没有任何生成历史。

主对比：`local_feedback_thompson − local_static_random`。
机制对比：Local、Bank feedback、selector 的相邻臂差值分别报告。原 E0 是共同零点。所有预测增益均为同 reporting 行上的平均 pointwise log-score 差；先平均 seeds，再等权平均任务，按任务 bootstrap。次要对比仅描述性，不声称多重检验校正。

相同名义槽位并不意味着相同实际算力。输出逐臂 provider 请求/attempt/token、有效方案、执行/物化/评分候选、拟合次数、接纳周期、生成耗时及最终预测原子数量。

## 与 Run 0007 的关系

已通过只读核查：53 个任务，seeds 2201/2202，106 坐标，与 318 个历史 arm score 的任务分配完全对应；HDF5 SHA256 为 `28280168829ab788ee730d6843595140388af6ef826bbccbd18bb3e8fae42f94`。

可复用的统一 E0 位于：

`D:/01/666/outputs/gap_retrospective_53_v1_run_20261028/generation/<family>/<task>/seed<seed>/SHARED_BLOCK.json`

这些 Bank 是 **2026-10-28 后续回溯实验生成的 E0**，不是 Run 0007 原始 E 臂。原 0007 从 `evaluated_hypothesis_bank` 构造其历史共轭预测评分；新闭环评价实际部署的受保护预测组合。因此：

- 可以报告同一 53-task 集合上的历史结果与新受控结果，并清楚列出不同版本、Bank 来源、评分和计算成本。
- 新四臂在相同 E0、相同数据角色、相同机会预算下直接配对，能够检验本轮机制增量。
- 不可将新增益直接减去旧 `+2.994` 当成方法改进量；不可声称已经复现 007 的完整原始算法或评分。
- 这些任务已有多轮开发使用，属于 retrospective benchmark，不是 untouched confirmation。

原 007 审计为 CONDITIONAL PASS：历史 318 个原始单臂分数未完整保存，完整早期进程日志亦缺失。新注册引用其哈希与任务映射，不把这些历史缺口改为已验证。

## 入口与预算

代码入口：`scripts/run_structured_feedback_matrix.py`。
完整矩阵为 106 坐标 × 4 臂 = 424 臂运行；最多 2,544 次名义 `complete_json` 调用。真实 provider attempts 与 tokens 另行记录。当前没有启动该矩阵。

先用实际 provider 配置完成 `scripts/provider_transport_preflight.py`，再将成功 gate 的绝对路径传给 prepare；prepare 只读取历史 JSON、文件哈希及 source/runtime identity，不读响应数组，也不调用 provider。旧 gate 不能证明今天额度充足。

```powershell
$env:HYPOTHESIS_MVP_ROOT = 'D:\01\666\hypothesis_mvp'
$python = 'D:\01\666\.venvs\llm_srbench_metadata_py312\Scripts\python.exe'
$runner = 'D:\01\666\llm-srbench\scripts\run_structured_feedback_matrix.py'
# $providerGate 指向使用正式模型、URL和env刚完成的成功transport gate。
# $freeze 指向新的注册JSON路径；$runRoot 指向从未存在的新输出目录。
& $python -B $runner --prepare $freeze `
  --source-output 'D:\01\666\outputs\gap_retrospective_53_v1_run_20261028' `
  --audit-scores 'D:\01\666\outputs\gain_localization_run0007_final_audit_20261020\REPLAY_318_ARM_SCORES.jsonl' `
  --provider-gate $providerGate
if ($LASTEXITCODE -ne 0) { throw 'Structured-loop registration failed' }
& $python -B $runner --freeze $freeze --output-root $runRoot
if ($LASTEXITCODE -ne 0) { throw 'Structured-loop matrix incomplete; inspect preserved failures' }
```

正式运行前还需要在实际 provider 上验证新“两阶段 JSON”契约的传输兼容性。当前自动测试使用可控 mock provider，不证明真实模型会遵守新协议。所有 code/runtime/input identity 都在 prepare 固定；变更后必须另建注册。

失败处理：格式/语法不合法的执行候选消耗该槽位并记录拒绝；不足两个合法方案、provider/数值/基础设施异常则终止当前坐标，保留后续未执行分配。任一坐标失败，不发布成功子集的总体主结论。严禁把 transport failure 当作模型 abstention。

## 验证

`tests/test_structured_feedback_loop.py` 覆盖真正 propose→选择→execute→编译→拟合→admission→下一代的 mock-provider 合成路径，以及素材/位置约束、实际接纳反馈、全臂冻结后 reporting、评分响应扰动隔离、跨周期行重叠拒绝、非法表达式、429、选择器状态隔离与重复更新拒绝。

`tests/test_structured_feedback_matrix.py` 用 53-task 元数据 fixture 检验完整分配、源哈希、失败保留和 task-level aggregation；不使用真实响应或 ground-truth equation。

测试记录在 `D:/01/666/outputs/structured_loop_correctness_20261113/`。本轮实现没有改写原 statistical core、历史记录或论文，尚不能宣称预测收益或新的科学发现。
