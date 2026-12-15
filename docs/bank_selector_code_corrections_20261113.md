# Bank / Local generation / selector：代码修正与验收

日期：2026-11-13。范围：实现修正、合成正确性测试、历史 artifact 只读核查。
本轮没有新 LLM 请求、真实效果重跑或 confirmation 数据访问，也没有修改历史结果。

## 已确认的问题与修正

| 问题 | 本轮实现 | 能解决什么 / 不能推出什么 |
| --- | --- | --- |
| 旧预测消融为 plugin 重新估计校准集噪声，Bayes 没有对应机会 | 新增固定 Bank 的四臂校准诊断 runner；两类预测分布都提供有/无尺度校准的版本 | 排查校准机会不对称；并不保证 Bayes 优胜，也没有隔离先验收缩、参数不确定性和位置拟合的全部差别 |
| 随机对照候选也进入每个 selector 的最终候选 Bank | 新增显式 `shared-plan-primary-only-selection-v1`；对照仍用于配对学习与诊断，只有 primary 可入候选 Bank | 更直接测量策略选择的增量；这是新的实验语义，不能把旧实验改名为该对照 |
| 原 selector 的 LLM 请求没有 Bank Local 诊断 | 新增 `selector-bank-context-generation-v1`，显式 Blind / Local 模式 | 让训练侧 Local 信息在公式生成前真实进入请求；尚不是完整的父公式＋子树＋素材＋操作联合规划器 |
| 修正后若重新生成，难以区分候选变化与 selector 变化 | 新增冻结原候选池的零 provider 回放入口 | 复用同一 E0、计划、任务和 seed，只重新计算选择阶段评分；属于历史开发诊断，不是 fresh evidence |

旧模式保持默认行为。新选择语义和新生成上下文都必须显式启用，不能静默改变历史 freeze 的含义。
主仓库 `hypothesis_mvp` 的统计核心、独立 admission 门槛和源代码均未修改。

## 四臂预测校准的精确定义

代码：`scripts/predictive_scale_calibration.py`、`scripts/run_bank_calibration_factorial.py`。

| 臂 | 预测分布 | 尺度处理 |
| --- | --- | --- |
| A | 最小二乘位置 + Gaussian plugin | 训练残差 MLE 尺度 |
| B | 同 A | 独立尺度子集上拟合正乘数 |
| C | 原共轭 Student-t 预测 | 原预测尺度 |
| D | 同 C | 与 B 同样的数据权限、优化器和边界 |

四臂共享原 E0、训练数据、结构集合和 stacking 方法。原 `gap_audit` 按行 ID 的 SHA-256 固定规则分为不重叠的尺度子集与 stacking 子集，划分不使用响应值；reporting 仅在所有坐标预测器落盘冻结后读取。

尺度优化采用各自**归一化预测密度**的 NLL。Student-t 的 scale 不是标准差，不套用 Gaussian 的闭式方差公式。数值域、容差和迭代上限在运行前固定；触边只报告，不按任务调整。优化失败、不可识别尺度或非有限密度均保留为失败，不加事后 clipping 或零填补。

主诊断对比为 D−B；同时保留 C−A、D−C、B−A 和校准交互。先平均同一任务 seeds，再等权平均任务。任何坐标未完成，均不发布成功子集的总体主结论。

这是 **split calibration**，不是 OOF cross-fitting。校准后的 Student-t 是后处理预测分布，不能宣称仍是原共轭模型的精确 posterior predictive；更不能把 D−B 单独解释为“贝叶斯推断的纯因果作用”。本轮未评估新方法的真实效果或区间覆盖率。

## Selector 隔离与成本

代码：`scripts/predictive_plan_search.py`、`scripts/run_selector_pool_replay.py`。

每个 block 保留 primary 和随机 control 两个评分机会。两策略共享同一个冻结池，拥有独立状态与相同初始先验、相同机会预算。新模式下 control 的观测仍训练该策略，但 control 候选不直接进入候选 Bank。最终独立 admission 仍使用原方法。

记录 slot role、support identity、入候选 Bank 资格和实际进入状态；分开计数 primary/control 的模型拟合、密度计算、优化开销以及 scorer 初始化开销；另记每臂搜索耗时与最终组件数量。相同评分槽位不等于实际计算量严格相等。

离线回放必须继承全部历史坐标和评分预算，核对 E0、COLLECTION、pool、PLAN 的哈希；实际重新编译的 pool 必须与原 pool identity 相同。不得调用 provider、重生成引擎、替换任务、换 seed 或只选成功行。其效应属于 retrospective development。

不能仅凭总摘要的 `complete=true` 重开历史评分角色：prepare 和 verify 均逐坐标检查 RESULT、attempt trace、generation hashes、calibration/admission/reporting 身份链，并将这些 artifact 的哈希绑定到新 freeze。缺失或矛盾时拒绝。这证明保存内容之间的一致性，不把文件时间戳当作执行时序证明。

新 Local / primary-only 模式额外绑定完整工作树代码内容及实际 Python/数值依赖环境：仅 Git HEAD 相同不够，未提交的依赖模块修改也会触发拒绝。旧 freeze 保留旧契约，不能冒充已满足新版本的完整来源约束。

## Local 生成输入

代码：`scripts/selector_llm_proposals.py`、`scripts/run_predictive_plan_matrix.py`。

- 新模式要求 typed `DataRole.DEVELOPMENT`，诊断必须绑定真实拟合数组和 Bank identity；拒绝独立角色重叠或错误数据源。
- Blind/Local 使用相同父公式列表、语法、调用次数、候选配额和公共 Bank inventory；只有 Local 增加训练侧区域诊断。
- Local 轴采用全部拟合输入维度的固定规则，不根据效果选择。
- `GENERATION_CONTEXT_FROZEN.json` 在调用 provider 前落盘；每个 REQUEST 都保存实际输入。
- 校准、admission、reporting 响应不能进入生成诊断。

这只是补齐生成输入契约。它没有验证完整多代反馈的有效性，也没有实现新的联合结构规划算法。

## 只读历史核查

审计：`D:/01/666/outputs/selector_mechanism_audit_20261113/OBSERVED_POOL_AUDIT_r2.json`。

16/16 坐标核对完成；398 个已编译计划中，277 个曾被评分或执行 KEEP_E0，121 个未观察。保存的 128 个请求均没有 Local packet。旧模式中，random 的 181 个候选里有 90 个 control 来源；Thompson 的 178 个候选里有 91 个 control 来源。

8 维特征中存在常量和线性相关维度，观察设计秩为 3–5，每坐标仅 3–8 个配对更新。这限制了原 selector 实验对学习能力的检验力度，但不能单凭这些相关性断言失败原因或保证新模式有效。未观察候选的最佳分数未知；已观察子集最佳值只能是完整池最优值的下界，不能称 full-pool oracle。

## 验收和下一步

当前相关测试共 163 项，分批验证通过：综合回归 148 项通过，随后新增/加强契约验证后，18 项生成/执行身份测试、12 项回放证据链测试通过（这些批次含重复覆盖）。这不是整个仓库的全量 pytest。覆盖数值归一化、尺度拟合、角色隔离、报告不影响拟合/选择、所有预测器先冻结再 reporting、候选池身份、失败保留、control 排除、旧模式兼容和真实请求 Local 输入。全部使用合成 correctness fixtures 或已有 JSON，不提供性能证据。

解释器：`D:/01/666/.venvs/llm_srbench_metadata_py312/Scripts/python.exe`。
最终回放 JUnit：`D:/01/666/outputs/selector_mechanism_audit_20261113/selector_pool_replay_correctness_r2.xml`。
生成/执行身份 JUnit：`D:/01/666/outputs/selector_mechanism_audit_20261113/GENERATION_CONTRACT_TESTS.xml`。

下一阶段可以分别运行四臂校准诊断和冻结池 primary-only 诊断；应分别登记，不能同时改变生成器和选择器后把全部变化归因给某一个模块。新效果尚未测量，本轮不宣称已经解决 Bayesian Bank 或 selector 的性能问题。

## 方法参考及采用边界

- [Evaluating and Calibrating Uncertainty Prediction in Regression Tasks](https://arxiv.org/abs/1905.11659)：支持将预测尺度校准作为独立问题；并不保证当前数据上有收益。
- [NETCAL VarianceScaling 源码](https://github.com/EFS-OpenSource/calibration-framework/blob/main/netcal/regression/VarianceScaling.py)：参考 Gaussian 尺度校准接口；Student-t 必须使用其自身 likelihood。
- [Using Stacking to Average Bayesian Predictive Distributions](https://arxiv.org/abs/1704.02030)：stacking 优化预测组合，不等于 Bayesian model evidence 权重；本轮不是该文的 OOF 实现。
- [EGG-SR rewrite rules](https://github.com/jiangnanhugo/egg-sr/blob/c9f8dce9f965464aecb1535ca097ea8a205f8ab0/src/equality_graph/equality_graph/rules.py)：领域条件必须先验证，不能把无条件对数重写直接引入当前安全表达式系统。本轮未引入 e-graph 或新结构搜索器。

这些参考用于选择可检验的实现修正，不构成本文创新性或系统有效性的证明。
