# 队员三：课程方法变体

基于当前仓库 eb6e5e33 的冻结 FedDP，新代码位于 experiments/course，冻结代码和历史结果不修改。

## 接口

使用 Python 3.12 / torch 2.5.1，以及冻结 requirements.txt。命令从仓库根目录运行：

```
.venv-course312/Scripts/python.exe experiments/course/train.py --method feddp_uniform_teacher --target lucene-2.4 --seed 0 --rounds 2 --out outputs/course/smoke
.venv-course312/Scripts/python.exe experiments/course/test_mechanisms.py
```

方法：feddp 保留 LHA 与蒸馏；fedavg_lr 只保留本地优化和按过采样样本数聚合；feddp_uniform_teacher 按每条公开样本 1/K 加权 logits，然后执行原温度 KL 蒸馏。所有方法保留本地 AdamW、调度器与过采样口径。FedAvg 为保持 RNG 对齐仍抽取公开索引，但不执行教师推理、LHA 或蒸馏；输出公开索引为空、蒸馏损失和教师摘要为 null。

--config-id 支持交接文档中的全部十组配置，定义在 configs.py；非 base 配置仅用于 ant-1.7 完整 feddp，每次只覆盖一个参数。--out 相对仓库根目录，路径展开为 method/target/config_id/seed/attempt。--attempt 默认为 attempt-01；--stop-after 可用于轮次边界中断检查。

续跑身份包含课程代码指纹、冻结代码及数据指纹、完整配置、方法、目标、种子和轮数；不匹配拒绝续跑。检查点保存 torch、NumPy Generator 和 Python RNG 状态。本地优化器与服务器优化器按冻结实现每轮重建。

## 正式运行前

完整方法必须先与冻结实现比较（概率 atol=1e-6, rtol=1e-5，阈值和离散预测单独比较）。机制测试覆盖相同 RNG 下单轮完整方法的精确一致性、均匀权重与 FedAvg 不调用 KL。

尚未获得组长冻结提交与组员五验收时，输出标记 pending_team_freeze，不宣称为全组正式验收通过。机制测试不能代替 ant-1.7 seed 0 的完整重放及所有拟复用任务的等价性检查。

## 个人正式任务

lucene-2.4、poi-3.0 × fedavg_lr、feddp_uniform_teacher × seed 0/1/2：12 次。
ant-1.7 × feddp × distill_epochs_5 × seed 0/1/2：3 次。
每次 50 轮，第 50 轮模型、源验证客户端宏平均 MCC 选阈值，目标标签只用于评价。

## 本地完整工作流与验收边界

member03_workflow.py 是队员三自己的检查和批处理入口，不替代组员四的全组调度器；artifacts.py 是队员三自检，不替代组员五的课程核验器。当前候选协议 ID 为 course-member03-candidate-v1；并非组长宣布的全组冻结协议。所有 50 轮任务必须来自已提交、无训练代码脏改动的版本。

```
.venv-course312/Scripts/python.exe experiments/course/member03_workflow.py --phase checks
.venv-course312/Scripts/python.exe experiments/course/member03_workflow.py --phase alignment
.venv-course312/Scripts/python.exe experiments/course/member03_workflow.py --phase assigned
```

checks 对三种方法分别比较 2 轮连续运行和 1+1 轮中断续跑，检查同一输出位置身份不匹配时拒绝执行。alignment 比较 ant-1.7 seed0 的 50 轮冻结实现、课程完整方法和已发布历史预测。预先固定概率 atol=1e-6、rtol=1e-5，并单独报告阈值及预测类别差异。仅当前冻结实现与课程实现对照通过后，assigned 执行指定 15 次 50 轮候选训练；不根据测试分数决定任务或重跑。

每个候选任务从最终模型重放验证与目标预测，校验固定行号、源验证阈值及客户端宏平均 MCC/Recall、测试指标、过采样聚合数量、公开采样和方法记录。额外指标 Precision 的零分母处理固定为 0，混淆矩阵保留 tn/fp/fn/tp。每次尝试保留 stdout/stderr、完整配置、来源及输入哈希、核验与交付清单。最终模型保存在本地并整理到个人结果目录；完整检查点保存在 outputs/course/member03。

本工作流不宣称已完成组长的 33 条历史复用审计、公共合并和全组冻结，也不宣称替代组员五验收。结果执行完成与全组正式接受分别记录；后续若公共版本改变训练行为，应按团队统一决定补跑，并保留当前尝试。

2026-11-29：冻结版对照 attempt-01 在检查点原子替换时出现 WinError 5，保留在 outputs/course/member03/alignment/frozen/ant-1.7/0/。课程版新增有界原子替换重试；不改动训练数值逻辑。修订后的检查与训练写入 outputs/course/member03-v2/，旧检查与尝试全部保留。

## 交付元数据补齐

15 次训练实际使用提交 bb08b9727c1a727ea5573da5be94ed7357bc4695。训练后交付整理仅在 config.json 中补齐原已记录于 identity/命令中的 target 和 seed；原配置另存 resolved_training_config.json，训练身份、实际代码 SHA、参数和预测不改写。核验器允许这两个已核对的 CLI 元数据补充项，并拒绝训练参数变更。后续训练器也直接把 target/seed 写入 config.json。此修订不改变优化、本地训练、聚合、教师、蒸馏或随机状态处理。

精确重放历史运行时，以 provenance.json 的实际训练提交为准；交付提交可以晚于训练提交。各次 verification.json 记录实际执行的核验器源文件 SHA。
