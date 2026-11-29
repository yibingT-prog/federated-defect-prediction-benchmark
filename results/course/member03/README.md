# 队员三实验交付

分支：codex/member03-variants。训练代码提交：bb08b9727c1a727ea5573da5be94ed7357bc4695，基线 eb6e5e33。

已完成 15/15 次 50 轮候选训练：12 次方法对比、3 次调参；15 次均通过个人自检，候选训练失败数为 0。任务索引见 run_index.csv，完整任务清单见 assigned_tasks.json，最终交付核验见 delivery_check.json。
全组公共冻结提交尚未提供，结果标记为 pending_team_acceptance，不代表组长或组员五已验收。

已完成：7 项机制测试、三种方法各自连续运行与断点续跑对照、身份不符拒绝检查，以及 ant-1.7 seed0 的 50 轮完整方法对照。当前环境冻结版与课程版预测完全一致，历史预测差异在预设容差内，阈值和预测类别无差异。证据见 mechanism_and_resume_checks.json、alignment_check.json。

环境：Windows，Python 3.12，PyTorch 2.5.1，CPU；硬件见 hardware.json，实际依赖见各次 environment.txt。完整检查点保存在 outputs/course/member03-v2/assigned/，最终模型随个人结果包保留。

运行接口、三种方法定义和全部十组配置说明见 docs/course/variants.md。该训练器由队员三维护，member03_workflow.py 仅用于个人检查与批处理，artifacts.py 仅用于个人结果自检；不替代队员四调度器和队员五课程核验器。

复现命令（从仓库根目录运行）：

```
.venv-course312/Scripts/python.exe experiments/course/member03_workflow.py --phase checks
.venv-course312/Scripts/python.exe experiments/course/member03_workflow.py --phase alignment
.venv-course312/Scripts/python.exe experiments/course/member03_workflow.py --phase assigned
```

实验包含 lucene-2.4、poi-3.0 × fedavg_lr、feddp_uniform_teacher × seed 0/1/2（12 次），以及 ant-1.7 × feddp × distill_epochs_5 × seed 0/1/2（3 次）。每次使用第 50 轮模型和源验证客户端宏平均 MCC 选取阈值。没有依据目标测试分数选择参数、轮次或种子。

初版冻结对照遇到一次 Windows 检查点文件访问错误，从最近检查点续跑后完成；原日志与 failure.json 保留在 outputs/course/member03/alignment/frozen/ant-1.7/0/，initial_alignment_check.json 记录恢复及对照结论。修订版增加原子写入重试，并从新目录重新执行检查；历史冻结实现和历史结果没有被修改。

## 结果与核验

- member03_runs.csv：15 次训练的阈值、源验证和目标测试指标。
- member03_summary.csv：5 组目标/方法/配置，每组种子 0/1/2 的均值和样本标准差（ddof=1）。本成员只有一组非默认调参配置，不据此选择全组最佳配置。
- comparison/、tuning/：各次完整交付包，含 final_model.pt、完整配置、来源、逐轮记录、预测、核验、日志及文件清单。
- alignment/ 与 alignment_check.json：完整方法 50 轮对照证据；仅覆盖 ant-1.7 seed0，不替代组长对 33 条历史结果的复用审计。
- check_run_index.csv：补充短程与对照任务清单；不计入 15 次指定训练。
- failures/：冻结对照的文件访问错误与恢复记录；不涉及指定训练任务失败。
- development_checks.json 是早期开发快照；最终状态以 completion.json、delivery_check.json 和 run_index.csv 为准。

训练后只补齐 config.json 中 target/seed 元数据，原始配置保存在 resolved_training_config.json，任务身份、训练参数、预测及实际训练 SHA 不改写。config_schema_check.json 验证输出元数据修订不改变预测。后续核验器的实际文件 SHA 写入每次 verification.json。

重新核验并生成个人汇总：

```
.venv-course312/Scripts/python.exe results/course/member03/prepare_delivery.py
```

精确复现已交付训练应使用 provenance.json 中记录的训练提交 bb08b9727c1a727ea5573da5be94ed7357bc4695（提交结果前的代码版本）。本分支后续提交包含输出元数据修订和交付文件，不应把结果提交 SHA 误当成实际训练 SHA。

待团队处理：组长确认公共协议和冻结版本、审核是否接纳本候选训练；组员五使用公共课程核验器验收；组员四接入统一调度与全组调参汇总。若公共版本有影响结果的变化，应统一登记并补跑，当前尝试保留。
