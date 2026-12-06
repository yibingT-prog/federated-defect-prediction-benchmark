# FedDP高斯扩展实验结果

**独立隐私—效用研究；不是FedDP同构主比较结果。** 2026-11-24完成，2026-12-06发布。正式矩阵：六条件×23目标×10种子＝1,380模型，各50轮。历史原生同构基线仍位于`results/feddp-homogeneous-20261116`。

## 主要结果

以下均为先在目标内平均十种子、再对23目标等权的结果：

- none：AUC **0.7703**，MCC **0.3056**，Recall **0.5267**，G-mean **0.6065**。
- clip_only：AUC **0.7703**，MCC **0.3057**，Recall **0.5262**，G-mean **0.6065**。
- σ=0.1：AUC **0.7679**，MCC **0.2983**，Recall **0.5330**，G-mean **0.6063**。
- σ=0.25：AUC **0.7516**，MCC **0.2778**，Recall **0.5077**，G-mean **0.5833**。
- σ=0.5：AUC **0.7059**，MCC **0.2263**，Recall **0.4717**，G-mean **0.5370**。
- σ=1.0：AUC **0.6475**，MCC **0.1693**，Recall **0.4715**，G-mean **0.5060**。

较大噪声下AUC与MCC下降；σ=0.1的Recall略升不代表所有指标改善。none→clip_only变化很小，应分别比较裁剪和加噪。这里只作描述性分析，不宣称显著性或正式隐私预算。与30目标方法的均值不可直接作同资源排名。

## 文件说明

- [method_summary.csv](method_summary.csv)：七指标均值、项目间标准差、有效目标数及相对none/clip_only差值；标准差不是置信区间。
- [combined_run_metrics.csv](combined_run_metrics.csv)：1,380条主口径指标，显式区分privacy_condition和实验类型。
- [target_summary.csv](target_summary.csv)、[family_summary.csv](family_summary.csv)：逐目标和家族均值。
- [perturbation_diagnostics_summary.csv](perturbation_diagnostics_summary.csv)：更新裁剪数量及噪声范数摘要。
- `conditions/<condition>/runs/<target>/<seed>/`：原始metrics、最终预测、源验证预测、最后10轮预测与指标、数据行号审计和进度。原JSON/CSV字节未改写。
- `round_diagnostics.json`：从本地完整history提取的50轮摘要，是发布阶段派生产物，不是原始history替代品。
- `conditions/<condition>/verification.json`及`model_verification_runs.json`：历史指标/模型验收，六条件各230通过。
- [pilot_gate.json](pilot_gate.json)：历史12试运行、基线等价和恢复等价记录；12次试运行不计入1,380正式运行。
- [local_artifact_manifest.json](local_artifact_manifest.json)：未上传的正式模型、完整history和日志的校验值。相对路径以本地完整运行包为根；没有虚构公开下载链接。
- [publication_manifest.json](publication_manifest.json)：本次发布文件校验值。

## 复核与复现范围

从仓库根目录运行`python scripts/verify_feddp_gaussian_publication.py`可重算公开预测及汇总。原始CSV和模型二进制未重新分发，数据按固定上游压缩包恢复。公开预测/标签/行号是既有公开基准的研究产出，不构成私有数据发布机制的安全示范。

完整配置、公共数据权限、启动命令、停止恢复及隐私边界见[实验说明](../../experiments/privacy/feddp-gaussian-extension-20261124/PUBLICATION.md)。尤其注意：公共蒸馏仍在使用；教师logits来自同一个扰动后的客户端模型；LHA辅助信息未完整保护；公开确定性随机种子不能提供对知情攻击者的正式DP保证。
