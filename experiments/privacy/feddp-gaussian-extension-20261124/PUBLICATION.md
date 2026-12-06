# FedDP 高斯扩展：独立隐私—效用权衡实验

实验标识 `feddp-gaussian-extension-20261124`，类型 `privacy_utility_tradeoff_extension`。本批是 **FedDP完整机制重实现＋新增客户端更新高斯扰动**，不是原论文自带的差分隐私版本，也不属于同构方法主排名。

2026-11-24完成，2026-12-06整理发布。23目标×10种子×6条件＝**1,380次正式运行**，各50轮；12次完整轮次试运行另计。历史验收包含指标复算、全部最终模型重载、两个目标的无扰动基线等价检查及一个目标的中断恢复检查。

代码和原协议按实际执行字节保存，源快照见 [provenance/source_snapshot.json](provenance/source_snapshot.json)。发布提交为训练后的归档，不冒充训练时提交。原始数据、检查点和完整history不进Git；公开预测、指标、逐轮摘要和完整本地产物校验值见 [结果目录](../../../results/feddp-gaussian-extension-20261124/README.md)。

## 数据和训练设置

- 数据使用同构基线冻结版本，五家族中四家族可运行：PROMISE 11目标、SOFTLAB/AEEEM/NASA各4目标。camel-1.6、ar1、ML、PC4分别作为独立公共项目，仅用特征蒸馏，不用公共标签。ReLink预留公共项目和目标后不足两个私人客户端，因此不适用。
- 家族内留一项目测试，目标全量测试；源端约80/20训练/验证。冻结划分和模型种子0～9不变。保留客户端内重复分组和源—目标相同特征排除，不新增跨源客户端全局重复分组。
- 源训练、公共项目及目标无标签特征分别进行MinMax。源验证只复用源训练尺度。
- 双logit线性模型；50轮、本地10 epoch、batch 64、AdamW客户端lr=0.001，weight_decay=0.01。只在私人训练部分随机过采样至类别平衡，按过采样后的样本数聚合。
- 保留LHA余弦相关权重和知识蒸馏；每轮无放回抽取min(700,公共样本数)，服务器蒸馏10 epoch、AdamW lr=0.0001、温度5。保留既有plateau调度器。
- 每个客户端本地训练结束后，整体裁剪权重和偏置的参数增量，再加逐坐标高斯噪声。**同一个扰动后的客户端模型同时用于参数聚合和公共样本教师logits**，不保留一条未加噪的教师模型旁路。
- 条件为none（不裁剪不加噪）、clip_only（C=1、σ=0）、σ=0.1/0.25/0.5/1.0（C=1）。

主结果取第50轮，以源客户端宏平均MCC选择0.05～0.95、步长0.025的阈值，平局依次取较高Recall、较低阈值。固定0.5和最后10轮固定阈值均值单独保存。各目标先平均十种子，再对项目等权。分类覆盖23目标；工作量指标仅9个有效LOC目标，其他记N/A。

## 隐私解释边界

σ是噪声乘子，不是ε；没有完成端到端隐私会计或攻击评估。LHA权重、聚合计数和其他辅助统计未受到完整保护。

噪声生成器按SHA-256(target, seed, round, client)生成可复现种子，不依赖σ，因而非零条件使用配对标准噪声。**这些键可从实验配置重建，随机性不是对攻击者保密的随机性；本次是公开基准上的扰动效用实验，不能作为现实私人数据部署的DP保证。**若部署需另行设计保密随机性和完整通信保护，不能悄悄修改这批历史结果。

## 安装、恢复数据、运行

从仓库根目录执行，建议独立Python 3.12 CPU环境。沿用已有FedDP的PyTorch 2.5.1 CPU版本作为复现起点；本发布包未附本次服务器独立的完整环境快照，不把基线环境记录冒充本次实录。已执行代码中requirements.txt原样保留，它不包含torch，需要单独安装。

```bash
python3.12 -m venv .venv-feddp-gaussian
source .venv-feddp-gaussian/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/privacy/feddp-gaussian-extension-20261124/conditions/none/requirements.txt
python scripts/prepare_feddp_gaussian_data.py --download
python experiments/privacy/feddp-gaussian-extension-20261124/test_privacy.py
python -u experiments/privacy/feddp-gaussian-extension-20261124/run_study.py
```

有原Dataset.zip时使用`--archive /path/to/Dataset.zip`替换`--download`。先校验30个CSV哈希，再写入reference及六条件。新运行产出写入实验目录，results中的历史成果不受影响。

控制器先执行预检查、ar5/CM1两目标×六条件×完整50轮试运行、none与reference等价检查、sigma_0p1/ar5恢复检查，之后按条件依次启动两个并行正式任务。控制器没有`--workers`或`--pilot-only`选项；单条件可直接执行对应目录的`schedule.py --workers 2`，但不应绕过首次试运行验收。参考代码中的未执行ECFML分支为继承代码，不构成本批额外方法。

查看`study_status.json`及各条件的`status.json`。单条件STOP标记只让调度器停止提交新任务并等待已开始任务完成；控制器可能继续后续动作，不能把STOP视为整个矩阵暂停。暂停完整实验需先管理控制器及其子进程，避免写入时强制终止。不要并行启动多个控制器或在进程存活时删除锁。正式训练按轮保存检查点，可在确认旧进程退出、清理遗留锁后用相同环境和命令恢复；不要修改参与指纹的源码、配置和数据。

## 验证公开结果

```bash
python scripts/verify_feddp_gaussian_publication.py
```

该脚本无需原始数据和torch，依赖numpy、pandas、scikit-learn，建议使用已安装实验依赖的环境。检查发布哈希、任务矩阵、源验证阈值、最终与最后10轮预测指标、冻结行号、工作量指标、轮级摘要及宏平均。

历史完整模型重载验收保留在各条件`model_verification_runs.json`。上述公开核验不会重新加载未发布的模型，也不把历史验收冒充2026-12-06重做。完整日志、history和模型仍在本地归档，其相对路径、大小与SHA-256见结果目录的`local_artifact_manifest.json`。

## 方法来源

基于[已发布FedDP同构重实现](../../homogeneous/feddp-resource-20261116/PUBLICATION.md)，保留作者代码所体现的LR、本地知识增强、聚合和蒸馏。原论文及作者链接沿用仓库THIRD_PARTY_NOTICES；新增高斯机制由本研究添加，不标为作者原始FedDP。
