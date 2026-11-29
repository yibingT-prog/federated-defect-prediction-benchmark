# 队员三进度

分支 codex/member03-variants，基于 eb6e5e33。新训练器与两个变体已实现。
实际环境 Python 3.12、torch 2.5.1、CPU；实际依赖见 smoke 各次 environment.txt。

4 项机制测试通过；三种方法各完成 2 轮真实数据试跑并生成预测与指标。见 development_checks.json 和 smoke/。
这些试跑使用未提交的开发代码，provenance 的代码指纹记录实际代码；Git SHA 为开发基线，不能作为已提交正式实验的证据。

正式完成数 0/15。仍待：全组公共代码冻结、完整方法 50 轮等价重放与课程核验器接入，然后完成 15 次 50 轮正式训练。
运行接口和方法定义见 docs/course/variants.md。本地完整试跑模型与检查点在 outputs/course/smoke/，不属于正式交付。
