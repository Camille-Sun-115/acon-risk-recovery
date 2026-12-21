# ACON 上下文压缩与风险感知恢复

本仓库保存机器学习课程项目的可运行实现、冻结策略、逐题数值和分析脚本。项目依据 Kang 等人在 ICML 2026 发表的 [ACON](https://proceedings.mlr.press/v306/kang26b.html)。上游 [Microsoft ACON](https://github.com/microsoft/acon) 固定在 d63f9ae18959dc7215ff62899c94c5e8c56847ae。

## 先复核，再决定是否重跑

解压后在仓库根目录使用 Python 3.12。首条命令只依赖标准库，不联网、不需要账号，不会发起推理。

```powershell
python -X utf8 verify_results.py
```

最后一行应为 `PASS 4121 scored trajectories, six adapters, 24 paired generations.`。它检查已导出的指标与记录一致性，不能独立证明原始环境评分或权重内容。需要重新拟合分类器和重算分族区间时使用下列独立环境。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r analysis/requirements.txt
.\.venv\Scripts\python.exe -X utf8 analysis/verify.py
.\.venv\Scripts\python.exe -X utf8 analysis/paired.py
```

依赖文件记录实验版本。若平台缺少固定版本的安装包，可在独立环境尝试兼容的 numpy 与 scikit-learn，记录差异并核验系数与交叉验证输出，勿覆盖原快照。

## 产物索引

|位置|说明|
|---|---|
|results/tasks.csv|三基准 4,121 条正式有效记录，保留任务标识和数值，排除两组中止探索|
|results/scores.csv|原始分组汇总，包含两组未完成的第一版试验；OfficeBench 各自分母不同|
|results/paired.csv|168 题 × 四组，完整风险模型及三组消融|
|results/distill/、kaggle_scores.csv、hut_paired.json|六组训练的脱敏指标与 24 对生成结果|
|analysis/|决策特征、冻结模型、主实验三组配对结果、试跑与扩测复核|
|engine/|PowerShell 入口、模型网关、环境、双路运行、训练和消融、测试、Kaggle Notebook 与回收工具|
|exploratory/|早期合成数据机制验证。不可并入正式基准|
|WORKFLOW.md 与 skills/|重跑顺序、科研设计和配对审计技能|

## 关键结果

AppWorld 的原始 H-UT 与风险恢复均完成 157/168，双方各独赢四题。风险恢复比固定规则少补回 34.84% 的文本，平均峰值比 H-UT 高 14.18%。三项在线消融均未达到 0.05 显著性水平。六组学生的验证损失均下降，未完成学生模型端到端替换测试。

## 可复现范围和公开边界

原实验智能体和教师在运行记录中的名称为 gpt-6.1-terra。实际可用性由使用者与服务商的授权决定。重跑完整实验需要官方数据、模型、Java、磁盘和推理额度。取得不同模型时另建工作副本并记录版本，不能宣称数值完全复现。参阅 [工作流](WORKFLOW.md)。

本包按文件白名单导出，不包含账号注册状态、授权令牌、个人目录、原始对话、私有轨迹、教师文本包、上游数据集、底座模型或适配器权重。因而离线可核算指标，但训练和原始交互须重新准备外部资源。仓库不代替上游许可，公开时应按所属项目要求处理数据、模型和代码授权。未指定本项目开源许可证。上传 GitHub 前检查暂存文件，避免将运行目录或报告截图一并提交。
