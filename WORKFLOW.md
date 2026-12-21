# 长程智能体论文复现与风险恢复实验工作流

本文件同时作为独立研究模板和代码仓库操作手册。独立使用时替换基准、模型和实验预算。项目示例对应代码包根目录。命令面向 Windows PowerShell，推荐 PowerShell 7 与 Python 3.12。

## 1　把问题写成可审计的协议

1. 记录论文、表号、上游代码提交、模型、基准划分、指标定义、分母。原论文以 GPT-4.1 为主，本项目教师日志为 gpt-6.1-terra，二者分表。
2. 明确唯一的主要结局。这里采用 AppWorld 终局成功率。峰值、总输入、步数、补回量是不同的次要指标。一次任务会发出多次模型请求。
3. 先用构造例子检查算法是否按预期触发，再用真实任务检验性能。探索性代码见 exploratory，正式结论只取 results。
4. 列明潜在混杂因素。任务复杂度、底座模型采样、检索协议、候选排序和实际恢复开销都可能改变结果。

## 2　只检查已有结果

在仓库根目录执行 `python -X utf8 verify_results.py`。该入口不会联网。analysis/verify.py 从数值特征重拟合逻辑回归并进行分族验证，analysis/paired.py 用相同任务编号核对首批与扩测。后两者需要 analysis/requirements.txt。原运行的数值快照与下述新运行目录分离。

|指标|复核入口|常见误读|
|---|---|---|
|OfficeBench 成绩|results/tasks.csv 中四组 ID 的交集|将 19 条缺失轨迹误写成 19 道不同题|
|真正的失败预警|analysis/features.csv|把 143 个事件当作独立任务|
|控制器收益|analysis/paired168.csv 与 actions168.csv|将所有结果翻转归因于恢复|
|删特征与随机组|results/paired.csv|把预算上限相同写成实际恢复量相同|
|蒸馏与生成|results/distill 和 hut_paired.json|把词元 F1 当作任务成功率|

## 3　准备从头运行的环境

只在需要重新生成轨迹时执行。上游代码和数据按各自条款下载。先检查模型访问、磁盘、依赖和运行费用。建议以隔离环境运行工具智能体，不挂载与实验无关的本地文件。生成的任务代码和外部文本均按不受信任内容处理。

```powershell
Set-Location engine
.\Run-ACON.ps1 -Mode Setup
.\Run-ACON.ps1 -Mode Weights
.\Run-ACON.ps1 -Mode WikiSetup
.\Run-ACON.ps1 -Mode Doctor
.\Run-ACON.ps1 -Mode Plan -Stage RiskFull -Bench All
```

Setup 从固定 Git 提交拉取并校验上游文件，安装 AppWorld。Weights 下载检索与 LLMLingua 模型。WikiSetup 需要 Java 运行环境和 Wiki-18 语料空间，脚本预检最低 26 GB，另留模型和轨迹空间。若环境无法从依赖仓库安装，先核对 requirements-win.lock 与当前平台。Plan 只列测试规模，训练指南的多轮重跑另计。

## 4　按顺序执行实验

以下 Live 命令会实际使用模型额度。先确认本机有权限、模型可用，按需要调整每次启动的 MaxCalls。它是单次请求数上限，不是金额或套餐百分比。pro2 在包中仅为本地配置标签和运行 ID，不含账号。首次登录按程序的浏览器提示完成，不向其他人提供登录信息。若服务端不支持该账号、协议或模型，保留离线核算，重跑须另配获授权的模型接口且记录偏离。不要对同一目录并行启动第二套主进程。

```powershell
.\Run-ACON.ps1 -Mode Check -Profile pro2
$run = @{Mode='Live';Profile='pro2';RunId='pro2';Workers=2;MaxCalls=500;SpendPlan=$true}
$py = '.\.venv\Scripts\python.exe'
$env:ACON_PREPARE_ONLY='1'
try {
    .\Run-ACON.ps1 @run -Stage PlanB -Bench All
} finally {
    Remove-Item Env:ACON_PREPARE_ONLY -ErrorAction SilentlyContinue
}
.\Run-ACON.ps1 @run -Stage Collect -Bench AppWorld -Arm h-ut -TrainCount 0
& $py -X utf8 risk_v2.py
if ($LASTEXITCODE) { throw '检查训练轨迹与冻结策略' }
.\Run-ACON.ps1 @run -Stage RiskFull -Bench All
& $py -X utf8 risk_ablation.py
if ($LASTEXITCODE) { throw '检查策略重拟合' }
.\Run-ACON.ps1 @run -Stage RiskAblate -Bench AppWorld
& $py -X utf8 ablation_report.py
.\Run-ACON.ps1 -Mode Summary -RunId pro2
```

逐阶段执行，遇到上限或错误时先停止后续命令。确认剩余额度并处理故障后，用同一配置重跑未完成阶段。每次重启都会产生新的请求预算，应自行累计控制。已完成结果由 result.json 与参数指纹复用。测试指南与模型不一致时应另建完全独立副本，不能强行覆盖。

仓库版增加 ACON_PREPARE_ONLY 交接开关。它让 PlanB 在 AppWorld 主组、探索训练和阈值组完成后退出，跳过已废弃的第一版在线分支。RiskFull 可先补齐首批 30 题，冻结后接续其余 138 题，再完成固定规则及另外两个基准。历史运行先试跑后扩测，控制器与比较口径相同。新运行的试跑名单可能因模型生成变化而不同。仅当训练结果确实含可用对照时才能学习指南。无对照样本时应报告缺失，不沿用其他模型的胜出指南。

## 5　复用个人创新实验

- 先用风险特征区分“可能失败”和“需要恢复”。检查每一步只能读取前缀。终局失败用作监督标签，按题等权。报告任务数、事件数、任务族数和正类数。
- 训练集第 75 百分位作阈值，随机组概率取训练集真实触发比例。删特征时重训分类器。保持压缩器、候选过滤、上下文阈值和每题四单位硬预算不变。不同实验本身允许产生不同轨迹。
- 执行一次 ablation_report.py 可核验预算和恢复日志。加 --watch 会轮询本机文件并在完成时导出配对表。模板中的 168 题及分组规模与该项目绑定，迁移到其他数据集需要调整这些断言。
- 原始试验复用文件前检查哈希。训练集中只有 7 道失败，模型变化可能造成单类训练折，此时应报告模型不可估并重新设计训练采样。

## 6　训练压缩器

在三基准指南及训练轨迹齐备后执行以下命令。检查 prepare_distillation.py 输出的分组及 train 标识。收集不足时用 Collect 针对缺失的训练组补录，OfficeBench 与 8QA 始终使用共同有效清单。

```powershell
& $py -X utf8 prepare_distillation.py
& $py -X utf8 build_kaggle_notebook.py
$env:KAGGLE_USERNAME='替换为自己的Kaggle用户名'
& $py -X utf8 stage_kaggle.py
& $py -X utf8 stage_batch.py
& $py -X utf8 stage_eval.py
```

这些命令只准备本机文件。先审查 kaggle-transfer/pro2 下 private-job/data 与 batch5/data 内的脱敏训练包，分别附加给同级 kernel 目录的私有 Notebook。仅在数据许可和明确授权范围内上传，不发布原始轨迹。另一个办法是导入通用 ACON_Kaggle_T4.ipynb，每次挂载单包，试跑通过后改为正式训练。批量版与单包版二选一，以免重复消耗算力。

确认 GPU 已分配。检查 CUDA 设备、首步参数更新、训练结束状态和每一组指标。正式首组完成后，将其输出和原脱敏输入挂载给 hut-eval 的私有评测。回收时保留每组目录结构，把结果放在 kaggle-transfer/pro2/return 下，运行 `.\Run-ACON.ps1 -Mode Results -RunId pro2`。使用可选 watch 系列脚本时，另行准备已授权的 Kaggle CLI 环境，核对私有项目名、数据文件名和实际版本。指标须通过指纹、任务划分、训练步数及文件完整性检查。

本次只训练了六组压缩器。单独导出的智能体训练样本不计为已训练模型。生成评测所用 24 条数据是首组验证集，未独立留作最终任务测试。省略模型权重时仍可核验数值，不能直接加载本次适配器。

## 7　从数据到报告

1. 按唯一任务 ID 连接各组，保留原始分母，列出接口异常和未评分。报告正式完成量时扣除复用的基线与试跑记录。
2. 区分不同来源的 Token。按相同题组计算均值差、中位数、极端案例，并与任务成功率并列。
3. 用独赢计数运行双侧精确 McNemar 检验。任务族重抽样中每次保留同族全部题。对试跑、单次采样和多重比较作限制说明。
4. 先写反例，再写结论。列出没有实际干预却翻转的任务，避免用相关性替代因果。结论应能被表格、原始指标或代码复核。
5. 归档源码和数值，不提交 .registration、虚拟环境、凭证、模型、逐字提示、原始响应、私有数据包和用户截图。使用仓库根的 verify_results.py 在解压后的干净副本重跑一次。
