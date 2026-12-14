# SMS Spam Detection Under Character Obfuscation 实验代码

[English documentation](README.md)

本项目比较词级和字符级 TF-IDF 在短信垃圾分类中的表现，并评估加入扰动样本后，模型对字符替换、插入空格和交换字母的敏感度。期中基线只在验证集上评估。第 9 节介绍如何开展人工检查、运行最终实验及导出图表。

## 1. 最快运行方式

在项目根目录打开 PowerShell，安装依赖并运行基线。

```powershell
python -m pip install -r requirements.txt
python run_experiments.py midsemester --download
```

推荐 Python 3.11 或以上。只需要 CPU，无 GPU、API key、深度学习模型或额外语料。`requirements.txt` 给出兼容版本范围，`requirements-tested.txt` 记录本次实际验证版本；每次运行的 `run_manifest.json` 还记录 Python、包版本、代码 SHA-256、参数及随机种子。

也可以运行 `run_midsemester.ps1`。若系统不允许执行 PowerShell 脚本，直接使用上面的 Python 命令即可，无须修改系统执行策略。

如需隔离安装，可在本目录使用虚拟环境，不需要激活脚本：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_experiments.py midsemester --download
```

## 2. 数据从哪里下载

唯一需要的实验数据是 [UCI SMS Spam Collection 官方数据页](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)。点击 **Download** 即可；也可使用[官方 ZIP 直链](https://archive.ics.uci.edu/static/public/228/sms%2Bspam%2Bcollection.zip)。

下载后，原始数据和官方说明保存在以下位置。

```text
data/raw/SMSSpamCollection
data/raw/readme
data/raw/sms_spam_collection.zip
data/raw/download_manifest.json
```

如果自动下载在你的网络上失败，下载 ZIP 并解压，将 **没有扩展名的 `SMSSpamCollection` 文件**放进 `data/raw/`，再运行期中命令。也可将整个 ZIP 重命名为 `sms_spam_collection.zip` 放进 `data/raw/`，让 `download` 命令提取。不要将它保存成网页，也不需要转成 Excel 或另找 Kaggle 版本。

单独下载或单独准备数据：

```powershell
python run_experiments.py download
python run_experiments.py prepare
```

数据引用：Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection. UCI Machine Learning Repository. DOI: [10.24432/C5CC84](https://doi.org/10.24432/C5CC84)。官方 `readme` 随下载保留；网页的许可与引用信息以 UCI 页面为准。

## 3. 期中基线输出

默认结果全部在 `results/midsemester/`：

- `table1_data_partitions.csv`：Table 1 的 train/validation/test 数量、spam/ham 数量和组数。test 这一行仅表示保留数据的规模。
- `table2_baseline_settings.csv`：Table 2 的预处理、TF-IDF、逻辑回归、决策阈值和种子；可直接填写方法部分。
- `table3_validation_results_percent.csv`：Table 3 的验证集样本数、spam precision、recall、F1 和 ham FPR。指标已转成 **百分数**。
- `report_fill_in.txt`：本次实际数值、变化的百分点、具体原文/扰动文本及概率，说明如何填写草稿。
- `report_values.json`：同样信息的机器可读版本。
- `perturbation_statistics.csv`：实际变化的短信数、比例、eligible words 总数、被编辑单词数及实际编辑率；分别报告全部、ham、spam。
- `validation_predictions.csv`：每条短信每种条件的真实标签、概率、预测标签、是否正确、编辑数量及 source ID。
- `paired_validation_predictions.csv`：原文与扰动版本并排，便于追踪预测变化。
- `illustrative_cases.csv` / `.json`：按规则选出的错误或变化案例。它们用于说明现象，不能替代全验证集指标。
- `error_slices.csv`：短短信、含推广词的 ham、可编辑词很少的短信等描述性分析。各组可能重叠。
- `changed_source_comparison.csv`：只针对实际发生编辑的同一批短信，比较原文和扰动版本；这是补充分析，主表仍保留没有发生变化的短信。
- `data_length_statistics.csv`：字符长度及空白分词长度的 median、95th percentile 和 max；这里的空白分词不是模型 tokenization。
- `figures/baseline_validation_metrics.png` / `.svg`：验证指标图。
- `figures/baseline_confusion_matrices.png` / `.svg`：两个条件的混淆矩阵，横轴预测标签、纵轴真实标签。
- `run_manifest.json`：本次运行配置、软件版本、代码指纹、训练耗时、词表规模等记录。
- `word_baseline.joblib`：此次训练好的词级模型。

CSV 使用带 BOM 的 UTF-8，在 Windows Excel 中可以打开。除名称含 `_percent` 的表外，precision/recall/F1/FPR 都在 **0–1** 区间；`*_pp` 表示百分点。概率不是百分数。零预测阳性时 precision/F1 按 0 处理；没有 ham 的子集中 FPR 留空，因为该分母不存在。

**草稿中的人工检查项需要你填写。** `manual_review/validation_substitution_*.csv` 每类随机抽取最多 10 条发生编辑的验证短信，共最多 20 条。逐一填写 `readable_yes_no`、`label_preserved_yes_no`、`reviewer`、`notes`，再如实写 “We inspected N development examples ...”。程序不会把未检查的样本标记为通过，重复运行也不会覆盖人工填写的内容。若发现语义被改变，在报告中说明；如需更改扰动规则，应只根据开发数据修改并重新记录实验。

## 4. 已明确实现的方法

### 数据审计与划分

1. 以 UTF-8 读取 UCI 原始文本，每行按第一个 TAB 分开标签和完整短信，保留短信中的制表符及首尾空格。
2. 完全相同的文本保留第一条，不按大小写或空格归一化后删重。如果相同文本存在冲突标签，则剔除这些文本的全部记录并记录。当前数据的实际统计在 `data/processed/data_audit.json`。
3. 分组专用文本做 NFKC、casefold 和连续空白折叠；提取二值 `char_wb` 3–5 字符片段，L2 归一化后计算余弦相似度。相似度 **>= 0.90** 的边形成连通分量；归一化后相同文本也连在一起。近重复短信保留，但整个组放在同一分区。组内不要求任意两条都达到阈值，连通关系可传递；这个阈值定义的是可复现的近重复规则，并非人工确认所有语义重复。
4. 上述表示仅用于分组，没有 IDF，不会传给分类器。预测模型的词表和 IDF 在划分后仅使用训练数据拟合。全语料分组是为了防止相似文本跨分区；它不使用任何模型验证/测试性能。
5. `test_seed=2026` 固定一个约 15% 的测试集。对剩余开发集，用种子 42–46 各自生成约占原总数据 15% 的验证集，余下约 70% 作训练集。
6. 每个阶段用 `GroupShuffleSplit` 生成 512 个候选分组划分，只按总数和各类数量相对目标比例的平方偏差选择最接近的一组，不按模型结果挑划分。每个分区必须有两类；保存后的 source/group 交叉检查必须为零。
7. 划分表、原始文件及已处理数据均保存 SHA-256。再次运行复用固定划分，配置或数据不匹配时明确报错。

近重复边记录位于 `data/processed/near_duplicate_edges.csv`；每个 seed 的所属分区在 `split_membership.csv`；不同 seed 共用同一个 `test_reserved.csv`。

### 期中基线参数

所有默认值在 `config.json`。以下参数在第一次期中评估前已固定，期中基线没有调参：

- Word TF-IDF：`ngram_range=(1,2)`、`min_df=2`、`max_df=1.0`、`max_features=None`；转换小写；默认 Unicode 正则 `(?u)\b\w\w+\b` 保留至少两个字母数字/下划线字符的 token；标点分隔 token；不删除停用词、不词干化、不截断。
- `use_idf=True`、`smooth_idf=True`、`sublinear_tf=False`、`norm='l2'`。
- Logistic Regression：`C=1.0`、L2、`solver='liblinear'`、`max_iter=2000`、`tol=1e-4`、`class_weight=None`、带截距。
- 当 `P(spam) >= 0.5` 时判为 spam。clean/edited 共用模型和阈值；不单独按扰动条件调阈值。
- 期中只用 split/model seed 42，评估扰动 seed 31415。

配置项的实现对应 [scikit-learn TF-IDF 文档](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) 和 [Logistic Regression 文档](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)。脚本兼容 sklearn 1.4–1.9 的默认 L2 接口，不调用新版已弃用的 `penalty` 参数。

### 扰动规则

扰动使用 `\b[A-Za-z]+\b` 定义纯 ASCII 字母单词。含数字的整体 token 不属于这个规则的单词；撇号等标点可以把词分成多个匹配段。这个规则与 TF-IDF 的 tokenization 不同，两者分别记录。

- **Substitution**：`a→4, e→3, i→1, o→0, s→5, t→7`，忽略字母大小写。含至少一个可替换字母的词才 eligible；每个 eligible word 独立以 0.20 概率被选中，均匀随机选其中一个可替换位置，只替换一次。
- **Space insertion**：长度至少为 4 的词 eligible，选中后在一个均匀随机内部边界插入一个空格。
- **Adjacent swap**：长度至少为 4、且有相邻字母忽略大小写后不同的词 eligible；均匀选一个可交换的相邻位置，交换一次。
- 同样规则用于 spam 和 ham，标签继承原文；无 eligible word 或未被选中的短信仍保留在评估集中。
- 每个消息的随机流由 seed、source ID、edit type 的 SHA-256 派生，排序、模型运行顺序或标签不会改变其扰动。各模型共用相同版本。
- 如果做 10%/20%/30% 扫描，同一消息同一类型的低概率编辑位置是高概率编辑位置的子集；不会为较低率重新挑选更有利的样本。

## 5. 比较两种文本表示

```powershell
python run_experiments.py compare
```

结果写到 `results/representation_comparison/`。使用同一 split、同一原始训练集、同一 LR 参数、同一阈值、同一 clean/substitution 验证集；新增 `analyzer='char'`、3–5 字符 n-gram。这里使用 `char`，不是去重使用的 `char_wb`。两个模型均不增强、不调参。

## 6. Proposal 后续完整实验

这一部分不是期中报告的前置条件。实现了 word/character × baseline/augmented 四种配置、三个编辑类型、五个训练/验证种子、验证调参、冻结测试和 paired bootstrap。

先只用开发数据选择参数并冻结：

```powershell
python run_experiments.py tune
```

默认结果在 `results/frozen_development/`。每个 seed 的四个模型使用同一个划分。

- 每个训练来源恰好增加一个副本，先对整条消息以 1/2 概率选择 substitution 或 space，再执行该类型的逐词编辑；原文与副本在 LR 损失中各占 0.5 权重。没有变化的副本仍保留。word 和 character 增强配置共用这一批副本。
- TF-IDF 的词表/IDF 在该配置的训练文本上拟合；增强配置包含原文和副本。scikit-learn 的 TF-IDF 不接收这组 sample weights，0.5 权重作用于分类器损失；每个来源的总损失权重等于 baseline。
- 验证集每个来源生成 clean、substitution、space 各一条，三条件等权。选择指标是合并这些预测后的 spam F1，不是三个 F1 的平均值。`n_validation_variant_rows` 是三倍来源数，不能把这些副本说成独立来源。
- 搜索 `C in [0.1,1,10]`，threshold 0.10–0.90、步长 0.05。平局依次选更低 FPR、更高 recall、离 0.5 更近的阈值、更高阈值、更小 C。
- 每种配置/seed 单独选择 C 和一个共用于全部条件的阈值；`compare` 阶段才是严格只改变表示的比较。
- swap 从未出现在增强或验证选择里。五个 seed 共用固定测试集；增强 seed 为对应 split seed + 10000。
- 保存全部网格分数、训练副本、验证预测、模型文件与文件哈希、冻结配置。若模型不收敛，运行报错，不默默输出未收敛结果。

可在调参时预先声明 proposal 的可选扩展：

```powershell
python run_experiments.py tune --run-name frozen_extended --low-fpr --rates 0.1 0.2 0.3
```

`--low-fpr` 在已选模型的 clean validation ham 上求经验 FPR 不超过 1% 的最低有效阈值，并处理分数并列。它只是一个验证目标，实际测试 FPR 仍须报告。可选 `--bootstrap-unit group` 按近重复组重采样，用于保留同组内的相关性；默认 `message` 对应 proposal 的 source-message bootstrap。

**只有模型、规则和参数确定后，才进行最终测试：**

```powershell
python run_experiments.py final --frozen-run frozen_development
```

若运行扩展版，把名称改成 `frozen_extended`。`final` 从冻结清单读取所有配置，并核对代码版本、包版本、模型哈希及测试集哈希，不读取当前配置来重新调参，也不在测试集上训练。运行后不要依据测试分数回头挑 C、threshold 或最好的 seed。

最终结果位于对应 run 的 `final_test/`：

- `test_metrics_by_seed.csv`：每个 seed/model/condition/operating point 的指标及混淆矩阵计数。
- `test_mean_std.csv`：五次运行的 mean 和 sample SD（ddof=1）；单种子时 SD 留空。
- `test_robustness_changes.csv` 和 `test_robustness_changes_mean_std.csv`：相对 clean 的变化及其跨 seed 汇总。
- `paired_bootstrap_contrasts.csv`：character baseline − word baseline、word augmented − word baseline、character augmented − character baseline 三个预定对照；默认 2,000 次成对重采样、95% percentile 区间。每次抽样把同一个 source 的全部条件和所有模型/seed 一起抽取，不把同一条短信的多个版本当独立样本。
- 对照的点估计是 **各 seed 指标之差的均值**，不是先平均预测概率得到 ensemble。区间条件于已冻结的模型；训练划分的变动单独用跨 seed SD 表示。
- `f1_drop` 定义为 clean F1 − edited F1；它的 candidate − reference 为负表示 candidate 的跌幅更小。其他指标的差值同样采用 candidate − reference；ham FPR 的较小值更好。
- `test_predictions.csv`、`test_errors.csv`、`test_error_slices.csv`、`test_changed_source_comparison.csv` 和 `test_perturbation_statistics.csv` 支持失败案例和编辑量检查。
- `figures/final_robustness.png` / `.svg`：最终 F1 的均值及跨 seed SD。

这些重复运行共享一个测试集，因此不是五份独立测试数据。默认按 source 重采样也不保证近重复组内独立；需要该相关性假设更宽松的结果时，应在最终评估前选择 group bootstrap。结果的范围限于历史 UCI 短信和这些随机编辑，不能直接解释为真实攻击者的效果。

## 7. 修改配置与重跑

`python run_experiments.py --help` 查看入口。全局参数要放在子命令前：

```powershell
python run_experiments.py --config config.json --workspace C:\path\to\new_experiment midsemester --download
```

`--workspace` 只改变数据/结果目录，代码和默认配置仍来自本项目。首次准备完成后不允许静默更换测试划分。如果在最终评估前决定改变去重或分区设计，使用新的 workspace，记录原因，并保留旧的运行记录；不要根据测试结果选择设计。`tune` 不覆盖已有冻结目录，用新 `--run-name` 保存新的开发实验。

同配置重跑 `midsemester` 会更新派生表格/图和运行时间记录，但保留人工核查表。相同包版本、种子、源文件与配置下，划分、扰动文本和预测结果可以复现。

## 8. 测试及源码位置

```powershell
python -m pytest -q
```

测试覆盖：原始文本保真、冲突标签、重复组不跨分区、扰动顺序独立/标签无关、编辑概率边界、指标分母、阈值并列、训练词表隔离、增强权重、bootstrap 配对、完整阶段联通、保留集哈希和人工核查内容保护。完整联通测试只在 pytest 临时目录中使用模拟短信，不会打开真实保留测试集做预测。

- `run_experiments.py`：命令行入口。
- `sms_spam/data.py`：下载、原始数据审计、去重、近重复分组、固定划分。
- `sms_spam/perturb.py`：三种编辑、训练增强、编辑统计。
- `sms_spam/model.py`：TF-IDF、LR、指标、阈值选择。
- `sms_spam/experiments.py`：期中、表示比较、调参冻结、最终测试的调度。
- `sms_spam/bootstrap.py`：配对区间。
- `sms_spam/reporting.py`：表格、图、真实案例、报告填值输出。
- `sms_spam/common.py`：文件读写、校验和、环境记录。

## 9. Final report 补充功能

### AP 指标

`compare`、验证评估、最终测试及错误切片会输出 `spam_ap`，由真实标签和未经过阈值处理的 spam 概率计算。AP 不随分类阈值变化，调参仍采用原来的 spam F1 目标和并列规则。没有正例的子集 AP 留空，不能解释为 0 分。跨 seed 汇总新增 AP mean/sample SD，稳健性表新增 AP 的百分点变化。AP 不等同于用梯形积分得到的 PR-AUC；现有配对 bootstrap 仍报告 precision、recall、F1、FPR 和 F1 drop，不包含 AP 区间。

### 人工检查

在本目录使用已经准备好的开发数据生成检查表：

```powershell
python run_experiments.py review
```

默认使用第一个配置 seed，只读取开发分区；substitution 和 space 各抽取最多 10 条发生变化的 ham 和 10 条 spam。输出位于 `results/development_review/`，包含两份 `manual_review/validation_*.csv` 和记录当前有效表单的 `review_manifest.json`。可用 `--seed 43` 选择已准备的开发划分，用 `--run-name review_seed43` 单独保存。

逐行填写 `readable_yes_no`、`label_preserved_yes_no`、`reviewer` 和必要的 `notes`。答案接受 `yes/no` 或 `是/否`。重跑不会覆盖填写内容。填写后运行：

```powershell
python run_experiments.py review --summary-only
```

汇总输出为 `review_summary.csv`、`review_details.csv`、`review_issues.csv`。两项有效判断和检查者姓名齐全才算完成；空白、非法答案、失败和通过分开计数。通过率分母是已完成检查的样本数，不是全部短信；没有完成的判断时留空。`--summary-only` 仅读取已有表单，不生成扰动或读取数据集。旧中期表单也可用 `review --run-name midsemester --summary-only` 汇总。

### 跨模型配对分析

`compare` 和 `final` 自动输出 `cross_model_counts.csv`、`cross_model_examples.csv`，比较字符基线相对词级基线，以及两种表示各自的增强收益。按 seed、source ID、条件和操作点严格对齐，统计恢复识别的 spam、新增 ham 误报、两个模型均错误、以及扰动后被修复的漏检。类别可能重叠，不应相加当作错误总数。案例按固定 source ID 顺序选取，保留两模型的概率和阈值；不同 seed 不合并成独立来源样本。

### 最终实验及报告导出

完成开发检查和代码验证后，依次运行以下阶段。`final` 是唯一执行真实保留测试集预测的阶段，应在实验协议和设置确定后运行。

```powershell
python run_experiments.py compare --run-name representation_with_ap
python run_experiments.py tune --run-name final_report --low-fpr --bootstrap-unit group
python run_experiments.py final --frozen-run final_report
```

这使用默认 20% 编辑率、五个 seed，以及可选的低误报操作点和按近重复组的配对 bootstrap。如计划评估多种编辑率，在 `tune` 时加 `--rates 0.1 0.2 0.3` 预先声明。源码、包版本和模型在冻结后受到哈希校验；先完成代码修改，再冻结。

最终评估完成后，会自动在 `results/final_report/final_test/report/` 导出：

- `table1_data_partitions.csv`：按 seed 的数据划分。
- `table2_model_settings.csv` / `table2_shared_settings.csv`：选定模型参数、阈值及共享配置。
- `table3_test_results_percent.csv`：主操作点的五项指标均值和 sample SD。
- `table4_low_fpr_results_percent.csv`：启用低误报操作点时的结果。
- `table5_robustness_changes_pp.csv` / `table6_paired_contrasts_pp.csv`：性能变化和配对差值区间。
- `cross_model_counts.csv` / `cross_model_examples.csv`：配对错误统计和案例。
- `figures/recall_fpr_*.png` / `.svg`：recall 与 ham FPR 图，误差条是跨 seed sample SD；原 F1 图仍位于上一级 `figures/`。
- `report_notes.txt` / `export_manifest.json`：单位解释、统计限制和输入/输出文件指纹。

均值列 `_mean_percent` 为百分数，SD 列 `_std_pp` 为百分点；变化和区间表已经是百分点，不要再次乘 100。单 seed 的 SD 保持为空。全部 seed 共享同一测试集；SD 不是置信区间。

调整展示后，可仅根据已有结果重新导出：

```powershell
python run_experiments.py report --frozen-run final_report
```

`report` 不加载模型、不训练、不读取原始保留测试短信，不使用当前 config 重新选择参数。它核对已保存的实验结果指纹，旧结果若缺 AP 则明确省略，不伪造补齐。旧实验结果需要用新版评估流程产生 AP，单独调整展示不能改变实验结论。

### 验证

```powershell
python -m pytest -q
```

新增测试覆盖 AP 的排序计算和阈值独立性、人工检查及内容保护、跨模型配对完整性、报告单位换算和模拟数据上的命令行流程。端到端测试在临时目录使用合成短信，不将合成指标用于项目报告。
