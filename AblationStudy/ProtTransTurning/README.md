# ProtTransTurning 重做实验

本实验在 BindingDB_AIBind 上使用冻结的 ProtBert-BFD 和 LoRA，共训练 20 个新模型。补表 16 的原始微调日志尚未找回，论文未明确给出 LoRA 配置。汇总报告将新结果、既有主模型复算结果和刊载值分别列出。

## 文件位置

- 工作站上的项目根目录为 `/mnt/Calculations/zhaoqichang/Projects/DrugTargetInteractionPrediction/ColdstartCPI`。数据保存在 `Datasets/BindingDB_AIBind/`。
- 服务器原有的实验目录名是 ` AblationStudy`，首字符为空格。下方命令已经包含这个空格。本地代码副本位于项目的 `AblationStudy/ProtTransTurning/`。
- 工作站使用 `pytorch2_8` 环境。主干和旧主模型特征来自之前的复算目录。程序验证版本与校验值，避免把其他主干或提前截断的缓存混入训练。
- `Reference/` 存放已复算的 20 份 ColdstartCPI 预测。训练程序不读取对照分数。核对脚本按原始行号、分子 ID、蛋白 ID 和标签逐项匹配。

## 查看进度

在工作站执行以下命令。训练进程由独立的 GNU Screen 会话管理，退出登录不会中断任务。

```bash
cd '/mnt/Calculations/zhaoqichang/Projects/DrugTargetInteractionPrediction/ColdstartCPI/ AblationStudy/ProtTransTurning'
export PATH="$HOME/.conda/envs/pytorch2_8/bin:$PATH"
R=Results/loRA_20_full
screen -ls | grep ColdstartCPI_ProtTransTurning_20
cat "$R/exit_code"
tail -n 6 "$R/runner.log"
tail -n 3 "$R"/S{1,2,3,4}.log
find "$R" -name metrics.json | wc -l
```

`exit_code` 为 `running` 表示启动器已进入运行阶段，需结合进程和日志判断进度。退出码为 0 表示四个场景及最终核对全部成功。若非 0，查看对应场景的日志。每个场景按编号 0–4 顺序训练，S1–S3 为五折，S4 为五次重复留出。

## 输入和训练

[公开数据版本](https://github.com/zhaoqichang/ColdstartCPI/tree/c33181683d11f441a0c0016429430265faa2840b/Datasets/BindingDB_AIBind)沿用两份缺失特征名单，排除 11 个分子 ID 和 3 个蛋白 ID。每份划分保留 50,199 条记录，不合并重复行或序列相同的不同 ID。20 份测试文件共 190,802 条可配对记录，含跨运行重复样本。

- 按旧主模型的实际输入流程，对完整蛋白序列编码。全局表示取全部有效残基的均值，排除特殊标记及补零。局部矩阵保留前 1,000 个残基，短序列补零。配体沿用旧脚本生成的整分子 Mol2Vec 向量和前 100 行原子特征，超出部分只在局部截断。整分子的汇总方式沿用历史代码的求和规则，单原子分子也沿用原处理。
- [prepare_features.py](prepare_features.py) 只缓存冻结的第 0–23 层输出。第 24–29 层在训练时重新计算。主干原始权重全部冻结，Query、Value 各增加秩为 8 的 LoRA，alpha 为 16，dropout 为 0.05，共 196,608 个可训练参数。下游网络从头初始化，512 维、4 头、dropout 0.1。每次运行的种子为 1234 加划分编号，另按轮次固定随机性。
- Adam 的 LoRA 学习率为 5e-4，下游为 1e-4。训练使用 BF16 混合精度，验证和测试用 FP32。每次更新的有效批量为 256，先打乱训练样本，再在每个更新组内按长度排序。每个微批最多 32 条，补齐后最多 16,384 个标记。按实际样本数累积梯度，保留最后不足 256 条的更新组。
- 以验证集 AUROC 和 AUPR 之和严格提高为保存条件，连续 20 轮无改善即停止，最多 500 轮。每次恢复最佳权重后才评估对应测试集。测试集不参与选模。训练中断后，先检查日志和配置，再在同目录使用同一启动命令，已完成的运行会跳过，未完成者从最近完整轮次恢复。

## 复核结果

每次结果保存在 `$R/S1/0/` 这样的独立目录。配置见 `config.json`，每轮验证记录见 `validation.json`，最佳参数见 `best.pth`，续训状态见 `latest.pth`。加载最佳参数需同时使用相同版本的冻结主干及缓存。`predictions.csv` 保存原始索引、两端 ID、真值、概率及类别，`metrics.json` 保存测试指标。

[summarize.py](summarize.py) 独立复算 Accuracy、Precision、Recall、F1、AUROC 和 AUPR，AUPR 用梯形积分。每个场景对 5 次结果等权计算均值及总体标准差（`ddof=0`）。验证所有 20 组后自动生成 `per_run.csv`、`summary.csv`、`comparison.md`。只检查已完成五次的场景可运行以下命令，输出在 `partial/`。

```bash
python -B summarize.py --results "$R" --reference Reference --partial
```

## 重建或恢复

以下命令供独立重建用。正式任务运行时保留原缓存和结果。要求已有工作站的预训练权重、已核验分子特征、主模型预测和数据。开始前检查 0–3 号 GPU 是否可用。更换输入、脚本或配置时使用新的结果目录。

```bash
B="$HOME/ColdstartCPI_S4_gUh5ff"
export BERT_DIR="$B/prot_bert_bfd"
export RESULTS=Results/repeat_20
mkdir -p "$RESULTS"
python -B verify_data.py --data ../../Datasets/BindingDB_AIBind --reference Reference --output "$RESULTS/data_manifest.json"
# Build only when the verified full-sequence cache is absent.
if [ ! -f ../../Datasets/BindingDB_AIBind/feature/ProtTransTurning_full_h24.pt ]; then
    CUDA_VISIBLE_DEVICES=0 python -B prepare_features.py --bert "$BERT_DIR"
fi
CUDA_VISIBLE_DEVICES=0 python -B preflight.py --bert "$BERT_DIR" --reference-proteins "$B/All_models/cache/BindingDB_AIBind_protein.pkl" --results "$RESULTS"
screen -dmS ColdstartCPI_repeat_20 bash run.sh
```

[preflight.py](preflight.py) 用 S1 编号 0 的训练样本检查初始化、长短序列特征、长序列峰值显存、冻结参数、梯度和权重重载。正式训练使用全新初始化。按同一配置恢复原任务时，确认旧进程已经退出后，直接运行 `RESULTS=Results/loRA_20_full screen -dmS ColdstartCPI_ProtTransTurning_20 bash run.sh`。
