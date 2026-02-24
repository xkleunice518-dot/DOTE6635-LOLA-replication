# LOLA 论文复现代码包（自写实现）

本代码包用于复现论文 **Ye, Z., Yoganarasimhan, H., & Zheng, Y. (2025). _LOLA: LLM-assisted online learning algorithm for content experiments_. Marketing Science.** 的核心实验：  
- 纯在线学习（UCB）  
- Explore & Commit（E&C，行业常用 A/B test 方案）  
- 纯“LLM 预测后全量投放”（Pure LLM / Greedy）  
- **LOLA / LLM-2UCBs**（将 LLM 预测视作 *pseudo-sample* 并用 2-UCBs 规则融合）

> 注意：你们课程要求“可以阅读作者代码，但必须自己写代码”。本仓库为**从论文描述重新实现**的版本，不依赖作者仓库代码。

---

## 1. 环境安装（推荐 Python 3.10+）

在仓库根目录执行：

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows (PowerShell)
# .venv\Scripts\Activate.ps1

pip install -U pip
pip install -r requirements.txt
pip install -e .
```

---

## 2. 快速跑通（不用真实数据）

我提供了一个小型 **synthetic** 示例数据：`data/sample/sample_headlines.csv`  
你可以直接跑完整流程，确认代码/依赖没问题：

```bash
python scripts/03_run_regret_simulation.py \
  --data_csv data/sample/sample_headlines.csv \
  --out_dir outputs/sample_run
```

运行完成后会在 `outputs/sample_run/` 生成：
- `results_by_tau.csv`（不同 τ 下各算法平均 clicks/period）
- `pairwise_tests.csv`（算法两两对比的提升比例与 t-test p-value）
- `figure_avg_clicks_per_period.png`（复现论文 Figure 5 风格）

---

## 3. 用 Upworthy 数据做“正式复现”

论文使用 Upworthy Research Archive（headline A/B tests）。数据在 OSF：`osf.io/jd64p/`。

### 3.1 下载数据（两种方式）

**方式A：手动下载（最稳）**  
从 Upworthy Archive / OSF 下载以下 CSV（文件名以 OSF 为准）并放到 `data/raw/`：
- `upworthy-archive-exploratory-packages-03.12.2020.csv`
- `upworthy-archive-confirmatory-packages-03.12.2020.csv`
- `upworthy-archive-holdout-packages-03.12.2020.csv`

**方式B：Kaggle 预处理包（作者也提供）**  
作者在 Kaggle 发布了预处理数据（需要 Kaggle 账号/Token）。你也可以先下载到本地，再解压放到 `data/processed/`。

### 3.2 数据清洗与切分（70/10/20：train/tune/test）

如果你下载的是 OSF 原始 CSV：

```bash
python scripts/01_prepare_data.py \
  --raw_dir data/raw \
  --out_dir data/processed \
  --drop_problem_tests 1
```

输出：
- `data/processed/headlines_all.csv`
- `data/processed/split_train_test_ids.csv`
- `data/processed/split_tune_test_ids.csv`
- `data/processed/split_test_test_ids.csv`

> `--drop_problem_tests 1` 会剔除 Upworthy 官方标记可能存在随机化问题（problem=1）的测试。

### 3.3 训练 CTR 预测模型（替代“LLM 第一阶段”）

论文第一阶段使用 LoRA fine-tune 的 Llama-3-8B 预测 CTR。为了让同学们在 CPU/普通电脑也能复现，本仓库默认提供 **TF-IDF + Ridge 回归** 作为可运行的“开源替代预测器”。

训练：

```bash
python scripts/02_train_ctr_predictor.py \
  --data_csv data/processed/headlines_all.csv \
  --train_ids data/processed/split_train_test_ids.csv \
  --tune_ids data/processed/split_tune_test_ids.csv \
  --model_out outputs/ctr_predictor_tfidf_ridge.joblib
```

> 你也可以把它替换成别的 CTR predictor（例如 sentence-transformers embedding、OpenAI embedding、或自己做 LoRA fine-tune）。接口在 `src/lola/predictors/`。

### 3.4 跑 LOLA / UCB / E&C / Pure LLM 的线上模拟

```bash
python scripts/03_run_regret_simulation.py \
  --data_csv data/processed/headlines_all.csv \
  --test_ids data/processed/split_test_test_ids.csv \
  --predictor_joblib outputs/ctr_predictor_tfidf_ridge.joblib \
  --out_dir outputs/upworthy_run \
  --taus 50 100 200 400 600 800 1000 \
  --alpha 0.08 \
  --n_aux 1000 \
  --ec_explore_prop 0.2 \
  --seed 123
```

---

## 4. 结果如何对齐论文？

论文的关键设置（可在论文中找到）：
- 时间跨度（horizon）：对每个 test，`T = τ × K`，其中 `K` 是 headline 数量，`τ ∈ {50,100,200,400,600,800,1000}`
- UCB/LOLA 的置信参数：`α` 从 `{0.02,0.04,...,0.10}` 调参，论文选 `α=0.08`
- LOLA 的 pseudo-sample：`n_aux ∈ {600,800,1000,1200,1400}` 调参，论文选 `n_aux=1000`
- E&C 的 explore 比例：从 `{0.1,0.2,0.3,0.4,0.5}` 调参，论文选 `0.2`

本仓库默认参数就是论文最优参数（见上面的命令行示例）。

---

## 5. 你提交到 Blackboard 的“复现包”建议结构

你们课程截图要求提交：
1) code  
2) slides  
3) replication report  
4) data  

建议把本仓库作为 code 部分，再补充：
- `reports/replication_report_template.md`：按模板写你们做了什么、和原文差异  
- `slides/outline.md`：按提纲做 PPT  
- `data/`：放上你们能提交的数据（若数据太大，至少附下载说明 + 你们的预处理输出/子集）

---

## 6. 许可与引用

Upworthy Archive 页面说明该数据与文档在 CC BY 4.0 许可下发布；使用时请引用 Matias et al. (2021) 以及 LOLA 论文。

