# Replication Report Template — LOLA (Ye, Yoganarasimhan & Zheng)

> 把本模板改成你们组的最终报告。建议 4-8 页（不含附录）。

## 1. Paper information
- Paper: Ye, Z., Yoganarasimhan, H., & Zheng, Y. (2025). *LOLA: LLM-assisted online learning algorithm for content experiments*. Marketing Science.
- Data: Upworthy Research Archive (Matias et al., 2021)

## 2. What we attempted to replicate
- 复现的主结论/图表（例：Figure 5 / Table 7：不同 τ 下 LOLA vs baselines 的平均 clicks/period）
- 复现的算法：UCB, Explore&Commit, Pure LLM, UCB with LLM priors, LOLA (LLM-2UCBs)

## 3. Data & preprocessing
- 数据来源（OSF/Kaggle）
- 用到的文件
- 清洗规则（去掉 impressions=0、去掉 problem tests 等）
- 切分规则（70/10/20 以 test_id 为单位）

## 4. CTR predictor (LLM 第一阶段) 的实现
- 原文：LoRA fine-tune Llama-3-8B (MSE loss)
- 我们实现：TF-IDF+Ridge（或你们自己的模型）
- 训练配置、评估指标（MSE、best-arm accuracy）
- 与原文差异与可能影响

## 5. Online learning simulation
- horizon 设定：T = τ × K，τ ∈ {50,100,200,400,600,800,1000}
- 超参数：α, n_aux, explore_prop（调参方式、最终取值）
- 结果度量：平均 clicks/period = total_clicks / τ
- 随机种子与重复次数

## 6. Results
- 主要图表（Figure 5 风格）
- Table 7 风格两两对比（提升比例 & paired t-test p-value）
- 讨论：在哪些 τ 下 LOLA 优势最大？为什么？

## 7. Reproducibility checklist
- [ ] 环境（Python 版本、依赖）
- [ ] 数据如何获取
- [ ] 一键复现命令（从数据到图）

## Appendix
- 额外实验（删掉 problem tests vs 不删；改变 n_aux；不同 predictor）
