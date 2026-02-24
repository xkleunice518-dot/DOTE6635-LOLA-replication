# LOLA 汇报 PPT 提纲（可直接照这个做）

## 1. 背景与问题
- 内容实验（headline A/B test）为什么重要
- 纯 A/B（Explore & Commit）的问题：探索成本高、内容生命周期短
- 纯 bandit 的问题：冷启动缺信息
- 纯 LLM 的问题：预测不够准

## 2. 论文的核心贡献
- LOLA 框架：LLM CTR predictor + online learning
- 把 LLM 预测当成 pseudo-sample（n_aux 可调）
- LLM-2UCBs：用 min{U1, U2} 防止过度相信 LLM

## 3. 数据：Upworthy Research Archive
- 2013-2015，headline A/B tests
- 每个 test 多个 headline（arms），观测 impressions/clicks

## 4. 方法与复现设置
- CTR predictor（原文 vs 我们）
- 线上模拟：T = τ × K；τ 取值
- 对比算法：Pure LLM / E&C / UCB / UCB+priors / LOLA
- 关键超参数：α、n_aux、E&C explore 比例

## 5. 结果
- Figure 5 风格：平均 clicks/period vs τ
- Table 7 风格：提升比例 & t-test

## 6. 讨论
- 短 horizon：预测更重要；长 horizon：在线学习更重要
- LOLA 为什么在中等 τ 最占优
- n_aux 的经济含义：你有多信 LLM？

## 7. 我们复现的局限与改进
- predictor 与原文差异
- 数据可得性（confirmatory/holdout）
- 计算资源（LoRA fine-tune）

## 8. Takeaways
- 什么时候用 LOLA？什么时候纯 bandit 就够？
