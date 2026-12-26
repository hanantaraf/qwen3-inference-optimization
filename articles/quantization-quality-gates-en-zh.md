# Quantization Is Not a Checkbox: Bilingual Quality Gates for Qwen3
# 量化不是勾选项：Qwen3 双语质量门槛

**English below · 中文见下文**

Measured on Qwen3-8B with one NVIDIA A100 80GB. Raw results, scripts, and environment: [project repository](../README.md). Related upstream documentation contribution: [QwenLM/Qwen3 PR #1962](https://github.com/QwenLM/Qwen3/pull/1962).

## English

A smaller weight file and a faster decode loop do not, by themselves, establish that a quantized model is safe to deploy. The important question is narrower and more useful: **does this quantized checkpoint still perform the intended workload acceptably, under the same serving conditions?**

In this project, Qwen3-8B AWQ INT4 reduced weight memory from **15.44 to 5.91 GiB** and increased single-user decode from **86 to 173 tokens/s**. A 20-question quiz remained **20/20**. If the experiment stopped there, it would be tempting to announce “no quality loss.” The fixed-sample pseudo-perplexity result complicates that story: it moved from **1.899 to 2.388** (lower is better).

That disagreement is the lesson. A small task check can remain saturated while a broader signal changes. Neither number should be hidden, and neither should be treated as a universal model-quality score.

### 1. Freeze the evaluation before changing the model

Prepare a small, task-representative evaluation set before comparing checkpoints. Keep its inputs, expected outputs, grading logic, and version fixed. A customer-support assistant needs different cases from a code generator; a generic quiz cannot stand in for either workload.

Also freeze the serving configuration that could affect outputs: model revision, prompt and chat template, decoding parameters, maximum lengths, engine version, and relevant runtime flags. Record them beside the result. Otherwise a change in the serving stack can be mistaken for a change caused by quantization.

### 2. Compare like with like

Run the baseline and quantized checkpoint through the same harness and evaluation. Change one variable at a time. The repository’s performance harness similarly fixes output lengths, excludes warmups, and tags each CSV row with the engine, GPU, quantization, and caching state.

A quality gate should make the comparison inspectable, not merely print a green check. Preserve per-case outputs and failures so a regression can be diagnosed rather than averaged away.

### 3. Use more than one quality signal

Use at least two complementary layers:

- **Task-specific checks:** exact answers, tool-call validity, schema compliance, retrieval faithfulness, safety constraints, or domain-specific rubrics.
- **A broader distribution-sensitive check where appropriate:** a fixed perplexity or pseudo-perplexity sample, or a larger held-out evaluation.

Pseudo-perplexity is not a substitute for task evaluation, and a passing quiz is not proof of unchanged behavior. In the observed INT4 experiment, the unchanged **20/20** quiz and the **1.899 → 2.388** pseudo-PPL shift report different things. The correct conclusion is bounded: this checkpoint gained memory and speed, passed the small quiz, and changed on the fixed pseudo-PPL measure. It is not evidence of universal “zero quality loss.”

### 4. Inspect failures and define acceptance before shipping

Set acceptance criteria around the actual workload. A useful gate separates hard failures from trade-offs requiring review. For example, invalid JSON in a structured-output workflow may be a release blocker, while a bounded change in a proxy metric may trigger expanded evaluation rather than an automatic rejection.

Review concrete failures: truncated answers, altered reasoning, formatting drift, language mixing, broken tool calls, and cases that newly become uncertain. Keep negative results in the report. They define the boundary of what the test can support.

### 5. Repeat the gate when the stack changes

Re-run the frozen evaluation after changing the quantization method, checkpoint, calibration data, serving engine, engine version, prompt template, or decoding configuration. A previous pass applies only to the tested combination.

This is intentionally a **minimum quality gate**, not a comprehensive evaluation suite. For a consequential deployment, expand the sample, include adversarial and long-context cases, measure latency alongside output quality, and obtain independent review where possible.

### Reproduce and inspect

- [Benchmark and quality-check scripts](../README.md#reproduce)
- [Full English case study](../case-studies/qwen3-inference-optimization-en.md)
- [Qwen upstream documentation PR #1962](https://github.com/QwenLM/Qwen3/pull/1962)

---

## 中文

权重文件更小、解码速度更快，并不能单独证明量化模型可以安全部署。更有用的问题是：**在相同服务条件下，这个量化检查点是否仍能以可接受的质量完成目标任务？**

本项目中，Qwen3-8B AWQ INT4 将权重显存从 **15.44 GiB 降至 5.91 GiB**，单用户解码从 **86 tokens/s 提升至 173 tokens/s**，20 题测验仍为 **20/20**。如果实验到这里就停止，很容易得出“质量没有损失”的结论。但固定样本伪困惑度从 **1.899 上升到 2.388**（越低越好），说明结论不能这么简单。

两个结果的差异正是重点：小规模任务测验可能已经饱和，而更广泛的指标仍在变化。不应隐藏任何一个结果，也不应把其中任何一个当成通用模型质量分数。

### 1. 更换模型前先冻结评测

在比较检查点之前，准备一个小型但能代表目标任务的评测集，固定输入、期望输出、评分逻辑和版本。客服助手与代码生成器需要不同的测试案例，通用测验不能替代真实任务评测。

同时冻结可能影响输出的服务配置：模型版本、提示词和聊天模板、解码参数、最大长度、推理引擎版本以及相关运行参数，并随结果一起记录。否则，服务栈的变化可能被误判为量化造成的变化。

### 2. 只比较可比配置

基线与量化检查点应通过同一测试框架和同一评测运行，每次只改变一个变量。本仓库的性能测试也固定输出长度、排除预热，并在每行 CSV 中记录引擎、GPU、量化和缓存状态。

质量门槛不应只输出绿色通过标记，还应保留逐案例输出和失败详情，使回归能够被诊断，而不是被平均分掩盖。

### 3. 使用互补的质量信号

至少结合两层检查：

- **任务相关检查：**答案正确性、工具调用有效性、结构约束、检索忠实度、安全要求或领域评分标准。
- **在适用时加入更广泛的分布敏感检查：**固定样本困惑度或伪困惑度，或更大的留出评测集。

伪困惑度不能替代任务评测，测验通过也不能证明模型行为完全不变。本次 INT4 实验中，**20/20** 的测验与 **1.899 → 2.388** 的伪困惑度变化反映了不同方面。严谨的结论是：该检查点节省了显存、提升了速度、通过了小测验，同时在固定伪困惑度指标上发生变化；它不能支持普遍的“零质量损失”说法。

### 4. 检查失败案例，并在发布前定义验收标准

围绕实际任务定义验收条件，区分硬性失败和需要进一步评估的取舍。例如，结构化输出工作流中的非法 JSON 可以直接阻断发布，而代理指标的有界变化可能需要扩大评测，而不是自动拒绝。

检查具体失败：回答截断、推理变化、格式漂移、语言混杂、工具调用损坏以及新增的不确定案例。保留负结果，它们界定了测试能够支持的结论范围。

### 5. 技术栈变化后重新运行质量门槛

更换量化方法、检查点、校准数据、推理引擎、引擎版本、提示词模板或解码配置后，都应重新运行冻结的评测。此前的通过结果只适用于当时测试的组合。

这里是**最低限度的质量门槛**，不是全面评测套件。对于高影响部署，应扩大样本，加入对抗与长上下文案例，同时测量输出质量和延迟，并在条件允许时取得独立复核。

### 复现与证据

- [基准测试与质量检查脚本](../README.md#reproduce)
- [完整中文案例研究](../case-studies/qwen3-inference-optimization-zh.md)
- [Qwen 上游文档 PR #1962](https://github.com/QwenLM/Qwen3/pull/1962)
