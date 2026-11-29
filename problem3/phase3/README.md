# Phase 3：正式基础预测模型

入口：[中文研究报告](reports/Phase3基础预测模型研究.md)、[逐炉结果](results/outer_metrics.csv)、[固定家族与策略汇总](results/macro_metrics.csv)、[严格内层选择](results/choices.csv)、[种子结果](results/seed_metrics.csv)。

候选与协议见`configs/`。继承Phase2固定全谱/PCA/PLS/历史控制、Phase2B及E2必要补全；12个神经家族不做大规模搜索。纯光谱时序与含过程变量的时序分别列为`policy_temporal`和`policy_temporal_fusion`，不能把过程分支的收益归为光谱贡献。

全部十外层、九内层；神经内层训练八炉早停，九炉外层重拟合采用训练内九个最佳epoch的中位数。额外种子按每外层纯光谱与过程/融合各自最佳神经家族确定，最多两家族，预先固定42/123/2026均值，不按测试炉挑种子。原协议及输入范围、种子范围的透明说明均在`audit/`。

CPU与GPU分别执行，均自动复用已完成的精确任务：

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase3.src.run_cpu
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase3.src.run_gpu
OPENBLAS_NUM_THREADS=2 /home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase3.src.postprocess
```

第三条等待既有GPU家族任务完成，再依次进行训练内竞争家族的种子复核、固定比较与策略汇总、继承模型的推理系数重建。它不会另开一个同时训练的GPU任务。历史6小时预算在`../continuous/budget.json`；新机器重新训练前须按新任务开始时间另行设定预算，不能把旧任务截止时间当无限训练许可。

Checkpoint在忽略的`../research/cache/continuous/cpu/`、`nn/`与`compiled_legacy/`。每个模型保存预处理、权重、配置和训练范围；神经模型另保存曲线与峰值显存，位置与SHA256见`audit/checkpoint_manifest.json`。原始数据、字体和大型Checkpoint不进入Git。

数值验收：`python -m problem3.phase3.src.validate`。只有所有任务、验证及报告完成才进行阶段提交，然后直接进入Phase4。相同十炉早已用于探索，外层结果不是全新数据上的独立确认。
