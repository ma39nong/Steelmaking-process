# Phase 4：分炉模型与自适应组合

入口：[中文研究报告](reports/Phase4跨炉次模型组合研究.md)、[完整迁移表](results/transfer.csv)、[组合逐炉指标](results/outer_metrics.csv)、[相对全局/等权的配对增益](results/paired_increment.csv)、[训练内选择](results/choices.csv)。

两输入场景各有Ridge/ExtraTrees/LightGBM单炉专家。22个有限策略覆盖C0–C6和训练OOF证据驱动的算法组合。完整十炉矩阵只诊断；正式十折权重排除测试炉，内层八炉上下文还通过七炉验证选择全局家族。

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase4.src.run
OPENBLAS_NUM_THREADS=2 /home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase4.src.validate
```

四个CPU工作进程，每个2线程。实际上下文、组成员和Checkpoint路径在`audit/context_manifest.json`。已完成精确模型、上下文可恢复，不重新训练。所有模型、路由参数和尺度只来自训练炉。

每炉`*_predictions.npz`保存全部固定策略和训练选择策略；`*_routing.npz`保存距离、归一化权重、物理单位的源专家/全局家族预测，以及组权重。外层测试标签不用于门控、组别或可靠性。正式Checkpoint在已忽略的共享缓存，路径和源范围完整记录。继承方法与结果冻结后继续Phase5，不推送。
