# Phase 2B：预测瓶颈与增量信息

正式入口须同时读取[E2必要对照补全与更正](reports/E2必要对照补全与更正.md)，其中补齐独立时间融合，原预测和数值文件未改写。

[中文研究报告](reports/Phase2B研究报告.md)、[所有逐炉指标](results/outer_metrics.csv)、[十炉宏平均](results/macro_metrics.csv)、[融合对过程的配对收益](results/conditional_gain.csv)。

固定协议及32个候选在`configs/`，实际训练任务、检查与测试在`audit/`。原始十炉及Phase 1/2保持冻结；本阶段完成后冻结，不另建Phase 2C。

独立训练环境：`/home/user/.cache/apmcm-b/venv-q3/bin/python`。精确环境见`../continuous/requirements-lock.txt`，新环境通过只读pth复用已有项目科学计算依赖，不修改原环境。

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 /home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase2b.src.run
OPENBLAS_NUM_THREADS=2 /home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase2b.src.validate
```

共享因果输入、CPU模型和数值评价模块位于`../continuous/src/`；缓存与Checkpoint均在已忽略的`../research/cache/continuous/`，每个任务的配置、训练炉、预测炉、状态及Checkpoint路径均在`audit/job_manifest.json`。已完成的相同任务直接恢复，不重新训练。所有任务只用原始标签训练，清洗标签仅另行评价；不使用SG31、测试炉最终耗氧或未来输入。
