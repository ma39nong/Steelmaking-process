# 第三问参考方案补充研究

阅读入口：[中文综合报告](comprehensive_report_zh.md)。独立分支`research/q3-reference-supplement-20261129`，基准`0aa440b`。正式论文、Final及Phase1–7只读。

- [已有成果审查](existing_work_audit.md)
- [历史烟气、工艺与光谱增量](spectral_increment_report.md)：用户补充授权的采样时钟回顾性诊断，实际到达时间未记录。
- [PLS VIP](vip_analysis.md)：继承原20组训练投影，无新增PLS拟合。
- [时间主图及可编辑图注](figures/captions.md)
- [Final组合公式](final_strategy_math.md)
- [Granger/相干性评估](optional_methods_review.md)

在仓库根目录执行，复用本机环境。限制数值库线程：

```bash
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.research.reference_supplement.src.vip
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.research.reference_supplement.src.history --availability-evidence problem3/research/reference_supplement/configs/history_authorization.json
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.research.reference_supplement.src.figures
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.research.reference_supplement.src.reports
/home/user/.cache/apmcm-b/venv-q3/bin/python -m pytest -q problem3/research/reference_supplement/tests
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.research.reference_supplement.src.validate
```

本机需具备原始数据、前两问冻结接口、Phase2原始表征缓存及连续研究数据缓存。程序先核对输入身份，不会生成或改写既有缓存。新中间量及H诊断系数/预测只写`problem3/research/cache/reference_supplement/`，不提交原始数据、模型缓存或字体。

H0–H3固定历史滞后0.5/1/2/5/10秒，λ仅0.001/0.1/10，全部决定在本轮H结果之前登记。240个外层输出的来源、配置、训练/验证/测试炉与Checkpoint索引见`audit/history_task_manifest.csv`；440个唯一训练上下文系数及逐任务状态在独立缓存，重复运行读取已完成结果。原协议、授权与代码SHA进入任务签名。

`audit/frozen_before.json`来自本轮开始时的941个基准跟踪文件；复现时保留该基准，不重新覆盖它。验收另检查原始数据和Q1/Q2接口SHA、旧Final选择、权重约束、20组VIP、240组H预测的独立正规方程复算及所有配对统计。当前图表仅保留一套PNG/SVG/PDF及每图一张版宽检查预览。
