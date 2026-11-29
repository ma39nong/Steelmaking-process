# 第三问连续研究最终交付

Phase 2B—Phase 5已完成。仅在`problem-3-tsm`本地提交，不推送，不撰写正式论文，不自动扩展下一阶段。第一问、第二问、Phase1/2及已完成阶段按SHA冻结。

先读[综合研究总结](reports/第三问最终数学建模与实验总结.md)，再按需阅读[Phase2B](../phase2b/reports/Phase2B研究报告.md)、[E2必要对照更正](../phase2b/reports/E2必要对照补全与更正.md)、[Phase3](../phase3/reports/Phase3基础预测模型研究.md)、[Phase4](../phase4/reports/Phase4跨炉次模型组合研究.md)、[Phase5](../phase5/reports/Phase5最终实验验证.md)。这些是内部研究技术报告。历史`problem3/README.md`是冻结的Phase1说明，保持原文；当前有效交付入口是本文件。

## 关键结果

相同源域、零提前量、十炉等权RMSE，单位m³/s：

|输入/策略|CO|CO₂|
|---|---:|---:|
|匹配时间基线|8.554|3.816|
|工艺变量策略|6.716|2.324|
|纯光谱策略|11.109|4.002|
|最终训练内选择策略|6.599|2.324|

光谱超越工艺变量的稳定增量尚未验证。CNN-TCN未胜出；单炉等权、分组和动态专家没有普遍超过兼容全局模型。全部失败炉次和固定家族结果均保留。0/15/30秒、内层提前量选择、完整可用域及掩码口径分开报告。

## 当前成果与文件位置

- [主要比较表](tables/comparison_macro.csv)、[逐炉结果](results/comparison_per_heat.csv)、[配对收益与区间](tables/paired_comparisons.csv)。[表格索引](tables/README.md)覆盖特征、基础模型、迁移、组合、逐炉气体、消融、扰动、时延与训练记录。
- [图表和独立图注](figures/captions.md)、[唯一版宽预览](figures/layout_preview.png)、[图与原始绘图数据指纹](audit/plot_data_manifest.json)。12张正式图均导出PNG/SVG/PDF，真实Times New Roman、PDF嵌入、SVG可编辑文字。
- `predictions/*_loho_predictions.npz`：十炉主域、所有主要方法，六列顺序`[h0 CO,h0 CO2,h15 CO,h15 CO2,h30 CO,h30 CO2]`；`source_idx/source_time`明确坐标。`*_replay.npz`保留预热后的完整逐帧输出；`*_adaptive_lead.npz`是不同目标时间的训练内选提前量策略，不与固定任务混算。
- [20个逐炉气体CSV索引](audit/prediction_csv_manifest.json)：实际CSV在忽略缓存`problem3/research/cache/continuous/final_prediction_tables/`，含源/目标时刻、原始/清洗标签、掩码及全部预测。原始观测不随Git再分发。光谱本身只读引用第一问正式接口；[源指纹](audit/derived_data_manifest.json)可追溯。
- [全部Checkpoint清单](audit/checkpoint_manifest.json)、[精确任务配置与状态](tables/fit_registry.csv)、[本地训练日志清单](audit/local_log_manifest.json)、[资源统计](audit/resource_summary.json)。Checkpoint都实际存在于忽略的`problem3/research/cache/continuous/{cpu,nn,compiled_legacy}`，不是空占位；4822个CPU拟合、1513个神经拟合，外加继承的线性系数对象。拟合数量包含内层、外层、专家、分组、消融和部署，不等于算法种类。
- [全十炉未来模型计划](models/full10_plan.json)、[十炉纯/融合专家集合](models/full10_fusion_context.json)、[未来版本训练选择](tables/deployment_training_selection.csv)。主模型为XGBoost融合；独立纯光谱CO为GRU20、CO₂为FFT-MLP。此处全部十炉为训练资料，不能用其拟合/选优值宣称独立泛化。严格泛化只看`*_loho_plan.json`及外层结果。

## 检查和恢复

当前机器独立环境：`/home/user/.cache/apmcm-b/venv-q3/bin/python`。精确版本在[锁文件](../continuous/requirements-lock.txt)。运行：

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore \
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.final.run --tests
```

默认只审计冻结指纹、真实输入、十炉指标、逐帧一致性、Checkpoint和绘图数据；`--tests`再执行完整58项测试。`--resume`仅补未完成的Phase5单元，训练按数据/配置/训练炉/验证炉/种子/epoch/代码SHA精确键复用，已完成拟合不重训。阶段2B/3/4现已冻结，不应在当前正式目录反复重写这些产物。

新机器必须先备齐冻结的原始数据和两问接口、Git固定对象、真实Times New Roman、Poppler及CUDA兼容环境。普通Git克隆不含私有原数据/字体/本地Checkpoint。若本地Checkpoint缺失，按前阶段README和模型清单在独立复现副本重建；首次完整重算需要新研究预算，原`continuous/budget.json`是本次历史6小时上限，不应把旧时间戳伪装为新预算。不可静默替换数据指纹。

## 实时API

```python
from problem3.phase5.src.runtime import Forecaster
f = Forecaster('/home/user/APMCM-B/problem3/final/models/full10_plan.json')
# 按0.5秒时钟逐包调用；只有当前/过去输入，不提供烟气标签。
r = f.update(heat_id, time_s, wavelength_2047, spectrum_2047, raw_oxygen_counter)
if r['warm']:
    predictions = r['predictions']['final']  # 六个m³/s输出
    target_times = r['target_times']        # t, t+15, t+30秒
```

纯光谱独立条件用`Forecaster(..., tasks=['pure'])`，可省略氧耗。首60帧预热、跨炉清空历史；时钟异常/维度错误拒绝；首帧全缺失拒绝，后续缺帧只前向保持。软件回放P95约10.7ms，但未验证现场通信与工业闭环。全部研究结束后停止扩展，等待统一审查。
