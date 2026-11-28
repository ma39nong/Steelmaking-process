# 第三问 Phase 2：光谱表征与预测时间映射

当前正式入口为[中文研究报告](reports/Phase2研究报告.md)。本轮只写此目录；Phase 1、前两问继续冻结。基础提交`89cf467`，分支`problem-3-tsm`，本轮仅本地提交，不推送、不进入Phase 3。

- [预登记实验协议](reports/预注册实验协议.md)、[候选配置](configs/protocol.json)、[方法与文献边界](reports/文献使用与数学方法.md)；继承的[九篇文献笔记](../references/研究笔记.md)。
- [全部逐炉误差](results/outer_metrics.csv)、[炉次等权汇总](results/macro_metrics.csv)、[完整内层候选](results/inner_validation.csv)、[实际训练选择](results/selected_policy.csv)、[历史配对收益](results/history_paired_gain.csv)。
- [图集索引](figures/index.json)、[唯一版宽检查页](figures/layout_preview.png)、[原始绘图表](figures/plot_data.csv)。六图均含PNG/SVG/PDF，图题在研究报告可编辑正文。
- [冻结指纹](audit/frozen_phase1.json)、[真实输入核验](audit/input_verification.json)、[独立数值验收](audit/artifact_validation.json)、[实际测试输出](audit/tests.txt)、[输出指纹](audit/output_manifest.json)。

## 复现

在仓库根目录执行：

```bash
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m problem3.phase2.src.run
```

入口依次执行指纹/时间轴核验与特征缓存、完整嵌套十折、数值汇总、六图导出、报告重建、独立数值验收、Phase 1与Phase 2联合测试、输出指纹。默认重做全部外层实验，正式路径原位替换。已有完整折可显式用`--resume`恢复；不用于改变协议或候选。中断后完成标志不存在，不能把半成品称完成。训练只使用CPU轻量线性探针，使用逐炉充分统计量和训练集合几何缓存加速；缓存不会进入Git。

须具备[Phase 1输入前提](../README.md)：十炉原始XLSB、冻结Q1/Q2正式接口与本地固定源码快照，文件指纹须与`../audit/source_audit.json`一致。**无需重跑Phase 1全面探索，也不要运行其整轮入口来改写冻结结果。** 若首次准备快照，仅使用Phase 1只读准备工具按其说明导出固定Git对象；源文件缺失时先备齐授权数据。数据不包含在Git克隆内。

Python版本与精确依赖见[环境记录](audit/environment.json)和[requirements.txt](requirements.txt)。需要本地真实Times New Roman（常规、粗体、斜体、粗斜体）、Fontconfig及Poppler `pdffonts`；复用冻结Q2的共享字体配置，字体缺失严格报错、不替代、不提交字体。

独立检查：

```bash
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m problem3.phase2.src.validate
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m pytest -q problem3/tests problem3/phase2/tests
```

## 模块及结果接口

`src/features.py`提供同帧波长重网格、28维波段统计、独立因果异常处理、左侧历史统计和共同源索引；`src/data.py::prepare`构造每炉预测样本及原始/清洗标签、快速变化值和异常掩码；`Data`只读加载。`src/probes.py`提供等炉权Ridge、PCA、单/双目标SIMPLS与时间探针；`src/experiment.py`实现登记的A→B→C→D嵌套LOHO。全部测试见`tests/test_methods.py`，所有训练选择均可从内层表独立重算。

缓存位于已忽略的`problem3/research/cache/phase2/`。共同源索引为59至n−121（含端点），十炉共11,799源时刻；目标为源索引+τ/0.5。每炉`*_predictions.npz`中：

|字段|维度/语义|
|---|---|
|source_idx/source_time|共同源索引/秒，不归一到最终炉长|
|fixed_prediction|7家族 × 9提前量 × n共同源 × 2气体|
|families|T/F0/F1_equal/F1_prior/F2/F3_single/F3_joint|
|horizons_s|0/5/10/15/20/25/30/40/60秒|
|history_prediction|2气体 × 4提前量 × 6窗口 × n共同源|
|history_horizons_s / history_frames|0/15/30/60秒；1/5/10/20/40/60帧|
|co_* / co2_*|该气体训练所选策略的selected/causal/offline/clean_train/time_plus预测|
|policy_json|每气体实际训练所选家族、提前量、窗口、维数、正则|

原始/清洗观测不重复收入预测包，通过外部冻结接口及上述索引重建；计算缓存中的标签视图不提交。`fixed_prediction/history_prediction`以float32存储，诊断预测float64，指标由float64计算；独立验收使用明确容差重算。`*_selection.json`记录九个训练炉、A维数、各目标时间基线配置、策略及训练Q2参考。PLS投影与按目标训练标准差归一的系数在`pls_contributions.npz`，不代表元素归属。

逐炉CSV提供MAE、RMSE、R²、训练尺度NRMSE、基线配对改善、快速变化误差、异常与未异常子集、截断前负预测比例。`macro_metrics.csv`按十炉等权；C阶段以训练所选低维家族策略合并十炉，不按不同折所选家族拆成不完整“十折”。D阶段不同折任务可不同，不与固定提前量混称同一任务。

清洗标签为第二问离线产物，离线重构谱仅诊断；实时性能依据原始与严格因果光谱。历史烟气未作为输入。所有时间映射均为预测任务参数，不解释成物理传输时间。
