# APMCM Problem B — Supporting Materials

本压缩包为论文单独上传的支撑材料。论文内的附录A—C及其核心程序仍保留在论文PDF中；本包按原相对路径保存对应代码、配置、结果表和正式图表。

## 建议阅读顺序

1. `FIGURE_INDEX.csv`：按论文中的 Figure 1-1、5-1 等图号定位正文及附录全部24幅图。
2. `RESULT_INDEX.csv`：按 Problem 1、2、3 定位数值结果表，包含文件路径、记录数和列名。
3. 下表所列的三问核心程序和正式实现入口。
4. `SOURCE_MANIFEST.csv`：完整逐文件清单、字节数及SHA256校验值。清单覆盖包内全部文件，清单自身除外。

|问题|论文附录中相同的核心程序|正式实现与结果位置|
|---|---|---|
|Problem 1|`paper/code/q1_solver.py`|`problem1/final/src/`、`problem1/final/config/`、`problem1/final/results/`、`problem1/final/tables_v3/`|
|Problem 2|`paper/code/q2_process.py`|`problem2/src/`、`problem2/configs/`、`problem2/final/relationships/`、`problem2/final/delay_audit/`|
|Problem 3|`paper/code/q3_weights.py`|`problem3/phase2/src/`至`problem3/phase5/src/`、`problem3/final/tables/`、`problem3/phase8/tables/`|

原实现引用的历史目录和模块保留原名，用于保持导入关系和科研追溯；不是几套可任意混用的正式方案。`paper/figures/`保存当前整合图的PNG、SVG、PDF；其余正式图按原路径保存，并在图号索引中列明。图题保留在索引中，不烧录到图内。

## 校验和直接运行

解压后在本目录执行（建议Python 3.12）：

```bash
python verify_support.py
python -m venv .venv
# 激活新环境后：
python -m pip install -r requirements-core.txt
python verify_support.py --run-core
```

第一条仅使用Python标准库，检查每个文件的大小、校验值和清单完整性。三份附录程序分别检查低秩补全、微积分处理及非负归一化权重求解；示例输入在程序内生成，不依赖赛题原始数据。它们验证核心计算，不代替十炉次完整实验。

也可分别运行：

```bash
python paper/code/q1_solver.py
python paper/code/q2_process.py
python paper/code/q3_weights.py
```

## 十炉实验的输入与执行入口

完整实验使用赛题提供的十炉原始XLSB记录，原始数据单独放入`Data/`。本包不重复分发赛题原始数据、原始观测接口、训练缓存或模型权重。已保存的数值结果可直接查看，无须重训。

- **第一问：** `problem1/final/src/detectors.py`、`native_masks.py`负责异常评分与掩码；`problem1/v3/src/model3.py`及`stable_completion.py`负责低秩求解与稳定性；`problem1/final/src/fit_native.py`负责逐炉拟合，`export_results.py`导出结果。配置以`problem1/final/config/`为准。完整环境记录为`problem1/requirements.txt`。
- **第二问：** 在解压根目录运行以下原始管线，获得工艺量接口及汇总。`problem2/configs/`保存固定参数，`problem2/final/relationships/`和`delay_audit/`保存论文采用的关系分析与候选窗口结果。

```bash
python -m problem2.src.q2_pipeline_v2 --data-dir Data --output-dir problem2/final/data --summary-dir problem2/final/results
```

- **第三问：** 特征构造、基础模型、跨炉组合及验证的原始入口依次位于`problem3/phase2/src/run.py`、`problem3/phase3/src/run_cpu.py`和`run_gpu.py`、`problem3/phase4/src/run.py`、`problem3/phase5/src/`。`problem3/continuous/requirements-lock.txt`记录完整训练环境。完整复现还需重建原数据接口、冻结Git对象和前阶段拟合缓存；原程序会校验其身份。纯光谱、工艺和融合策略的统计口径以保存的表格与配置为准，不能将核心示例输出作为十炉实验结果。

如需重画图表，另行安装真实Times New Roman和Poppler。字体不随本包分发。`paper/figures.py`重绘当前整合图，已提供的矢量PDF可直接用于排版。

## 材料范围

包内保留三问程序、固定配置、必要结果与24幅论文图表，未加入赛题原始数据、承诺书、字体、身份信息、临时日志或模型权重。校验脚本只检查材料并运行小型核心示例，不自动开始完整模型训练。
