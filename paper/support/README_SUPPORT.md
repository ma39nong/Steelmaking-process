# APMCM B题支撑材料

本包提供论文采用的核心计算程序、正式结果表和图表。三份程序与论文附录A—C中的代码一致，按第一问、第二问、第三问排列。

## 内容

|位置|内容|
|---|---|
|`paper/code/q1_solver.py`|第一问：秩4 Huber鲁棒低秩补全核心求解程序|
|`paper/code/q2_process.py`|第二问：Hampel异常处理、PCHIP重构、供氧流量及积分计算核心程序|
|`paper/code/q3_weights.py`|第三问：基于折外预测的非负、和为1的组合权重求解程序|
|`problem1/tables/`、`problem2/tables/`、`problem3/tables/`|论文实际采用的三问表格，按论文表号导出CSV|
|`paper/tables/`|论文共用符号表|
|`paper/figures/`|正文与附录的24幅正式图；总框架图另附矢量PDF|
|`FIGURE_INDEX.csv`、`RESULT_INDEX.csv`|图号、表号与文件位置对照|
|`SOURCE_MANIFEST.csv`|全部文件的字节数和SHA256校验值，清单自身除外|

CSV保留论文中的单位、舍入数值和数学记号，是论文表格的可查阅版本。核心程序覆盖上述计算环节；本包不是完整十炉实验的训练、调参及重现环境，表格数值来自已完成实验，不由程序内的示例输入生成。

## 运行

建议Python 3.12。在解压目录安装依赖后，三份程序可以分别运行：

```bash
python -m pip install -r requirements-core.txt
python paper/code/q1_solver.py
python paper/code/q2_process.py
python paper/code/q3_weights.py
```

各程序内置小型示例，用于检查核心计算。第一问所需的插值初始化和秩投影函数已包含在同一文件内，不依赖历史版本目录。示例不需要赛题原始数据。

文件完整性检查仅使用Python标准库：

```bash
python verify_support.py
```

本包不包含开发测试、历史版本、未采用方案、原始赛题数据、字体和训练缓存。完整科研记录在项目仓库中保留。AI工具使用情况以论文中的实际披露为准。
