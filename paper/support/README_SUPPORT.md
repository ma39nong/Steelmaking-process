# APMCM B题支撑材料

本包提供论文采用的核心计算程序、正式结果表和图表。三份核心程序与论文附录A—C中的代码一致；第三问另附正式实现的精选模块，覆盖特征提取、模型训练、跨炉组合和逐帧预测。

## 内容

|位置|内容|
|---|---|
|`paper/code/q1_solver.py`|第一问：秩4 Huber鲁棒低秩补全核心求解程序|
|`paper/code/q2_process.py`|第二问：Hampel异常处理、PCHIP重构、供氧流量及积分计算核心程序|
|`paper/code/q3_weights.py`|第三问：基于折外预测的非负、和为1的组合权重求解程序|
|`problem3/code/`|第三问特征提取、CPU/神经网络训练、组合选择与逐帧预测实现|
|`problem1/tables/`、`problem2/tables/`、`problem3/tables/`|论文实际采用的三问表格，按论文表号导出CSV|
|`paper/tables/`|论文共用符号表|
|`paper/figures/`|正文与附录的24幅正式图；总框架图另附矢量PDF|
|`FIGURE_INDEX.csv`、`RESULT_INDEX.csv`|图号、表号与文件位置对照|
|`SOURCE_MANIFEST.csv`|全部文件的字节数和SHA256校验值，清单自身除外|

CSV保留论文中的单位、舍入数值和数学记号，是论文表格的可查阅版本。附录程序展示核心计算；第三问精选模块来自原正式实现，适配了独立输入和模块路径。包中表格是冻结实验结果，不能由程序内的小型示例重新生成。

## 附录核心程序运行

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

## 第三问完整计算环节的精选代码

`problem3/code/`按功能命名，不使用历史阶段目录：

|文件|内容|
|---|---|
|`features.py`|实际波长重采样、64波段谱形与亮度、FFT、历史统计及左侧工艺特征|
|`data.py`|独立NPZ读取、共同源索引和0/15/30 s六列目标构造|
|`cpu_models.py`|按炉等权标准化、Ridge/ExtraTrees/LightGBM/XGBoost等原模型训练与预测|
|`networks.py`、`neural_training.py`|原神经模型及训练内早停实现，包括Process-MLP、GRU和FFT-MLP|
|`ensembles.py`、`selection.py`|原上下文组合实现、训练内候选选择与Final的G/E比较规则|
|`predict.py`|原逐帧特征、模型加载、组合路由和60帧预热预测接口|
|`train_predict.py`|新增独立命令行入口，连接上述原计算模块|
|`candidates.json`|所附精选模型的原始参数|
|`SOURCE_INDEX.json`|原函数、类及源代码校验值，区分计算代码与打包适配|

`problem3/tables/Final_strategy_choices.csv`保存原实验60项Final决策。所附候选配置是精选子集，不将用这一子集重新训练得到的选择冒充原实验结果。完整历史候选搜索和训练缓存不随包分发。

### 输入

原始观测需自行准备，包中不放赛题数据。训练目录每炉一个`HEAT.npz`，字段如下：

- `time_s`：长度N，0.5 s间隔的实际时间。
- `wavelength_nm`：2047个递增波长，覆盖340.535—1023.303 nm。
- `spectra`：N×2047的原始光谱记录。
- `oxygen_m3`：长度N的原始累计耗氧记录。
- `co_m3_s`、`co2_m3_s`：训练标签，各为长度N的原始烟气流量。

独立训练适配器要求有限观测值；不使用第一问依赖未来数据的离线修复矩阵。逐帧预测输入不需要两列烟气标签。输出顺序固定为`CO_0, CO2_0, CO_15, CO2_15, CO_30, CO2_30`，单位m³/s。

### 训练与预测

```bash
python -m pip install -r problem3/code/requirements.txt
python problem3/code/train_predict.py train --data observed_heats --name XGB_F --train-heats HEAT_A HEAT_B HEAT_C
```

命令打印模型目录。然后可以逐帧预测未见炉次：

```bash
python problem3/code/train_predict.py predict --kind cpu --model MODEL_DIRECTORY --input HEAT_D.npz --output predictions.csv
```

原神经训练实现使用CUDA。`--validation-heat`必须排除在训练炉之外；或使用训练内验证确定的固定`--epochs`，不能依据外层测试误差选择：

```bash
python problem3/code/train_predict.py train --data observed_heats --name Process_MLP --train-heats HEAT_A HEAT_B --validation-heat HEAT_C
```

完整嵌套评估须逐外层炉次重新划分训练炉，并在外层训练炉内完成候选和组合选择；上述单次训练命令不声称一键重现论文全部对照。模型权重由实际训练生成，未随附件分发。

本包不包含开发测试、历史版本、未采用方案、原始赛题数据、字体和训练缓存。完整科研记录在项目仓库中保留。AI工具使用情况以论文中的实际披露为准。
