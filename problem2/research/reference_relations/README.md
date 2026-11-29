# 第二问参考方案补充研究

固定输入对照96aaec9，在problem2分支使用独立目录；不修改正式论文、模型、数据接口或历史研究。

在仓库根目录运行：

```bash
.venv/bin/python -m pytest -q problem2/research/reference_relations/test_statistics.py
.venv/bin/python -m problem2.research.reference_relations.run
```

配置在config.json。首次执行先保存results/protocol_lock.json，重复运行必须一致。代码会验证20个原始/冻结输入指纹、核心正式代码及正文相对96aaec9的字节一致性，并保护其他problem1/problem2已跟踪文件。输出固定results/原位替换。

完整报告为results/REPORT.md，理论依据为method_basis.md。correlations.csv包含逐炉原值/线性去趋势、五种非重叠增量尺度及瞬时流量关系；Bootstrap按炉分别执行。aligned_correlations.csv严格限于V2有效中心，偏移敏感性不是置信区间；不插值无效时滞。historical_increment_replay.csv核对原0.5/5/15秒累计量增量结果。没有可靠工艺阶段标签。

事件门槛失败时不执行任何回归。model_comparison_status.csv保留M0固定、M1线性、M2反比例的未拟合状态及原因，空参数不是计算失败或人为补齐。flow_support.csv分别记录6B/6C的逐炉流量覆盖与窗口重叠组，分组不等于独立物理事件。

区间条件及预先设置见config.json和报告。不要将累计量条件区间或选择后中心相关性当作因果证据。既有信号保真、弱形式研究未重新运行。运行提交号及新增源文件哈希共同标识本次执行；源码在执行时尚未提交的事实在provenance中明确记录。图内英文与真实Times New Roman；外置可编辑图注、嵌入PDF字体检查和单份预览随输出保存。
