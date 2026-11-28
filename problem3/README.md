# 第三问：Phase 1 独立研究

本分支 `problem-3-tsm` 从 `origin/main` 的 `52e648e` 建立。前两问通过固定Git提交和外部数据只读继承；没有合并 `origin/problem3` 的既有研究。本轮仅Phase 1，不训练预测模型、不进入Phase 2、不推送。

- [Phase 1研究报告](reports/Phase1研究报告.md)：真实数据、关联结果、研究结论与未解决问题。
- [接口与身份审查](reports/数据与接口审查.md)：原始XLSB、两问NPZ、Release、内部manifest和字段核验。
- [实验协议与泄漏审查](reports/实验协议与泄漏审查.md)：实时输入、标签、时间映射和嵌套LOHO。
- [九篇文献索引](references/README.md)及[中文方法笔记](references/研究笔记.md)：五篇全文、四篇摘要/节选及源码分析，五仓库固定版本。
- [图表说明与图注](reports/图表说明.md)、[唯一版宽检查页](figures/layout_preview.png)。
- [原始启动指令与阶段状态](TASK.md)。

## 一键本地复现

从仓库根目录执行：

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m problem3.src.run_phase1
```

串行完成固定提交快照→原始XLSB/Release/NPZ核验→十炉探索→六组图→中文数值报告→数值与链接检查→单元/真实接口测试→输入未修改检查及输出指纹。只写 `problem3/` 和仓库外固定源码缓存；正式结果原位替换，不生成平行版本。参考论文的人工中文笔记不由统计脚本改写，也不需要在每次复算时联网。

必须具备的外部输入：

1. 官方/团队授权的十炉原始XLSB放在 `Data/`；文件名可为别名，逐炉只有一个匹配，SHA256须与固定第一问清单一致。附件1必须为已补全权威文件，本轮指纹见 `audit/identity.csv`。
2. 第一问正式 `problem1/final/data/*_interface.npz`、`problem1/final/delivery/problem1-final-data.zip`；第二问正式 `problem2/final/data/*_q2_processed.npz`及其冻结 `problem2/final/delay_audit/baseline/data/`，均未复制提交。第一问ZIP可按Release校验后提取；第二问当前接口须匹配固定提交所审查的baseline指纹，不能悄悄改用历史Release。若本地缺失，按固定第二问 `实验配置与复现说明.md` 在独立冻结源码目录重现，并核对指纹与数值；当前仓库不承诺历史Release与当前接口字节一致。
3. 已有 `~/.cache/apmcm-b/releases/problem1-final-data-v1/` 的 `SHA256SUMS/data_package_manifest.json`，以及 `problem2-final-data/` 的ZIP和SHA256文件。可通过项目GitHub Release获取。`prepare.py`从本地Git对象导出Q1/Q2完整只读源码快照到 `~/.cache/apmcm-b/frozen/`，不切换或修改旧分支。若克隆缺少固定对象，先fetch项目 `problem1/problem2` 分支。
4. 本地原题PDF、2024手册及用户提供的2022–2025 B题优秀论文，路径见 `audit/material_reading.json`；这些只用于资料阅读指纹，不是模型输入，不重新分发。未找到既有独立中文译本与2026专属提交细则，已在报告登记。
5. 真实Times New Roman四个字形，Fontconfig `fc-match`、Poppler `pdffonts`。字体不随仓库提交，缺失时严格停止，不替代。Python依赖精确本轮版本见 `requirements.txt`、`audit/environment.json`。

上述源文件在本工作区已全部实际核验；在新机器上须先备齐，而不是把普通Git克隆误认为包含数据。原始数据、历史源文件、字体及外部仓库均被根 `.gitignore` 排除。

## 单独复算与检查

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m problem3.src.explore
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m problem3.src.figures
.venv/bin/python -m problem3.src.report
.venv/bin/python -m problem3.src.validate
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q problem3/tests
```

`io.load_heat(heat)`返回两个独立字段字典，验证真实时间轴与掩码映射；不会按长度截断、不填NaN、不修改冻结文件。`protocol.history_at`只接收原始光谱；原有离线质量掩码不可冒充因果特征。连续光谱查询可只读加载固定第一问 `v3/src/interface.py`，但非节点时间插值可能需要右侧观测，不能用于当前实时输入。

`results/`保存统计CSV与逐炉共同nm网格相关值，`research/cache/`是可重算的原通道CCF和绘图缓存，不提交。`src/explore.py`分析全部原通道，而非抽取少量通道后宣称“全谱”。`results/wavelength_lag_summary.npz`含 `heat_r[heat,gas,mode,lag,wavelength]`，gas为co/co2，mode为raw/detrended/increment，正lag为当前谱对应未来气体；`median_r/q25_r/q75_r/positive_fraction`沿炉次等权汇总。摘要相关以float32存储，原通道计算/CSV为float64。分析只描述、不训练、不导出时延伪标签。

外部代码检索可单独执行 `python -m problem3.src.acquire_references`；它只下载阅读缓存和克隆固定提交，不执行外部代码。随后 `python -m problem3.src.references`重建文献版本证据；不会编造全文可用状态。若资源暂时不可达，保留失败记录，人工阅读笔记按真实范围更新。
