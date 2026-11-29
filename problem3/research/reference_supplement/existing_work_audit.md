# 第三问参考方案补充：已有成果对应审查

基准 `0aa440b883ee87a67dfd907769c2a03d106bdab8`；独立分支 `research/q3-reference-supplement-20261129`。本表在新增数值计算之前完成。参考图片提供建模组织思路，其旧附件1全零结论不适用于当前补全数据。

| 研究目标 | 已有实验与实际代码 | 保存结果或审查 | 是否重复、真正缺口及本轮决定 |
|---|---|---|---|
| 高维光谱回归、PLS维数与单/双气体监督 | [Phase2 SIMPLS](../../phase2/src/probes.py)、[分阶段实验](../../phase2/src/experiment.py)；2047维，2/4/8维，λ含0 | [预注册协议](../../phase2/configs/protocol.json)、`phase2/results/*_selection.json`、`pls_contributions.npz` | 已有成果，无需重复；保留原训练折选择，只补VIP与跨折稳定性 |
| 预测提前量、历史光谱 | Phase2 A=表征、B=提前量、C=历史窗口、D=相对基线内选 | [研究报告](../../phase2/reports/Phase2研究报告.md)及`outer_metrics.csv` | 已有成果，无需重复；这些A/B/C/D与本轮历史烟气H0–H3不同 |
| 固定光谱加工艺及条件残差 | [Phase7控制协议](../../phase7/configs/protocol.json)、`matched_transfer.py`、`experiment_b.py` | [Phase7报告](../../phase7/reports/域条件映射与条件残差十炉实验报告.md) | 已有成果，无需重复；CO85/90、CO₂44/90为共享源/目标的迁移边，非90个独立炉 |
| 网格域与跨炉映射 | Phase6来源—目标迁移、结构分解；Phase7 A0–A3 | [迁移诊断](../../phase6/reports/cross_heat_migration_diagnosis.md)、[结构分析](../../phase6/reports/spectral_transfer_analysis.md) | 已有成果，无需重复；保留网格/采集/生产联合域解释 |
| 控制已观测历史烟气后的光谱增量 | 既有预测接口仅光谱、时间、原始累计氧耗；此前无H0–H3 | [实际实时接口](../../phase5/src/runtime.py)、[Final选择](../../phase5/src/select.py) | 真正缺口；先核查可获得性。历史档案存在不等于当前可实时读取。未确认前不拟合 |
| 第二问时差如何进入第三问 | Phase2训练炉接受窗口中位数→候选提前量`Q2_prior`，非Final标签平移 | [Phase8对应审查](../../phase8/notes/题目模型与图表证据对应审查.md)、`review_q2_prior_choices.csv` | 已有成果，无需重复；新增真实时间关系图，保留参考层与固定任务层的区别 |
| 实际样本及时间索引 | 共同2047点、原始观测时钟、`idx+2h`，60帧预热 | [数据构造](../../continuous/src/data.py)、`phase8/tables/review_target_time_mapping.csv` | 已有成果，无需重复；本轮仅读取配置/保存索引复核图示 |
| Final与组合数学关系 | 整炉OOF、单纯形权重、状态路由、全局局部协同、独立气体/提前量选择 | [已有推导](../../phase8/notes/数学推导与模型定位.md)、[实际组合](../../phase4/src/ensembles.py)、`phase8/tables/review_final_strategy_identity.csv` | 已有成果，无需重复；补足实际目标、回退、同分规则和身份区分；不新增组合优化 |
| Granger、相干性 | 既有去趋势与预测信息分析，但未作该两项专门检验 | Phase1/6结构与条件关联研究 | 可选；先评估可用信息、平稳性及独立解释价值，不把统计关系转述为物理因果 |

原始数据与前两问接口沿用 `problem3/audit/source_audit.json` 的十炉身份和SHA。共同网格为340.535–1023.303 nm的2047点；接口逐炉0.5秒采样，共13,589帧，正式共同源区间共11,799点。主标签为原始CO/CO₂瞬时体积流量，单位m³/s。

本轮输出仅在本目录；中间数组写入 `problem3/research/cache/reference_supplement/`。Phase8正文、图集及其审查，Final和Phase1–7全部保持原路径与原内容。文件清单与SHA见`audit/frozen_before.json`及最终验收。

## 可用性审查后的任务补充

原始工作簿只有序列及其0.5秒相对采样时钟，没有独立到达时间。用户随后明确授权基于采样时间开展回顾性H0–H3，因此保留并完成该方向，结果独立于当前部署能力。该补充在H拟合之前登记；输入、历史滞后和Ridge候选未因结果改变。
