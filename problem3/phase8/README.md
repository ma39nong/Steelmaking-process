# Phase 8 第三问正式作答与证据整合

<!-- unified-paper -->

**main合稿后的当前论文入口：** [统一正文](../../paper/论文正文.md) · [统一PDF](../../paper/论文.pdf)。下列分问稿与生成器为冻结合稿来源；当前正文只在 `paper/` 编辑。

当前正文为**四个小节、五张主图、四张主表**，沿用前两问的Markdown格式。新增补充研究已按研究身份整合；既有Phase 1—7和Final模型、配置及预测保持原样。本次以291a535为基准完成整篇逐段终审，正文作为第三问定稿入口，后续进入总论文合稿与排版，不再扩展模型实验。

## 正式入口

- [第三问论文正文](paper/第三问论文正文.md)：动态模型建立、跨炉组合求解、十炉预测检验、映射机制与信息贡献；附录A—C保留完整证据。
- [当前图表清单](notes/论文图表清单.md)：五图正文、六图附录，PNG/SVG/PDF及每图唯一版宽预览；VIP/H复用补充研究图。
- [图表与章节设计依据](notes/图表设计依据.md)：2022—2025年B题参考论文的实际层级，以及针对本题选择图型的理由。
- [数学推导](notes/数学推导与模型定位.md)与[Final数学表达](../research/reference_supplement/final_strategy_math.md)：模型身份、权重优化和实际选择规则。
- [四节正文论证审查](notes/四节正文论证审查.md)：第二问衔接、候选包含关系、Final与外层最优行的区别，以及公式和图表职责。

正文主线：由当前与历史观测定义动态监督映射，以训练内约束组合与G/E决策求解，在全部十炉上检验，再解释共享程度和条件信息贡献。图1只定义截至t的光谱/工艺输入与t+h目标，窗口参数留在公式中；图2用两个并列面板区分训练中的G/E候选关系与未见炉次预测，候选路由留在公式与附录。十炉曲线标注P/F/E实际输入身份，图5比较时间、光谱、工艺、融合与Final策略。

## 可复现数值与来源

原[2358行结果登记](tables/results_registry.csv)、[模型注册表](tables/model_registry.csv)、[60项Final决策](tables/review_final_strategy_identity.csv)保持不变。[H60维数核对](tables/review_history_dimensions.csv)从已保存配置提取，维数为32/64/112，不混同于264维hist60。

[主表绑定](audit/manuscript_table_bindings.json)与[附录表绑定](audit/supplement_table_bindings.json)逐行记录来源。主表补入global_best；固定工艺消融、域Ridge和回顾性H控制保持各自协议，分别呈现。每张图的数据来源、本地绘图CSV与SHA256见[绘图清单](audit/figure_data_manifest.json)。原始观测、字体和模型Checkpoint不加入Git。

## 复现呈现与验收

在仓库根目录运行已有第三问环境：

```bash
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.paper_tables
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.manuscript_evidence
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.figures
/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.verify
```

单独重画图2可运行`/home/user/.cache/apmcm-b/venv-q3/bin/python -m problem3.phase8.src.figures --figure 2`，其余图和绘图数据清单保持原样。

上述入口只读取已保存结果、绑定文字表格和绘图，没有模型拟合。共享字体配置要求真实Times New Roman；PDF嵌入字体并逐图验收。图内英文，整图图题在可编辑正文中；一张图只保留一份PDF版宽预览，已替代图的旧路径不再由入口生成。

[验收](audit/validation.json)覆盖冻结科研文件、表格数字、十炉原始预测曲线、字体、链接与模型身份；[模型与图的代码对应](audit/revision_model_bindings.json)记录当前时间构造、H60、G/E及路由来源。原[题目证据审查](notes/题目模型与图表证据对应审查.md)保留为修订依据，当前布局以正文及图表索引为准。

当前11张图采用统一语义配色，Final混合策略汇总用黑色，具体预测线按P工艺橙、F融合绿、E上下文紫标识。旧主图的G/E/分组/自适应对照移入附录表A1，全部120项原逐炉误差保留在[tables/plot_context_comparison.csv](tables/plot_context_comparison.csv)。[逐曲线身份](tables/plot_final_input_roles.csv)及[信息源图数据](tables/plot_information_sources.csv)均直接对应原选择与原误差。
