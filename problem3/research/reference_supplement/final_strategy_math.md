# Final组合策略的实际数学表达

本文件继承[Phase8数学推导](../../phase8/notes/数学推导与模型定位.md)，逐项对应[Phase3组装](../../phase3/src/assemble.py)、[Phase4组合](../../phase4/src/ensembles.py)、[Phase4内选](../../phase4/src/run.py)、[Phase5选择](../../phase5/src/select.py)及[在线推理](../../phase5/src/runtime.py)。没有新增算法或拟合。

## 1 目标、输入与训练内选择

第i炉采样时刻 $t_n=0.5n$，气体 $g\in\{\mathrm{CO},\mathrm{CO}_2\}$，提前量 $h\in\{0,15,30\}$ s。目标为原始观测流量 $y^{obs}_{i,g}(t_n+h)$，单位m³/s；共同源索引 $n=59,\ldots,N_i-121$。输入只截至 $t_n$。六个输出列依次为CO@0、CO₂@0、CO@15、CO₂@15、CO@30、CO₂@30。

光谱原语 $z_t\in\mathbb R^{66}$ 为64波段相对谱形、积分亮度与对数亮度；历史统计 $H_L(z_t)=[z_t,\overline z_{t,L},s_{t,L},\dot z_{t,L}]$ 为264维。5/20/60帧分别覆盖2/9.5/29.5 s，单帧则仅当前特征。

工艺输入令 $u=t/600,v=V^{raw}(t)/3500$，

\[
p_t=[u,u^2,u^3,v,v^2,q^{left}_{10}(t)/10,q^{left}_{2}(t)/10],\qquad
q^{left}_a(t)=\frac{[V^{raw}(t)-V^{raw}(\max(0,t-a))]_+}{t-\max(0,t-a)}.
\]

首帧差分按0处理。五维pTO保留前五项，是Phase7控制实验；Final工艺输入为上述七维。融合当前输入为 $[z_t,p_t]\in\mathbb R^{73}$，ExtraTrees融合输入为 $[H_{20}(z_t),p_t]\in\mathbb R^{271}$。独立纯光谱路径也包含波长维FFT及神经网络历史输入，不能统一画为73维。

外层留出i，训练集合 $T_i$。对候选a，以每个验证炉等权计算

\[
J_{i,g,h}(a)=\frac1{|T_i|}\sum_{v\in T_i}
\frac{\operatorname{RMSE}_{v,g,h}(a\text{ fitted on }T_i\setminus\{v\})}{\sigma_{T_i\setminus\{v\},g,h}}.
\]

标准化、目标尺度、候选拟合均来自对应训练上下文。Ridge以每炉总权重相同的平方误差加正则求解；树模型和网络保留原配置，非负预测截断记为 $[\cdot]_+$。所有内选的同分情况沿保存的候选顺序决定，不读取外层标签。

## 2 全局分支与模型身份

Phase3的`best`候选集合是工艺、纯光谱、融合和残差候选的并集，按J最小选出全局分支G；全局表示合并训练炉拟合，不表示固定使用光谱。训练许可的三种子神经网络采用既定均值。

| 保存名称 | 实际含义 | 零提前量CO / CO₂宏RMSE |
|---|---|---:|
| `global_best` | Phase3 `policy_best`，Final实际全局候选G | 6.5005 / 2.3004 |
| `global_fusion` | Phase3融合候选池内选，非单一固定算法 | 6.3778 / 2.2247 |
| `fusion_global_compatible` | Phase4固定三家族与各自输入下的全局内选 | 6.4574 / 2.2950 |
| `fusion_ensemble_selected` | Phase4全部组合候选内选，也允许选择global | 6.3478 / 2.2846 |
| `Final` | Phase5比较G和上一行组合策略E后的预测 | 6.5995 / 2.3240 |

此表用于明确身份，指标均为相同零提前量、原始标签、共同源范围和十炉等权，单位m³/s。算法池的差异使不同名称承担不同对照角色。

## 3 单炉专家与可靠性

在训练上下文T中，第m炉单独拟合 $f_{m,a,g,h}$。融合场景三家族为Ridge(73维，λ=0.1)、ExtraTrees(271维)和LightGBM(73维)；纯光谱场景三家族均使用hist5。家族先在训练上下文中确定，再进入组合。

\[
E_{m,a,g,h}=\frac1{|T|-1}\sum_{v\in T\setminus\{m\}}
\frac{\operatorname{RMSE}(f_{m,a,g,h}(X_v),y_{v,g,h})}{\sigma_{T,g,h}},\quad
a_E=\arg\min_a\frac1{|T|}\sum_m E_{m,a,g,h}.
\]

同一气体/提前量的所有单炉专家使用共同选出的 $a_E$，各炉可靠性为 $E_m=E_{m,a_E,g,h}$。无自身拟合对角线。全局兼容家族另由训练上下文的整炉OOF误差选择，未要求与专家家族相同。

等权 $w_m=1/|T|$；可靠性权重

\[
w_m^{rel}=\frac{\exp(-E_m/\theta)}{\sum_k\exp(-E_k/\theta)},\qquad \theta\in\{0.3,1,3\}.
\]

## 4 当前工况路由、分组与回退

状态a(t)在纯光谱场景为当前66维，在融合场景为当前73维。以训练炉等权均值/标准差标准化为s(t)。每个训练炉按时间顺序分三段，各段状态均值为锚点 $b_{mr}$。

\[
D_m(t)=\min_{r=1,2,3}\frac1d\|s(t)-b_{mr}\|_2^2,
\quad w_m^{dist}(t)=\operatorname{softmax}_m(-D_m(t)/\theta),
\quad w_m^{hyb}(t)=\operatorname{softmax}_m(-(D_m(t)+E_m)/\theta).
\]

距离只读取当前查询特征与训练锚点；可靠性读取训练上下文的跨炉误差。平滑权重为

\[
\bar w(t_0)=w^{hyb}_{\theta=1}(t_0),\quad
\bar w(t)=0.2w^{hyb}_{\theta=1}(t)+0.8\bar w(t-0.5).
\]

KMeans的输入为每个训练炉标准化状态的整炉均值与标准差描述子，固定种子42、20次初始化，k=2/3；不足两炉的组并入最近其他组。各实际组重新池化训练组模型，非先逐炉预测再求组均值。查询时到组中心的均方距离为d_r(t)：硬路由取最近组；软路由为 $\operatorname{softmax}(-d_r)$。组预测家族沿用上下文选出的专家家族。

全局局部协同为

\[
\widehat y^{blend}(t)=(1-\rho(t))\widehat y^{G_c}(t)
 +\rho(t)\sum_m w_m^{hyb}_{\theta=1}(t)f_{m,a_E}(x_t),
\quad \rho\in\{0.25,0.5,1\}.
\]

其中 $G_c$ 为兼容全局。训练中计算每帧到其他训练炉锚点的最小距离，以每炉等总权重取99%分位Q。查询的
$\min_mD_m(t)>Q$ 时令ρ(t)=0，退回 $G_c$。**这个回退属于blend候选；距离、可靠性、分组等其他策略没有统一附加同一回退。**

所有上述权重均非负且和为1；平滑仍保持这一性质。blend将局部权重乘ρ，总局部权重为ρ，全局权重为1−ρ。

## 5 异构算法组合与实际优化

三个全局算法在训练上下文中产生整炉OOF预测 $P_{va}(t)$。样本权重 $\omega_{v,t}=1/(|T|N_v)$，目标与预测除以同一训练上下文尺度σ。保存的Stacking使用

\[
\min_{w\in\mathbb R^3}\sum_{v\in T}\sum_t\omega_{v,t}
\left[\frac{y_v(t)-\sum_a w_aP_{va}(t)}{\sigma}\right]^2,
\qquad w_a\ge0,\quad\sum_aw_a=1.
\]

SLSQP求解，解析梯度，最多100步、ftol=10⁻¹⁰；求解失败则报错，不默默接受未收敛解。训练元模型的预测来自未见验证炉的基模型。

全局组合门槛是在同一训练上下文OOF上，约束Stacking的整炉等权RMSE小于最佳单算法的0.99倍。门槛通过后才启用算法等权或Stacking，否则两者均退回兼容全局。dual_stack将各算法的“除验证炉外单炉专家等权均值”作为三列OOF输入，独立求权重及门槛，部署时对应各算法专家均值。它不是额外学习一个随状态变化的神经门控。

## 6 从组合候选到Final

对每个外层折，在九个内层留炉验证上重新构造八炉上下文，包括专家可靠性、标准化、锚点、分组、OOF权重与门槛。比较实际`STRATEGIES`列表：global、equal、三温度reliability、四种分组、三温度distance、三温度hybrid、hybrid_ema、三种blend、algorithm_equal、algorithm_stack、dual_stack。J最小时按列表先后打破同分，global排第一。

得到组合分支E后，Final定义为

\[
\eta_{i,g,h}=\mathbf1\{J_{i,g,h}(E)<J_{i,g,h}(G)\},\qquad
\widehat y^{Final}_{i,g,h}=(1-\eta)\widehat y^G_{i,g,h}+\eta\widehat y^E_{i,g,h}.
\]

J相等取G。CO、CO₂及0/15/30秒各自独立选择。纯光谱策略采用相同二分选择，但其G来自纯光谱候选池，E来自纯光谱专家上下文，单独报告。

零提前量：CO为Process-MLP 4折、XGB_F 3折、ET_F 2折、blend_0.25 1折；CO₂为XGB_F 6折、L_P 2折、Process-MLP 1折、blend_0.25 1折。完整60个Final决策及输入角色继承Phase8身份表；本轮计数见[tables/final_branch_counts.csv](tables/final_branch_counts.csv)。因此“研究过模型组合”与“Final每次都用组合”是两种不同描述。

本轮处置：**已有成果，无需重复。** 已有实现已经包含非负和一权重优化、OOF元模型及兼容全局对照，无需再开发一个同形式凸组合实验。
