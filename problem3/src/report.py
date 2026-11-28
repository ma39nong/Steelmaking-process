"""Build Chinese Phase 1 findings directly from saved numerical evidence."""
import csv,json,platform,importlib.metadata,subprocess
from pathlib import Path
import numpy as np
from .io import ROOT,CACHE,CONFIG,sha256,frozen_path,source_rows
from .protocol import loho_folds

def rows(name):return list(csv.DictReader((ROOT/'problem3/results'/f'{name}.csv').open()))
def table(data,columns):
    text='|'+'|'.join(h for k,h in columns)+'|\n|'+'|'.join('---' for _ in columns)+'|\n'
    for r in data:
        vals=[]
        for k,h in columns:
            v=r[k]
            try:
                x=float(v);v='NA' if not np.isfinite(x) else f'{x:.6g}'
            except (ValueError,TypeError):pass
            vals.append(str(v))
        text+='|'+'|'.join(vals)+'|\n'
    return text+'\n'

def run():
    report=ROOT/'problem3/reports';audit=ROOT/'problem3/audit';stats=rows('heat_statistics');gas=rows('gas_statistics');peaks=rows('association_peaks');curves=rows('association_curves');summary=json.loads((ROOT/'problem3/results/analysis_summary.json').read_text());identity=json.loads((audit/'source_audit.json').read_text())
    folds=loho_folds([r['heat_id'] for r in stats]);(audit/'loho_folds.json').write_text(json.dumps(folds,indent=2)+'\n')
    # Describe and hash only actually inspected material; original documents remain outside Git.
    material=[dict(role='English original, all four pages',path=ROOT/'2026 APMCM Problem B.pdf',scope='PDF pages 1-4, especially question 3 and unit definition'),dict(role='historical format reference',path=ROOT/'problem1/final/data/writing/APMCM_university_public_2024.pdf',scope='2024 APMCM handbook competition and submission requirements; not a 2026 rule verification')]
    for year in ['2022','2023','2024','2025']:
        p=next((ROOT/'往年的优秀论文').rglob(year+'年优秀论文/'+year+'年B题优秀论文.pdf'));material.append(dict(role='provided outstanding paper, organization reading',path=p,scope='PDF pages 1-4: abstract, contents, problem analysis; no algorithm performance reused'))
    for which,paths in [('q1',['problem1/final/reports/数据交接与后续问题使用说明.md','problem1/final/delivery/README.md','problem1/final/reports/问题一_中文论文_V4_机制与结果图优化版.md','problem1/final/results/final_summary.csv','data_manifest.csv']),('q2',['problem2/final/reports/数据字典与接口说明.md','problem2/final/reports/数据交接与第三问使用说明.md','problem2/final/reports/实验配置与复现说明.md','problem2/final/reports/第二问最终验收报告.md','problem2/final/reports/问题二_中文论文_正式章节版.md','problem2/src/final_delivery.py','problem2/src/delay_audit.py','problem2/configs/final_analysis.json'])]:
        for rel in paths:material.append(dict(role='frozen '+which,path=frozen_path(which,rel),scope='interface/method/freeze verification; fixed commit '+identity[which+'_commit']))
    for r in material:r['sha256']=sha256(r['path']);r['path']=str(r['path'])
    (audit/'material_reading.json').write_text(json.dumps(material,indent=2,ensure_ascii=False)+'\n')
    env=dict(python=platform.python_version(),dependencies={n:importlib.metadata.version(n) for n in ['numpy','scipy','matplotlib','Pillow','pyxlsb','pandas','pytest']},config_sha256=sha256(ROOT/'problem3/configs/phase1.json'),numerical_storage='correlation summary float32; native correlations and CSV float64; storage precision is not independent experimental evidence',execution_branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip())
    (audit/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    interface=f'''# 前两问接口及数据身份独立审查

审查基于 `origin/main` 的 `{identity['base_commit']}` 初始化第三问。第一问只读提交 `{identity['q1_commit']}`；第二问只读提交 `{identity['q2_commit']}`。未继承 `origin/problem3` 既有研究结果；未修改前两问源码、论文、数据或算法参数。固定快照位于仓库外 `~/.cache/apmcm-b/frozen/q1`、`q2`，通过 `prepare.py` 从指定Git对象物化，不合并前两问分支。

第一问Release为 `{CONFIG['q1_release']}`，数据源提交 `{identity['q1_data_source_commit']}`，打包基准 `{identity['q1_packaging_base_commit']}`。第二问Release为 `{CONFIG['q2_release']}`，当前正式分析配置的历史基准为 `fe52075`，正式接口版本仍是V2。文稿最近提交与数据源提交用途不同，不能只比较提交时间认定数据被修改。

## Release、内部manifest及原始身份

第一问ZIP SHA256：`{identity['q1_release_zip_sha256']}`。外部manifest SHA256：`{identity['q1_release_manifest_sha256']}`。ZIP内manifest与外部manifest JSON完全一致；其登记的{identity['q1_payload_files_verified']}个payload逐文件指纹全部通过。十炉本地正式光谱NPZ与Release清单完全同指纹。当前Git数据清单SHA256为 `8bb89a3a0c57fcd8b6b8a5cc1bfe6ecee92b77c5796b3734353bd64e532290eb`，Release内旧CSV为 `433738026c87bff6027e08eac20c86e8b5958b577b3ce775b5b47761d892561d`；逐单元比较仅附件1的source_file从双扩展名改为单扩展名，全部数据指纹与其他字段相同。该文档身份差别见 `q1_manifest_comparison.json`，不冒称两份CSV逐字节相同。

第二问ZIP SHA256：`{identity['q2_release_zip_sha256']}`。十炉本地正式NPZ与冻结第二问审查所用 `baseline/data` 逐字节相同，baseline又通过冻结提交的 `input_manifest.json` 指纹。对历史Release独立核对57字段×10炉=570项：数组最大绝对差 `{identity['q2_release_max_abs_diff']:.8g}`，小于本轮更严格的绝对1e-10容差；NaN、Infinity及布尔/字符串结构保留。元数据是单独的JSON数值比较，6C02057个别拟合参数最大差 `{identity['q2_metadata_max_abs_diff']:.8g}`，通过冻结源码 `delay_audit.compare_tree` 的rtol=1e-7、atol=1e-8规则。数组容差和元数据容差不能混用。历史ZIP与当前接口还存在整数存储宽度（例如窗口索引int32/int64）及JSON字符串存储长度的差别；逐字段记录两侧dtype并要求形状和数据类型种类一致，整数值精确相等，不能称两者逐字节一致。

原始十炉XLSB逐一SHA256与第一问权威清单一致。附件1本地英文文件名与历史双扩展名只是别名，其SHA256为 `8c73aaefadb9c8d8c3f83b193d9b4583dcfdfb239446c69b7eacd4120820783c`；未使用未补全版本。每炉从XLSB独立读取：Sequence、2047实际波长、完整原始光谱、累计氧耗、CO₂、CO，六项逐点等值检查均通过。未按长度截断或用行号猜测对齐。

## 实际坐标及接口语义

''' + table(stats,[('heat_id','Heat'),('n','Frames'),('duration_s','Duration (s)'),('wavelength_min_nm','Min wavelength (nm)'),('wavelength_max_nm','Max wavelength (nm)')])+'''
全部time与Sequence差×0.5完全一致，单炉起点0；Sequence完整递增，每0.5秒一帧。6B四炉、6C六炉为两套非均匀波长网格，端点分别340.535–1027.963和339.390–1023.303 nm，不能按列号解释为同波长。题面正文约1027.678 nm不替代实际表头1027.963 nm；题面标“浓度”的列按原题紧接表格的定义解释为瞬时体积流量m³/s。

Q1没有heat_id/Sequence显式数组，heat身份由清单、NPZ路径和XLSB数值共同证明，Sequence由XLSB与Q2双重核验。Q1 `raw`为原始counts，`reconstructed`为正式离线修复值，`statistical_repair/invalid/valid/quality/quality_grade/suspected_saturation`按数据字典解释。修复不等于仪器故障，顶码不等于普通缺失。Q1连续双线性接口通过固定版本 `problem1/v3/src/interface.py` 只读查询；本阶段统计在原网格实施以避免人为密采样增大样本数。

Q2 `co_raw/co2_raw`与 `co_clean/co2_clean`分别是原始与清洗标签；`oxygen_cumulative_*`单位m³，`oxygen_flow`是SG31离线导数m³/s，`total_*_emission`为累计m³。窗口级 `delay_*_observed`、`valid_mask`和 `confidence`沿窗口中心；`observed_mask`、`alignment_valid_mask_*`、`time_mapping_*`沿原time。读取模块检查窗口到原时间轴的索引映射、NaN语义、对齐支持和单调性，不填不可辨识时差。模型时差没有独立实测地位。

## 核读资料的限制

原题四页已重新读取，第三问要求在统一时间关系下用光谱预报延迟烟气，并组合不同附件训练模型，不是仅做烟气自回归。原有独立中文翻译文件未找到；本轮以英文原题为准，中文任务定义见主报告及启动指令，不虚构读过现成译本。已核读2022–2025用户提供的B题优秀论文各前四页，借鉴摘要—问题分析—方法—验证组织，不移用其模型结论。2024手册确认历史要求包含英文论文、摘要首页、假设/符号/评价/参考文献、11或12字号、队号与页码和匿名信息；本地没有2026专属完整提交细则，不能把旧截止日期或其他比赛25页要求冒充2026规则。当前仅交中文研究报告，不是参赛提交件。

精确路径、阅读范围与文件指纹见 `material_reading.json`；逐炉身份及570字段检查见 `identity.csv`、`q2_release_field_checks.csv`，JSON差异见 `q2_metadata_differences.json`。所有不一致均解释并保留证据，不静默替换输入。
'''
    (report/'数据与接口审查.md').write_text(interface)
    # Zero-lag band evidence remains descriptive, not a feature selection lock.
    zero=[]
    for g in ['co','co2']:
        for mode in ['raw','detrended','increment']:
            for feature in sorted(set(r['feature'] for r in curves if r['feature'].endswith('nm'))):
                rr=[float(r['r']) for r in curves if r['gas']==g and r['mode']==mode and r['feature']==feature and float(r['lag_s'])==0]
                zero.append(dict(gas=g,mode=mode,feature=feature,median_r=np.median(rr),min_r=min(rr),max_r=max(rr),positive_heats=sum(v>0 for v in rr)))
    with (ROOT/'problem3/results/band_zero_lag_summary.csv').open('w') as f:
        w=csv.DictWriter(f,zero[0].keys(),lineterminator='\n');w.writeheader();w.writerows(zero)
    text=f'''# 第三问 Phase 1 研究报告

本阶段完成十炉数据/接口审查、独立统计与时间关联探索、九篇参考文献及五个代码仓库研究、实时性审查和嵌套留一炉协议。没有训练预测模型、没有确定最终光谱特征/历史长度/提前量、没有进入Phase 2。

## 1. 研究衔接与明确结论

第一问的连续光谱与第二问的连续工艺信号能够可靠衔接：十炉原始数据身份一致，真实时间轴逐点一致，质量及可靠时滞掩码能够独立解释。可靠衔接不意味着离线处理值可直接用于实时预测。工程身份、Release差异及逐项检查见[数据与接口审查](数据与接口审查.md)。

十炉存在明显光谱分布和工况差异。CO的原值关联有较强共同趋势成分；CO₂在去线性趋势后仍存在一致方向的宽波段关联。现有描述统计没有给出跨炉稳定的正向预测提前量，不能锁定统一光谱时延，也不能据此断言光谱没有非线性或历史窗预测价值。下一步应以严格LOHO检验这种价值，而不是把本轮峰值当成确定物理参数。

## 2. 数据规模与质量

十炉共{summary['frames']:,}帧、27,816,683个光谱值，每帧2047通道，采样0.5秒。实际时长387–777秒，775–1555帧；最短6C02057的完整记录时长约为最长6C02059的一半。原始矩阵无非有限值和负值。实际修复{summary['repairs']}点（0.00375%），原始与离线正式矩阵恰在这些点不同；疑似16位顶码{summary['saturation']:,}点（0.05322%），覆盖八炉。

''' + table(stats,[('heat_id','Heat'),('n','Frames'),('duration_s','Duration (s)'),('median_counts','Median (counts)'),('repairs','Repaired nodes'),('saturation','65535 nodes'),('repair_rmse','Raw/reconstructed RMSE (counts)')])+'''
修复集中于6C02058（477点）和6C02057（245点），两炉占全部修复69.22%；6C02058局部最大修复幅度约30507 counts，说明全局修复占比小不能代替局部影响检查。顶码仅是记录尺度信息，真实峰高不可辨识。候选物理谱线、波段积分和因果处理必须携带这一限制。通道均值、方差、10/50/90%分位和动态极差完整保存于 `spectral_statistics.csv`，不只展示挑选通道。

CO原始范围0–63.79 m³/s，逐炉均值25.92–33.63；CO₂范围0–24.55 m³/s，逐炉均值12.49–15.07。原始到清洗值实际改变CO 53点、CO₂ 40点；掩码标记数与数值真正变化数可能不同，报告区分二者。CO单炉清洗RMSE最大0.01647 m³/s，CO₂最大0.004340 m³/s；6C02057和6C02059的CO快速跃变仍被保留，最大原始单步变化分别29.86和32.57 m³/s，不能一律当异常剔除。峰时刻、总变差、最大步变、逐炉修复误差见 `gas_statistics.csv`。

![十炉总览](../figures/F02_ten_heat_overview.png)

图2. 十炉原始光谱带宽平均强度及原始CO/CO₂流量，使用统一真实秒轴，不用最终时长归一化。光谱均值按实际非均匀波长梯形积分除带宽计算。

## 3. 跨炉分布及工况

逐炉光谱均值约4059–11373 counts，差约2.8倍；全谱波长积分平均亮度的均值约3960–11183 counts。共同波长区间上平均谱夹角0.589–14.157度，最接近的一对是6C02059/6C02060；6C02057相对多个炉次有显著形状与采样时长差异，6C02058的时间亮度CV为0.968，明显高于多数炉次的约0.47–0.65。两套网格与幅度/谱形变化支持后续同时比较保留绝对强度和单帧谱形表示；不能只用整炉归一化消除差异。

累计供氧增量3306.63–3601.39 m³，尽管总量接近，6C02057平均氧枪流量9.145 m³/s，其余炉约4.587–5.068，说明它在较短时间内达到近似总量。SG31是离线估计，以上是工况诊断，不是在线真实瞬时流量标签。谱夹角及亮度Wasserstein距离完整矩阵见 `distribution_distances.csv`；相似炉只作为后续迁移试验假设，本轮没有聚类或冻结分组，也不能凭炉号推断转炉、钢种或标定配置。

![分布差异](../figures/F03_cross_heat_distribution.png)

图3. 两组实际波长网格的平均谱及十炉的形状和亮度分布。夹角先在共同物理nm网格内计算，幅度由经验分布另行比较；两者不混作一个未经验证的工况距离。

## 4. 光谱与烟气的时间关系

计算 `corr(S(t,lambda),q_g(t+tau))`，tau正值表示当前光谱对应未来测量烟气；搜索±120秒、1秒步长，每个偏移仅使用重叠的真实样本并重新居中。先在每炉2047原通道计算，再映射到共同2nm网格作十炉等权有符号汇总。单帧同波段积分、全谱平均亮度和“通道相关系数平均”均单独保存；后者不等于前者。

零偏移CO在450–550 nm原值相关的十炉中位数0.3680、十炉均为正；线性去趋势后中位数0.1059、仅五炉为正。550–650 nm也由0.3495降至0.0752。由此判定：原值相关明显受共同过程趋势影响，不能直接用其峰来解释传输机制。

CO₂在650–750 nm的原值中位数0.2713，去趋势后0.2519，仍为十炉同正方向；850–950 nm去趋势后为0.2525，九炉为正。CO₂的宽带统计关联不能全部归结为一次线性趋势。去线性趋势只移除指定线性成分，没有去掉所有非平稳性和共同非线性趋势；这仍是关联证据，不是因果识别。

''' + table([r for r in zero if r['feature'] in ['450-550nm','650-750nm','850-950nm']],[('gas','Gas'),('mode','Analysis'),('feature','Band'),('median_r','Median r at zero lag'),('positive_heats','Positive heats')])+'''
0.5秒亮度增量与烟气增量在搜索内的最大绝对相关中位数仅CO 0.0843、CO₂ 0.0637；所有70个炉次×波段的气体内组合均未通过探索性峰诊断阈值。5秒不重叠增量峰值绝对相关中位数为CO 0.1253、CO₂ 0.1229；15秒为0.2489、0.1829。粗尺度相关有所增强，但样本更少且仍是搜索最大值，不能当作独立显著性或已确认预测提前量。

![时间关系](../figures/F04_time_relationship.png)

图4. 首个附件6B03205与去趋势亮度—CO₂关联最强的6C02059作为弱/强描述性对照。左图保持原始时间不人工移位，整炉z分数仅便于展示；右图给出完整正负偏移曲线，选择强例是事后描述性选择，不用于模型验证。

全谱亮度CO原值绝对相关峰有六炉命中+120秒边界；CO₂有三炉命中+120秒。去趋势后亮度CO仅6B03206与6C02059出现满足显示规则的候选，分别119秒/r=0.3887与0秒/r=0.4632，前者紧靠搜索上界；CO₂候选为6B03206（-3秒/r=0.3653）、6C02059（1秒/r=0.5730）、6C02060（12秒/r=0.3623），其余弱、多峰或宽峰。CO₂的零附近候选显然不构成统一正传输时延。

三段炉内稳定性检查进一步否定从一个全局峰指定整炉物理时延：例如6C02059去趋势亮度—CO₂在前三段的峰为9、21、1秒，第二段r=-0.0848、很弱，首尾为正且强度不同。不同段的背景和主动态不能由全炉单一峰充分概括。所有候选、平台宽、竞争差与边界状态见 `association_peaks.csv`，原曲线见 `association_curves.csv`，分段见 `temporal_blocks.csv`。

![波长与偏移](../figures/F05_wavelength_lag.png)

图5. 两气体的逐波长—偏移相关，比较原值、线性去趋势与增量。颜色为十炉有符号中位数；完整逐炉结果、四分位数和正号覆盖率保存在 `wavelength_lag_summary.npz`。为了保存每个色块为可编辑矢量，图中每隔3个共同网格位置显示一个采样（6 nm与3秒）；数值摘要仍完整保存2 nm与1秒网格，不影响全部原通道分析。图上弱增量结构如实保留，不单独放大色标制造强关联。

![候选稳定性](../figures/F06_peak_stability.png)

图6. 十炉亮度相关与通道平均相关的绝对峰位置，比较原值与去趋势。空心点标示至少一项弱/宽/竞争/边界问题；实心点只表示通过描述性显示规则，不代表可靠时延。峰的相关符号及完整诊断由CSV保留。

采用第二问清洗标签或第一问离线重构会改变局部弱峰的排序，敏感性结果保存在 `sensitivity.csv`。不能因总体清洗改变量小就认为峰位置稳健，也不能挑选处理方式获得更好对齐。七波段原值的主峰位置在这两种处理对照中均未改变；原值峰相关的最大绝对变化分别约5.55e-5（清洗标签）和7.95e-4（离线修复）。去趋势的弱/多峰情形和增量峰则更敏感，增量峰位置最多分别改变126秒和37秒；这说明弱峰排序不能作为时差标签。本轮没有估计统计显著性、物理传播速度、统一时滞函数或预测准确率。

## 5. 第二问时滞的适用性

CO有13/2241、CO₂有11/2241个V2算法合格窗口，合计24/4482；它们是氧枪—烟气响应证据，窗口彼此可能重叠，不是24个独立物理事件。最大逐炉原时间轴观测覆盖仅6C02057的CO₂为5/775=0.6452%，不是4.67%的窗口比例。两种覆盖率不能混称完整时间覆盖。

这些结果可参考历史时移量级、展示有效支持位置并构造“Q2先验/不使用先验”的对照，但不足以为每炉提供光谱时差。未辨识时差NaN原样保留，不填0；`delay_model`是离线推断，不作伪实测标签；confidence不解释为概率。第三问不会重新开发第二问时滞算法，也不会用测试炉气体重估实时输入参数。

## 6. 方法与下一阶段路线

[文献研究](../references/研究笔记.md)核读九篇：R02、R03、R05、R07、R08已取得全文；R01、R04、R06、R09有摘要/节选及部分配套源码研究，全文缺口保留。五个公开仓库均固定提交、记录源码指纹和许可；两个MIT，其余未发现LICENSE，均只读参考、未复制代码、未训练复现。

优先路线是：①基于真实nm坐标构造低维波段/候选谱线与全谱PCA/PLS表达，检验绝对亮度与谱形作用；②在训练折内比较零提前量、有限固定提前量、分气体提前量和短历史窗，暂不拟合统一动态时滞；③以按炉内层选择避免高维筛选自由度吞噬仅十炉证据。iPLS和窗内FFT为受控候选；VTR先降维再评估必要性，TDPCM保留为少量波段稳定性诊断，TCN待简模证明确有历史信息增益再试。模型组合在后续按迁移矩阵比较统一、等权、分组与因果门控，不套用MoLE日历时间路由。

候选谱线身份、物理解释及最佳时间关系均不在本轮锁定。R01/R02已覆盖光谱—时间对齐—预测/集成框架，后续新增贡献须体现在双气体瞬时目标、真实可部署处理和严格未见炉验证等具体证据，不能声称整个思路无人做过。

## 7. 验证协议、实时性与未解决问题

[实验协议与泄漏审查](实验协议与泄漏审查.md)逐项覆盖整炉补全、双向插值、中心平滑、整炉异常识别/归一化、第二问烟气重构/时滞、最终进度、测试炉特征选择。十轮外层LOHO及每轮九个内层按炉验证已写入 `audit/loho_folds.json`。尚未训练模型，因此没有MAE/RMSE泛化成绩或正式组合模型。

尚需解决：因果异常处理与截顶不确定性；两套实际波长网格的一致表示及谱线校准；弱/非平稳时间关系在预测中的作用；只有十炉导致的选择偏差；原始与清洗目标的评价差别；四篇无法取得全文的细节；2026专属提交细则及既有中文译本未在本地找到。以上缺口均不以假造结果补齐。本轮以代码、真实统计、六组图、方法笔记和可执行测试形成下一阶段可审查基础。

复现入口见[README](../README.md)。图注集中在[图表说明](图表说明.md)，本报告图片下方文字可编辑。当前只完成Phase 1并等待审查，不自动进入Phase 2，也不推送远端。
'''
    (report/'Phase1研究报告.md').write_text(text)
    (report/'图表说明.md').write_text('''# Phase 1图表索引与独立图注

全部图在7.2英寸宽度下设计；英文与数字使用严格核验的真实Times New Roman，常规/粗体/斜体从冻结第二问共享配置读取。每图PNG为320dpi，SVG文字可编辑，PDF嵌入字体。PDF字体检查见同名 `_fonts.txt`；`font_audit.json`记录字体路径和指纹，未提交字体文件。允许配置的STIX数学符号回退未在本轮图中使用。整图图题不烧录；各子图标题在上方居中。唯一版宽检查拼页为 `figures/layout_preview.png`。

|图|研究目的/独立图注|真实数据与脚本|
|---|---|---|
|F01_framework|冻结两问接口、当前描述证据与后续候选研究的联系；不把未训练候选标成正式模型|固定接口文档；`src/figures.py`|
|F02_ten_heat_overview|十炉原始宽带亮度与CO/CO₂流量，统一物理秒轴；亮度为实际波长积分除带宽，气体m³/s|Q1 raw、Q2 co_raw/co2_raw，`research/cache/*_plot.npz`（重算缓存，不提交）|
|F03_cross_heat_distribution|两网格平均谱、共同nm区间谱夹角及亮度经验分布，区分形状与幅度|`results/distribution_summary.npz`、`distribution_distances.csv`、`spectral_statistics.csv`|
|F04_time_relationship|6B03205固定首例与去趋势CO₂关联最强的6C02059；原始时序不人为移位，CCF全搜索区间公开；z分数只为离线展示|`association_curves.csv`及每炉绘图缓存；强例选择事后且已披露|
|F05_wavelength_lag|十炉有符号相关中位数，对比原值、去线性趋势及0.5秒增量；正偏移对应未来测量气体；每隔3个共同网格位置取样显示（6 nm、3秒），色块为可编辑矢量|`wavelength_lag_summary.npz`包含逐炉r、四分位、正向比例；原通道计算在分析缓存|
|F06_peak_stability|亮度与通道平均相关的逐炉绝对峰；空心标示弱/宽/多峰或边界，实心仅为描述候选；面积表示绝对相关强度|`association_peaks.csv`；平台宽/竞争差/符号保留CSV|

数值分析入口为 `src/explore.py`，绘图入口为 `src/figures.py`，参数见 `configs/phase1.json`。同名三种格式是一套正式探索成果；不保存平行样式目录或重复局部截图。图5的相关数值摘要采用float32存储以控制文件体积，分析CSV和原通道缓存使用float64；最大存储舍入量级约3e-8，不改变图形解释或数值结论。
''')

if __name__=='__main__':run()
