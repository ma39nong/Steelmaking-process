"""Package the actual Q3 inputs through Phase7, without changing source data."""
import csv
import datetime
import hashlib
import io
import json
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from .io import ROOT, load_heat, sha256
from problem3.continuous.src.common import CACHE, fingerprint_sources

OUT=ROOT/'problem3/delivery'
PREFIX='problem3-used-data'

READER='''"""Load one heat from this unpacked dataset. Requires NumPy only."""
from pathlib import Path
import argparse
import numpy as np

def load_heat(heat, root=None):
    root=Path(root) if root else Path(__file__).resolve().parent
    files={'q1':root/'interfaces/q1'/f'{heat}_interface.npz',
           'q2':root/'interfaces/q2'/f'{heat}_q2_processed.npz',
           'features':root/'features/continuous'/f'{heat}.npz',
           'components':root/'features/spectral_components'/f'{heat}_spectral.npz'}
    result={}
    for name,path in files.items():
        with np.load(path,allow_pickle=False) as z:result[name]={k:z[k] for k in z.files}
    return result

def training_arrays(heat, feature='hist5', horizon_s=0, gas='co', root=None):
    z=load_heat(heat,root)['features']
    column=2*[0,15,30].index(horizon_s)+['co','co2'].index(gas)
    return z[feature][z['idx']],z['y'][:,column],z['time_axis'][z['idx']]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--heat',default='6B03205');p.add_argument('--root')
    a=p.parse_args();z=load_heat(a.heat,a.root)
    print('Heat:',a.heat,'raw spectrum:',z['q1']['raw'].shape)
    X,y,t=training_arrays(a.heat,root=a.root)
    print('hist5 X:',X.shape,'CO(h=0) y:',y.shape,'source time:',(t[0],t[-1]))
'''

VERIFIER='''"""Verify every payload and manifest using SHA256SUMS; Python standard library only."""
from pathlib import Path
import hashlib

root=Path(__file__).resolve().parent
count=0
for line in (root/'SHA256SUMS').read_text().splitlines():
    expected,name=line.split('  ',1)
    p=root/name;h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    if h.hexdigest()!=expected:raise SystemExit('CHECK FAILED: '+name)
    count+=1
print('All',count,'files passed SHA256 verification.')
'''

README='''# 第三问实际使用数据包（截至Phase 7）

本包保存十炉第三问的实际数据来源与当前特征。数据由前两问正式接口继承；第三问另行构造同帧波长统一、因果工艺特征、历史特征及未来目标。

## 目录

- `raw/`：原题十个XLSB附件，按原文件名保存。
- `interfaces/q1/`：十个第一问正式光谱接口NPZ，原始/离线重构光谱、实际波长、时间和质量掩码均保留。
- `interfaces/q2/`：十个第二问正式接口NPZ，原始/清洗烟气、累计氧耗、异常掩码、窗口时滞与时间映射均保留。
- `features/continuous/`：第三问当前实际训练缓存，每炉一个NPZ，与本机原缓存逐字节一致。
- `features/spectral_components/`：Phase6分解、Phase7条件残差实验读取的光谱分量，每炉一个NPZ。
- `heat_summary.csv`：各炉原始帧数、共同样本数、时间范围和原始网格范围。
- `data_schema.json`：所有NPZ字段的形状、dtype及核心字段说明。
- `dataset.json`：可移植路径、炉次列表和目标列顺序。
- `provenance/`：原数据审查、原缓存指针、最近实验协议及登记记录。
- `manifest.json`、`SHA256SUMS`：全部有效载荷的来源、字节数和SHA256。

十炉合计13,589帧，每0.5秒一帧，每帧2047个光谱通道。共同预测源范围合计11,799帧。原始波长网格有6B、6C两类；`q1/wavelength`是各炉实际波长，`features/continuous/full`使用共同2047点网格340.535—1023.303 nm。

## 正确读取训练样本

在解压得到的`problem3-used-data`目录执行：

```bash
python verify_data.py
python read_data.py --heat 6B03205
```

校验脚本只依赖Python标准库；读取NPZ需要NumPy。也可直接导入：

```python
from read_data import load_heat, training_arrays
z = load_heat('6B03205')
S = z['q1']['raw']                  # N × 2047，原始波长网格光谱
X, y, t = training_arrays('6B03205', feature='hist5', horizon_s=0, gas='co')
# X: 1300 × 264；y: 1300；t: 1300个源时刻
```

关键索引关系：`features/continuous`内`hist5`等特征有N行，而`y/clean/bad/rapid`已经只有M个共同源样本。训练时必须取`X = z['hist5'][z['idx']]`，再配`y = z['y'][:, j]`；不要对y再次使用idx。

`y`列顺序固定为`CO@0s, CO2@0s, CO@15s, CO2@15s, CO@30s, CO2@30s`。它保存原始观测；`clean`是同位置清洗标签，`bad`是同位置异常标记。CO/CO₂按题面及正式接口解释为瞬时体积流量m³/s，累计氧耗单位m³。

`full`是共同网格上的原始光谱，`raw`这个缓存字段实际是28维波段统计特征，二者需要区分；原始2047维强度另见`q1/raw`。`shape_bright`为66维，`hist5/hist20/hist60`均为264维历史统计表达；历史窗口前部的NaN是窗口尚未形成，正式训练idx已避开。

`time_oxygen`五列为`[t/600,(t/600)^2,(t/600)^3,V/3500,(V/3500)^2]`。`process`再加10秒及2秒左侧氧耗差分（均除以10），共七列。Phase7固定hist5加工艺对照按列拼接：`np.column_stack([z['hist5'],z['time_oxygen']])[z['idx']]`，得到269维。

谱分量的行与原始N帧对应，背景形状、峰占比和峰背景比各64维；使用当前样本时也取相同idx。网格域只由原始波长元信息识别。

所有源NPZ/XLSB均按原文件字节封装，未重新保存或改变数据。`provenance/data_current.original.json`保留原机器绝对路径以供追溯；便携读取使用`dataset.json`和本包相对路径。训练归一化及模型选择需在训练炉内部进行。本包中原始与离线清洗/重构字段并存，当前主训练光谱和主评价烟气使用原始字段。
'''

def encoded(obj):return (json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()

def run():
    OUT.mkdir(exist_ok=True)
    fingerprints=fingerprint_sources()
    source=json.loads((ROOT/'problem3/audit/source_audit.json').read_text())
    current=json.loads((CACHE/'data_current.json').read_text())
    payload={};schemas={};summaries=[]
    def add(name,path):
        path=Path(path);assert path.is_file();payload[name]=path
    for r in source['records']:
        h=r['heat_id'];q1,q2=load_heat(h)
        paths={'q1':ROOT/f'problem1/final/data/{h}_interface.npz',
               'q2':ROOT/f'problem2/final/data/{h}_q2_processed.npz',
               'features':Path(current['folder'])/f'{h}.npz',
               'components':CACHE/'phase6'/f'{h}_spectral.npz'}
        names={'q1':f'interfaces/q1/{h}_interface.npz','q2':f'interfaces/q2/{h}_q2_processed.npz','features':f'features/continuous/{h}.npz','components':f'features/spectral_components/{h}_spectral.npz'}
        add('raw/'+Path(r['raw_path']).name,ROOT/r['raw_path'])
        with np.load(paths['features'],allow_pickle=False) as z:
            assert np.array_equal(z['time_axis'],q2['time'])
            assert np.array_equal(z['oxygen_raw'],q2['oxygen_cumulative_raw'])
            idx=z['idx'];assert len(idx)==len(q2['time'])-179
            for k,tau in enumerate([0,15,30]):
                for j,g in enumerate(['co','co2']):
                    target=idx+int(tau/.5);column=2*k+j
                    assert np.array_equal(z['y'][:,column],q2[g+'_raw'][target])
                    assert np.array_equal(z['clean'][:,column],q2[g+'_clean'][target])
                    assert np.array_equal(z['bad'][:,column],q2['outlier_'+g][target])
            summaries.append(dict(heat_id=h,raw_frames=len(q2['time']),common_samples=len(idx),first_time_s=float(q2['time'][0]),last_time_s=float(q2['time'][-1]),first_source_s=float(q2['time'][idx[0]]),last_source_s=float(q2['time'][idx[-1]]),native_first_nm=float(q1['wavelength'][0]),native_last_nm=float(q1['wavelength'][-1]),channels=len(q1['wavelength'])))
        for kind,path in paths.items():
            add(names[kind],path)
            with np.load(path,allow_pickle=False) as z:
                schemas[names[kind]]={key:dict(shape=list(z[key].shape),dtype=str(z[key].dtype)) for key in z.files}
        print('Validated data and schema',h,flush=True)
    for name,path in [('source_audit.json',ROOT/'problem3/audit/source_audit.json'),('data_current.original.json',CACHE/'data_current.json'),('phase7_protocol.json',ROOT/'problem3/phase7/configs/protocol.json'),('phase7_registration.json',ROOT/'problem3/phase7/audit/registration.json')]:add('provenance/'+name,path)
    payload['README.md']=README.encode();payload['read_data.py']=READER.encode();payload['verify_data.py']=VERIFIER.encode()
    payload['data_schema.json']=encoded(dict(note='Shapes refer to actual stored arrays. Continuous-cache features have N rows; y/clean/bad/rapid have M rows selected by idx. See README.',files=schemas))
    stream=io.StringIO();writer=csv.DictWriter(stream,summaries[0].keys(),lineterminator='\n');writer.writeheader();writer.writerows(summaries);payload['heat_summary.csv']=stream.getvalue().encode()
    payload['dataset.json']=encoded(dict(heats=[r['heat_id'] for r in source['records']],q1='interfaces/q1/{heat}_interface.npz',q2='interfaces/q2/{heat}_q2_processed.npz',features='features/continuous/{heat}.npz',components='features/spectral_components/{heat}_spectral.npz',common_grid_nm=dict(first=340.535,last=1023.303,points=2047),target_columns=['CO@0s','CO2@0s','CO@15s','CO2@15s','CO@30s','CO2@30s'],sample_interval_s=.5,feature_cache_tag=current['tag']))
    entries=[]
    for name,value in sorted(payload.items()):
        entries.append(dict(path=name,bytes=value.stat().st_size if isinstance(value,Path) else len(value),sha256=sha256(value) if isinstance(value,Path) else hashlib.sha256(value).hexdigest(),source=str(value.relative_to(ROOT)) if isinstance(value,Path) else 'generated package documentation'))
    manifest=dict(dataset='APMCM-B Problem3 actual used data through Phase7',research_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),heats=10,raw_frames=sum(r['raw_frames'] for r in summaries),common_source_samples=sum(r['common_samples'] for r in summaries),source_fingerprints=fingerprints,source_data_unchanged=True,files=entries)
    payload['manifest.json']=encoded(manifest)
    payload['SHA256SUMS']=(''.join(f"{r['sha256']}  {r['path']}\n" for r in entries)+hashlib.sha256(payload['manifest.json']).hexdigest()+'  manifest.json\n').encode()
    archive=OUT/'problem3-used-data.zip';temporary=archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as zipout:
        for name,value in sorted(payload.items()):
            info=zipfile.ZipInfo(PREFIX+'/'+name,date_time=(2026,11,29,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o644<<16;info._compresslevel=6
            with zipout.open(info,'w',force_zip64=True) as target:
                if isinstance(value,Path):
                    with value.open('rb') as f:
                        for block in iter(lambda:f.read(1024*1024),b''):target.write(block)
                else:target.write(value)
            print('Packed',name,flush=True)
    # Read back every member, checking CRC plus independent SHA256.
    expected={r['path']:r['sha256'] for r in entries}
    expected['manifest.json']=hashlib.sha256(payload['manifest.json']).hexdigest()
    expected['SHA256SUMS']=hashlib.sha256(payload['SHA256SUMS']).hexdigest()
    with zipfile.ZipFile(temporary) as zipped:
        assert len(zipped.namelist())==len(expected)
        for name,digest in expected.items():
            h=hashlib.sha256()
            with zipped.open(PREFIX+'/'+name) as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            assert h.hexdigest()==digest,name
        with zipped.open(PREFIX+'/features/continuous/6B03205.npz') as f:
            with np.load(io.BytesIO(f.read()),allow_pickle=False) as z:assert z['hist5'][z['idx']].shape==(1300,264)
    assert fingerprint_sources()==fingerprints
    os.replace(temporary,archive)
    archive_hash=sha256(archive)
    (OUT/'problem3-used-data.zip.sha256').write_text(archive_hash+'  '+archive.name+'\n')
    (OUT/'manifest.json').write_bytes(payload['manifest.json'])
    (OUT/'README.md').write_text('# 第三问数据交付\n\n本机压缩包：`problem3-used-data.zip`。内容为十炉原始附件、前两问正式接口、当前第三问训练特征和Phase6光谱分量，并附独立读取/校验脚本。\n\n已发布版本：[GitHub Release](https://github.com/ma39nong/Steelmaking-process/releases/tag/problem3-used-data-v1)。压缩包以Release附件分发，Git文件历史仅记录打包脚本、来源清单、校验及发布信息。\n\n复建命令：`python -m problem3.src.package_data`（使用既有第三问环境及本机数据）。新构建的精确字节与校验值以本机清单为准，已发布附件信息见`release.json`。\n')
    result=dict(archive=archive.name,bytes=archive.stat().st_size,sha256=archive_hash,archive_members=len(expected),data_files=50,heats=10,raw_frames=manifest['raw_frames'],common_source_samples=manifest['common_source_samples'],all_member_sha256_and_crc_passed=True,training_sample_readback_passed=True,source_fingerprints_unchanged=True)
    (OUT/'verification.json').write_bytes(encoded(result));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':run()
