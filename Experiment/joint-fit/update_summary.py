"""Attach V2 sensitivity checks and future-sample predictions to the offline report."""

import argparse
import base64
import csv
from html import escape
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from evaluate import write
from transport import WL, load
from update import STARTS, model, state, v1


def probes(out):
    # Revisit high-disagreement designs from V1; use exactly the same rays across all solutions.
    samples={}
    for ink,h in [('K',2),('K',5),('K',10),('K',20),('M',180),('E',50),('E',200)]:
        name=f'{ink}{h}'
        layers=[dict(count=h,fractions={ink:1})]
        if ink=='K':
            name+='/W360'
            layers.append(dict(count=360,fractions={'W':1}))
        samples[name]=dict(layers=layers,backing='air')
    _,_,rho=load(expanded=True)
    engine=model(samples,rho)
    rows=[]
    for version in ('V1','V2'):
        estimates=[]
        for label in STARTS:
            p,g=v1(label) if version=='V1' else state(out,label)
            estimates.append(engine.simulate(p,g,262144,90133421).T*100)
        for i,name in enumerate(samples):
            if name.startswith('E') and version=='V1':continue
            for w,v in zip(WL,np.stack(estimates)[:,i].T,strict=True):
                rows.append(dict(recipe=name,version=version,wavelength_nm=w,min_pct=min(v),max_pct=max(v),
                                 **dict(zip(STARTS,v))))
    write(out/'probes.csv',rows)
    return rows


def table(cols, rows):
    return ('<div class="table-wrap"><table><thead><tr>'+''.join(f'<th>{escape(c)}</th>' for c in cols)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(v))}</td>' for v in r)+'</tr>' for r in rows)+'</tbody></table></div>')


def bundle(out):
    def pic(stem):
        data=base64.b64encode((out/f'{stem}.png').read_bytes()).decode()
        return f'<img style="display:block;width:100%;height:auto;margin:16px auto" alt="{stem}" src="data:image/png;base64,{data}">'
    def rows(file):
        with (out/file).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    checks={(r['run'],r['group']):r for r in rows('comparison.csv')}
    def rmse(key,group):return f"{float(checks[key,group]['rmse_pp']):.3f}"
    d=np.load(out/'diagnostics.npz')
    data=np.load(out/'fit.npz')
    loss=(data['after']-data['measured'])**2
    frac=loss[data['cohort']=='E'].sum()/loss.sum()
    old_rank, rank=d['old_rank'],d['rank']
    probe_rows=probes(out)
    conditions=[]
    for key,title in [('main','V2 主解'),('low','初值 B'),('high','初值 C'),('flat','初值 D'),('g50','固定 g=0.5'),
                      ('g75','固定 g=0.75'),('gV1','固定 V1 的 g'),('unregularized','无光谱平滑'),('absorption','E 仅吸收、不散射'),
                      ('locked','冻结 V1 的 CMYW 和 g'),('thick','新增样品改用 540 层白底')]:
        conditions.append([title,f"{float(checks[key,'all']['g']):.4f}",
            *[rmse(key,t) for t in ['old32','newK','newE','common','all']]])
    predictions=[]
    for name,w in [('K2/W360',550),('K5/W360',550),('K10/W360',550),('M180',660),('E50',550),('E200',550)]:
        p={r['version']:f"{r['min_pct']:.2f} – {r['max_pct']:.2f}%" for r in probe_rows if r['recipe']==name and r['wavelength_nm']==w}
        predictions.append([name,str(w)+' nm',p.get('V1','无透明参数'),p['V2']])
    html=f'''<section class="panel" id="experiment"><h2>加入 9 个样品后，哪些预测变得更可靠？</h2>
    <p>V1 从未拟合这 9 个样品。V2 用 41 个样品联合拟合 6 种树脂；另对新增样品逐一留出完整光谱，每次只用其余 40 行重新求解。所有 RMSE 均为反射率百分点。</p>
    {pic('update')}
    <p><b>黑墨：</b>V1 在 5 个新增厚度上的 RMSE 为 {rmse('v1_control','newK')}，V2 回查为 {rmse('main','newK')}，逐厚度留一为 {rmse('leave_one_thickness_out','newK')}。若保持现有 CMYW 和 g，只更新黑墨，黑覆白回查为 {rmse('locked','newK')}，其余非黑色旧样品不变。</p>
    <p><b>透明：</b>只有 4 个厚度，却贡献了全体残差平方和的 {frac:.1%}。20 层实测在 700 nm 比原 360 层裸白高 14.79 个百分点。保留所有原始读数。不同批次白底、接触状态、口径边缘损失、表面或荧光都值得检查，不能把偏差简单归为透明墨的吸收。</p>
    <h3>对照实验 · 各组重新拟合后的光谱 RMSE</h3>
    {table(['条件','全局 g','原 32','黑覆白 5','透明覆白 4','非 E 共 37','全部 41'],conditions)}
    <p>同条件复算 V1 在非透明 37 个样品上为 {rmse('v1_control','common')}。全量主解从发布的 V1 参数出发，不按误差事后挑选。默认用每层 14 µm、下方空气、白底 360 层。最后一行只改变新增九行白底并重新拟合；540 层是另一种 J850 备选制样记录，并非已核实的实物。若使用 J55 或不同白墨，应重新定义层厚和材料。</p>
    <p>V2 采用法线反向路径、漫照明、Sellmeier 色散与公共随机数有限差分。优化非负移位对数坐标下的 σa 和 σs′=(1−g)σs，渲染与导出前还原为 σs。所有树脂共用一个 g，允许范围 −0.9 到 0.9，不含荧光。每点用 8 组独立种子 × 65,536 条路径复算，MC 标准误中位数 {float(checks['main','all']['median_mc_se_pp']):.3f}，P95 为 {float(checks['main','all']['p95_mc_se_pp']):.3f}。没有重复测量，不能据此给出仪器或参数的 95% 置信区间。</p>
    </section><section class="panel" id="uncertainty"><h2>可辨识性与补测建议</h2>
    <p>在同一个 V2 解、固定 g、同一参数尺度和噪声阈值下，只改变雅可比矩阵的样品行数。有效秩中位数从 {np.median(old_rank):.0f} 增至 {np.median(rank):.0f}，范围为 {rank.min()}–{rank.max()} / 12。这里数的是局部参数方向，并非已经唯一确定的材料常数。</p>
    <details><summary>展开六种材料的原始吸收、散射系数与四解范围</summary>{pic('parameters')}</details>
    <details><summary>展开各波段奇异值与有效秩</summary>{pic('identifiability')}<p>步长 0.08，8 组独立估计；阈值为每组相对均值的谱范数偏差的均方根 × 2/√7。步长减半后雅可比相对 Frobenius 范数差的中位数为 {np.median(d['step_drift']):.2%}。</p></details>
    <h3>多初值预测的最小–最大值 · 不是置信区间</h3>
    {table(['样品（测量面在前）','波长','V1 四组解','V2 四组解'],predictions)}
    <p>预测条件为底部空气。每种解、每波段 262,144 条路径；V2 已用到 K10/W360。K5/W360 和 M180 仍是未测样品。E50、E200 指纯透明片，并非透明覆白。</p>
    <p><b>建议：</b>先核对机器、材料和白底厚度。优先复测同批白底及 E20、E50，补 E0、E10；尽量用同批共底的 0/10/20/30/40/50 层重复件，每档至少 3 个位置、5 次独立放置，测量面和口径一致。再测 50×50 mm 纯 E 50、200 层，分别置于空气和高反板上，有条件加测准直与总透射。薄黑可补 2、5 层覆白，另测 180 层纯 M 的两种衬底。</p></section>'''
    base=(out/'report.html').read_text(encoding='utf8')
    base=base.replace('<a href="#samples">逐样品对照</a>', '<a href="#samples">逐样品对照</a><a href="#experiment">控制实验</a><a href="#uncertainty">不确定性</a>')
    base=base.replace('</style>','details{margin:14px 0}summary{cursor:pointer;color:var(--teal)}#experiment p,#uncertainty p{margin:14px 0}#experiment h3,#uncertainty h3{margin:18px 0 8px}#experiment .table-wrap,#uncertainty .table-wrap{overflow:auto}</style>')
    marker='<section class="panel" id="guide">'
    if marker not in base:raise RuntimeError('Missing report guide')
    (out/'index.html').write_text(base.replace(marker,html+marker),encoding='utf8')
    with ZipFile(out/'results.zip','w',compression=ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.suffix in ('.csv','.png','.npz','.json') or f.name=='index.html':
                z.write(f,f.relative_to(out))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    bundle(parser.parse_args().root)
