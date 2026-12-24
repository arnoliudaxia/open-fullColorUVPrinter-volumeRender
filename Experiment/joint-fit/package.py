"""Make the single-file analysis report and the separate, prospective coupon list."""
import argparse
import base64
import csv
from html import escape
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate import STARTS, state, write
from transport import WL, INKS


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def shopping_list():
    rows = []
    def add(batch, code, layers, goal, pair=True):
        count = sum(x[0] for x in layers)
        desc = ' / '.join(f'{formula} × {k}' for k,formula in layers)
        rows.append(dict(id=code,priority=batch,xy_mm='50×50',top_to_bottom=desc,total_layers=count,
                         thickness_mm=round(.014*count,3),backing='空气＋高反板（同一片分别测）' if pair else '空气',purpose=goal))
    add('A','W-ref',[(360,'W')],'同批白底基准',False)
    for h in (2,5,12,25):
        add('A',f'K{h}-W360',[(h,'K'),(360,'W')],'确定黑墨消光尺度，优先 5 层',False)
    for h in (50,180):
        add('A',f'M{h}',[(h,'M')],'区分品红长波散射候选解')
    for h in (50,200,714):
        add('A',f'E{h}',[(h,'E')],'首次约束透明树脂；尽量加测透射光谱')
    for h in (10,25,50,75,90):
        add('B',f'C{h}W{100-h}-mix',[(100,f'({h}% C + {100-h}% W)')],'逐层均匀混合，50% 为独立复件，核对非线性和配比')
    for a,b in [('C','W'),('W','C')]:
        add('B',f'{a}50-{b}50',[(50,a),(50,b)],'与半蓝半白的总用量一致，仅改变空间分布')
    for h in (2,5):
        add('B',f'Y{h}-W360',[(h,'Y'),(360,'W')],'短波尚未饱和时约束黄色吸收',False)
    for ink,h in [('Y',50),('C',20),('W',20)]:
        add('B',f'{ink}{h}',[(h,ink)],'改变背面条件；薄片可在测量区外加支撑框')
    for m in ('C','K'):
        add('C',f'{m}10E90-mix',[(100,f'(10% {m} + 90% E)')],'纯 E 测完后，检验透明稀释与混合假设')
    return rows


def screen_figure(root):
    data = np.load(root/'candidate_predictions.npz')
    color = ['#006F69','#D15B28','#7256BF','#2B86BE']
    scale=2
    im=Image.new('RGB',(1600*scale,820*scale),'white')
    draw=ImageDraw.Draw(im)
    def label(x,y,t,size=25,c='#163347',a='lm',b=False):
        f=ImageFont.truetype('NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',size*scale,index=2)
        draw.text((x*scale,y*scale),t,fill=c,font=f,anchor=a)
    def line(coords,c,w):
        draw.line([(x*scale,y*scale) for x,y in coords],c,width=w*scale,joint='curve')
    label(56,60,'优先补测：让不同的拟合解给出明显不同的预测',40,b=True)
    label(1544,60,'正视反射率（%） · 尚未实测',24,'#536c7f','rm')
    for i,name in enumerate(['原参数初始化（主解）','0.4 倍初值','2.5 倍初值','各墨逐系数中位数初值']):
        x=[60,521,829,1110][i]
        line([(x,130),(x+54,130)],color[i],4);label(x+68,130,name,24,color[i])
    for j,(name,title,wave) in enumerate([('K5 / W360','5 层黑 / 360 层白 · 空气底',550),('M180 (air)','180 层纯品红 · 空气底',660)]):
        x0=105+j*780;y0=666
        vals=data['reflectance'][:4,list(data['names']).index(name)]*100
        xs=np.linspace(x0,x0+634,len(WL))
        v=vals[:,list(WL).index(wave)]
        label(x0,202,title,30,b=True)
        label(x0,251,f'{wave} nm 的预测范围：{v.min():.1f}% – {v.max():.1f}%',25,'#7256BF')
        for tick in range(0,61,10):
            y=y0-6*tick
            line([(x0,y),(x0+634,y)],'#dce6ed',1);label(x0-12,y,str(tick),21,'#526777','rm')
        for nm,x in zip(WL[::5],xs[::5]):
            line([(x,y0),(x,y0-360)],'#dce6ed',1);label(x,y0+32,str(nm),21,'#526777','mm')
        wx=xs[list(WL).index(wave)]
        for y in range(y0-360,y0,14):line([(wx,y),(wx,y+7)],'#546579',2)
        for i in [3,2,1,0]:
            line(list(zip(xs,y0-6*vals[i])),color[i],3)
            cx,cy=wx*scale,(y0-6*v[i])*scale
            draw.ellipse((cx-10,cy-10,cx+10,cy+10),fill=color[i],outline='white',width=2)
    label(57,774,'四组参数都能拟合现有光谱，但对未测样品的预测分歧很大。曲线差异不代表测量误差。',23,'#516c7e')
    label(1540,774,'波长（nm）',23,'#516c7e','rm')
    im.resize((1600,820),Image.Resampling.LANCZOS).save(root/'next_samples.png')


def package(root):
    rows=shopping_list()
    write(root/'next_samples.csv',rows)
    screen_figure(root)
    checks={row['run']: row for row in read(root/'comparison.csv')}
    hold=read(root/'holdout.csv')
    x=np.load(root/'diagnostics.npz')
    rank=x['rank'];gs=x['gs'];main=checks['main']
    fit=np.load(root/'fit.npz'); diff=np.ptp(fit['alternatives'],axis=0)*100
    checks2={(r['model'],r['samples']):r for r in read(root/'model_checks.csv')}
    legacy=checks2['legacy','all']; hold8=checks2['holdout','eight']
    def value(row,key):return float(row[key])
    def picture(name,alt):
        enc=base64.b64encode((root/(name+'.png')).read_bytes()).decode()
        return f'<img alt="{alt}" style="width:100%;height:auto;display:block;margin:14px auto" src="data:image/png;base64,{enc}">'
    def table(keys,values):
        return ('<div class="table-wrap"><table><thead><tr>'+''.join(f'<th>{escape(k)}</th>' for k in keys)+
                '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in values)+'</tbody></table></div>')
    cases=[]
    for label,title in [('main','原参数初始化 · 主解'),('low','0.4 倍初值'),('high','2.5 倍初值'),('flat','平坦初值'),
                        ('g50','固定 g'),('g65','固定 g'),('g75','固定 g'),('g85','固定 g'),('unregularized','取消平滑')]:
        c,g=state(root,label);w=c[15,INKS.index('W'),1];k=c[15,INKS.index('K')].sum()
        cases.append([title,f'{g:.4f}',f"{float(checks[label]['rmse_pp']):.4f}",f'{k:.5f}',f'{w:.5f}',f'{(1-g)*w:.5f}'])
    tests=[[r['name'] if r['name']!='pooled' else '8 个样品合计',*[f'{float(r[k]):.3f}' for k in ('before_rmse_pp','holdout_rmse_pp','main_rmse_pp')]] for r in hold]
    proposal=[[r[k] for k in ['priority','id','top_to_bottom','thickness_mm','backing','purpose']] for r in rows]
    html=f'''<section id="diagnosis" class="panel"><h2>不确定性：相同的光谱不意味参数唯一</h2>
    <p>同一批 32 个样品，4 组初值和不同训练种子，分别拟合一个跨材料、跨波长共享的 g。主解指定为从现有参数出发的解，不按最小误差事后挑选。所有误差均以反射率百分点表示。</p>
    {table(['初值 / 对照','全局 g','光谱 RMSE','K 的 σt','W 的 σs','W 的 (1−g)σs'],cases)}
    <p class="note">后三列取 550 nm，单位为每层。g 上限为 0.90，部分解触及边界。σs 与 g 可以相互补偿，约化散射系数 (1−g)σs 比单独的 σs 更稳定。不同初值给出的范围不是统计置信区间。</p>
    <p>额外对照：在同一平板模拟器中使用旧参数和旧常数 n=1.45、g=0.4，整体 RMSE 为 {float(legacy['rmse_pp']):.3f} 个百分点，平均 ΔE00 为 {float(legacy['mean_de00']):.3f}。它不是上方图中的“拟合前”：上图保持新色散模型，仅比较重新拟合的影响。</p>
    <div class="notes"><div><h3>独立种子复算</h3><p>每个样品每波段用 8 组 × 131,072 条路径复算。主解逐点模拟标准误的中位数为 {value(main,'median_mc_se_pp'):.3f}，P95 为 {value(main,'p95_mc_se_pp'):.3f}。4 解预测极差的中位数为 {np.median(diff):.3f}，P95 为 {np.percentile(diff,95):.3f}。两者均不含仪器偏差。</p></div>
    <div><h3>数据能约束多少方向？</h3><p>固定主解的 g，仅取测量残差的 Jacobian。每波段 12 列中，E 无样本、K 只有一个厚度，故秩至多为 9。按当前数值噪声阈值，可辨方向为 {rank.min()}–{rank.max()} 个，中位数 {np.median(rank):g}。这是局部数值判断，不是物理参数的置信度。</p></div></div>
    <details open><summary>逐材料参数与多解范围</summary>{picture('parameters','材料系数与多解范围')}</details>
    <details><summary>逐波段奇异值、噪声阈值与有效秩</summary>{picture('identifiability','Jacobian 奇异值与有效秩')}<p class="note">θ = log(1+σ/σ₀)，吸收、散射的 σ₀ 分别为 0.0004 和 0.003。差分步长 0.08，以 8 个独立 Jacobian 偏离其均值的谱范数均方根 × 2/√7 为参考阈值。步长减半后，Jacobian 相对 Frobenius 范数差的中位数为 {100*np.median(x['step_drift']):.2f}%。不包含实测误差与模型失配。</p></details></section>
    <section class="panel" id="held"><h2>另外重拟合：完整留出 8 个样品</h2>
    <p>从本轮优化中移除 8 行完整光谱，仅用另外 24 个样品重新拟合。对比同一组留出样品的预测误差。初值来自历史光学参数，可能见过部分样品，因此不是严格独立的新批次盲测。</p>
    {table(['样品','初值 RMSE','留出预测 RMSE','全量回查 RMSE'],tests)}
    <p>光谱误差单位为百分点。留出 8 个样品的平均 ΔE00 为 {float(hold8['mean_de00']):.2f}，其中半蓝半白为 {float(hold8['mixed_de00']):.2f}。它是唯一一个层内混合配方，检验的是从纯墨和叠层到层内混合的外推能力。优先使用新配方和独立复件再验证。</p></section>
    <section class="panel" id="recipes"><h2>补测建议与配方</h2>
    <p>用 4 组拟合解预测 137 个候选条件，逐波长比较最大值与最小值，再对差值取均方根。这个指标衡量方案之间的分歧，不是误差或最优性证明。透明材料 E 没有数据，不虚构其预测。</p>
    {picture('next_samples','黑覆白与纯品红的多解预测')}
    <p><b>先复测，再打印：</b>选现有的纯蓝 50、110、170 层和白 45、70 层。固定口径和测量面，选择同一位置，在遮光空底和固定空气间隙的高反板之间交替测量；每种条件独立重新放置至少 5 次，另测裸板。记录实际厚度、批次、表面、位置和每次光谱。不要把重复扫描当作独立打印复件。</p>
    <p><b>A 组先做 10 片。</b>若只能补两片，选 K5-W360 与 M180。统一 50 × 50 mm，保留中心均匀测量区，层厚 14 µm。斜杠表示从测量面往下叠层；括号内加号表示同层体积分数混合。B 组检验混合、层序和薄层；C 组在 E 单独标定后再做。</p>
    {table(['优先级','样品 ID','测量面 → 底面','厚度 mm','测量衬底','目的'],proposal)}
    <p class="note">在条件允许时对 E 测量总透射和准直透射；要独立区分 g 与 σs，建议另测角分布。这些是新增观测，不纳入本轮正视反射率损失。对荧光敏感样品可补一对有/无紫外激发的光谱，需对两个照明条件分别做参考校准。</p></section>
    <section class="panel"><h2>模型范围与限制</h2><p>14 µm/层，Sellmeier 色散，HG 相函数，横向无限平板。沿法线反向追踪，顶部均匀照明；理想光滑空气界面含镜反、折射与全反射；高反板按空气侧朗伯反射处理，包含间隙多次反射。未模拟侧边逃逸、有限仪器口径、表面粗糙度或荧光。</p>
    <p>使用共同随机数的有限差分和带限阻尼 Gauss–Newton 更新。逐点等权 MSE + 2×10⁻⁷ 倍移位对数的二阶差分平方和。g 从 0.5 开始，系数限定 0–2/层。先联合迭代 32 轮；原 K 的零散射初值容易停在低灵敏区，保留其当前 σt、将 K 的 albedo 重置到 0.5 后，全部参数再次联合更新 9 轮。K 的绝对尺度不可唯一辨识，E 未拟合。</p>
    <p>147/992 个实测读数低于理想法向表面反射率，纯蓝的 124 对衬底读数中有 35 对为高反板反而更暗。原始数据全部保留。这些差异不能仅靠体参数解决，也不能直接归因于仪器故障。所有材料值均为此模型下的等效值。</p></section>'''
    base=(root/'report.html').read_text(encoding='utf8')
    base=base.replace('<a href="#samples">逐样品对照</a>', '<a href="#samples">逐样品对照</a><a href="#diagnosis">不确定性</a><a href="#held">留出验证</a><a href="#recipes">补测清单</a>')
    base=base.replace('</style>', 'details{margin:16px 0}summary{cursor:pointer;font-weight:650;color:var(--teal)}.panel>p{margin:12px 0}.panel>.table-wrap{margin:12px 0}#recipes table{min-width:930px}#recipes td:last-child{white-space:normal}.notes{line-height:1.8}</style>')
    (root/'index.html').write_text(base.replace('<section class="panel" id="guide">',html+'<section class="panel" id="guide">'),encoding='utf8')
    with zipfile.ZipFile(root/'results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(root.iterdir()):
            if f.suffix in ('.csv','.png','.npz') or f.name=='index.html':z.write(f,f.name)
        for f in sorted((root/'materials').iterdir()):z.write(f,f.relative_to(root))
        for name in STARTS+['holdout','g50','g65','g75','g85','unregularized']:
            for f in (root/name).iterdir():z.write(f,f.relative_to(root))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    package(parser.parse_args().out)
