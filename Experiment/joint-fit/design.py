"""Screen prospective recipes by divergence of currently plausible fits, not by measured data."""
import argparse
from pathlib import Path

import numpy as np

from evaluate import STARTS, state, write
from transport import Transport, WL, load, start_materials
from report import colors, colour


def proposals():
    # Coordinates: first printed stratum in the list is the observed face.
    specs, kinds = {}, []
    def add(family, name, layers, backing='air'):
        specs[name]=dict(layers=[dict(count=h,fractions=f) for h,f in layers],backing=backing)
        kinds.append(family)
    for ink in 'KMYC':
        for h in (1,2,3,4,5,6,8,10,12,16,20,25,32,40,60):
            add(ink+'/W',f'{ink}{h} / W360',[(h,{ink:1}),(360,{'W':1})])
    for ink in 'CMYW':
        for h in (10,20,30,50,80,120,180):
            for b in ('air','reflector'):
                add(ink+' '+b,f'{ink}{h} ({b})',[(h,{ink:1})],b)
    for pct in (10,25,50,75,90):
        for h in (50,100,200):
            add('C+W',f'{pct}% C + {100-pct}% W × {h}',[(h,{'C':pct/100,'W':1-pct/100})])
    for h in (25,50,75):
        add('C/W 100',f'C{h} / W{100-h}',[(h,{'C':1}),(100-h,{'W':1})])
        add('W/C 100',f'W{100-h} / C{h}',[(100-h,{'W':1}),(h,{'C':1})])
    assert len(specs)==len(kinds)
    return specs,kinds


def baselines(root):
    # Legacy constants in the SAME infinite-slab simulator; no change of solver.
    specs,measured,rho=load()
    engine=Transport(specs,rho,n=np.full(len(WL),1.45))
    old=engine.simulate(start_materials(),.4,524288,12345789).T
    predictions=np.load(root/'all_predictions.npz')
    excluded=set(specs)-set(np.load(root/'holdout/state.npz')['names'])
    ids=[i for i,key in enumerate(specs) if key in excluded]
    rows=[]
    for key in ['legacy',*predictions.files]:
        pred=old if key=='legacy' else predictions[key]
        lab=[]
        for obs,sim in zip(measured,pred,strict=True):
            sw=colors(np.array([obs,obs,sim]))
            lab.append(colour.delta_E(sw['measured']['lab'],sw['after']['lab'],method='CIE 2000'))
        for group,subset in [('all',list(range(len(specs)))),('eight',ids)]:
            delta=np.array(lab)[subset]
            rows.append(dict(model=key,samples=group,rmse_pp=100*np.mean((pred[subset]-measured[subset])**2)**.5,
                       mean_de00=delta.mean(),p90_de00=np.percentile(delta,90),max_de00=delta.max(),
                       mixed_de00=lab[list(specs).index('100层 半蓝半白')]))
    write(root/'model_checks.csv',rows)


def main(root):
    baselines(root)
    candidates,kinds=proposals()
    _,_,rho=load()
    modes=STARTS+['g50','g65','g75','g85']
    # For a given candidate, use identical test paths across solutions.
    engine=Transport(candidates,rho)
    values=[]
    for key in modes:
        print('Predicting candidates:',key,flush=True)
        values.append(engine.simulate(*state(root,key),65536,86839221).T)
    values=np.asarray(values)
    spread=np.ptp(values[:len(STARTS)],axis=0)
    change=np.abs(values[0]-values[len(STARTS)])
    rms=lambda d: np.sqrt(np.mean(d**2,axis=-1))*100
    np.savez_compressed(root/'candidate_predictions.npz',wl=WL,names=list(candidates),runs=modes,reflectance=values)
    rows=[]
    for i,(name,recipe) in enumerate(candidates.items()):
        rows.append(dict(group=kinds[i],recipe=name,backing=recipe['backing'],
              multistart_range_rms_pp=rms(spread[i]),refit_g50_vs_main_rms_pp=rms(change[i]),
              main_mean_pct=100*values[0,i].mean(),main_at_550nm_pct=100*values[0,i,15],
              low_start_at_550nm_pct=100*values[1,i,15],high_start_at_550nm_pct=100*values[2,i,15],
              flat_start_at_550nm_pct=100*values[3,i,15]))
    write(root/'candidates.csv',rows)
    for group in dict.fromkeys(kinds):
        options=[r for r in rows if r['group']==group]
        print(group,[(c['recipe'],round(c['multistart_range_rms_pp'],2),round(c['refit_g50_vs_main_rms_pp'],2))
                         for c in sorted(options, key=lambda x:-x['multistart_range_rms_pp'])[:4]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    main(p.parse_args().root)
