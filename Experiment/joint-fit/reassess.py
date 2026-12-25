"""Independent-path evaluation and local, data-only diagnostics for the expanded suite."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from evaluate import write
from fit import physical
from report import colors, colour
from transport import MATERIAL, SHIFT, WL, load
from update import ALL, EXTRA, FIXED, STARTS, cohort, inputs_digest, model, seed_params, state, v1


def export(folder,p,g,n,run):
    folder.mkdir(exist_ok=True)
    for j,material in enumerate([*MATERIAL.values(),'clear']):
        a,s=p[:,j].T
        albedo=np.divide(s,a+s,out=np.zeros_like(s),where=(a+s)>0)
        np.savetxt(folder/f'{material}.csv',np.column_stack((WL,a,s,a+s,albedo)),delimiter=',',
            fmt=['%d']+['%.15g']*4,comments='',header='wavelength_nm,sigma_a_per_layer,sigma_s_per_layer,sigma_t_per_layer,albedo')
    settings=dict(run=run,g=g,layer_thickness_um=14,wavelengths_nm=WL.tolist(),n=n.tolist(),
        notes='Experimental CMYKWE. E estimated from clear-on-white only; unresolved model discrepancy. Not validated for pure clear or general 3D.')
    (folder/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')


def check_run(root,label,expected):
    with np.load(root/label/'state.npz') as f:
        np.testing.assert_array_equal(f['names'],list(expected))
    if json.loads((root/label/'options.json').read_text())['inputs']!=inputs_digest():
        raise ValueError(f'Data changed since fitting {label}')
    return state(root,label)


def svd(root):
    specs,_,rho=load(expanded=True)
    old=cohort(specs)=='old'
    engine=model(specs,rho)
    c,g=check_run(root,'main',specs)
    def gradients(h):
        trials=[]
        for i in range(8):
            _,j=engine.simulate(c,g,65536,71395170+i*10073,True,step=h,g_step=h/4)
            trials.append(j[:,:,:-1])
            print('J',h,i+1,flush=True)
        return np.stack(trials)
    raw=gradients(.08)
    fine=gradients(.04)
    jac=raw.mean(axis=0)
    drift=np.linalg.norm(fine.mean(axis=0)-jac,axis=(1,2))/np.linalg.norm(jac,axis=(1,2))
    sv=np.linalg.svd(jac,compute_uv=False)
    noise=2*np.sqrt(np.mean(np.linalg.norm(raw-jac,ord=2,axis=(-2,-1))**2,axis=0)/(len(raw)-1))
    rank=(sv>noise[:,None]).sum(axis=1)
    old_sv=np.linalg.svd(jac[:,old],compute_uv=False)
    old_rank=(old_sv>noise[:,None]).sum(axis=1)
    # Reuse the same g, coordinates, paths, parameters and thresholds: only add the 9 rows.
    assert (old_rank<=rank).all() and max(old_rank)<=9
    opts=[state(root,k) for k in STARTS]
    np.savez_compressed(root/'diagnostics.npz',inks=ALL,wl=WL,initial=physical(seed_params('main'),True)[0],
             solutions=np.stack([p for p,_ in opts]),gs=[g for _,g in opts],sv=sv,noise=noise,rank=rank,
             jac=jac,raw=raw,fine=fine,old_sv=old_sv,old_rank=old_rank,step_drift=drift,shift=SHIFT)
    write(root/'rank.csv',[dict(wavelength_nm=w,old_at_v2=old_rank[i],all_at_v2=rank[i],
            noise_threshold=noise[i],relative_step_drift=drift[i],**{f's{j+1}':v for j,v in enumerate(sv[i])}) for i,w in enumerate(WL)])
    print('ranks and median drift',old_rank,rank,np.median(drift))


def rmse(a):
    return 100*np.mean(np.square(a))**.5


def de(obs,pred):
    sw=colors(np.stack([obs,obs,pred]))
    return float(colour.delta_E(sw['measured']['lab'],sw['after']['lab'],method='CIE 2000'))


def validate(root):
    specs,obs,rho=load(expanded=True)
    engine=model(specs,rho)
    tags=cohort(specs)
    names=engine.names
    initial,g0=v1()
    changed=copy.deepcopy(specs)
    for name,tag in zip(names,tags,strict=True):
        if tag!='old':changed[name]['layers'][1]['count']=540
    thicker=model(changed,rho)
    params={};preds={};errors={};rows=[]
    groups={'old32':tags=='old','newK':tags=='K','newE':tags=='E','common':tags!='E','all':tags!=''}
    for label in ['v1_control',*STARTS,*FIXED,*EXTRA]:
        sim=thicker if label=='thick' else engine
        p,g=(initial,g0) if label=='v1_control' else check_run(root,label,specs)
        params[label]=(p,g)
        draws=[];tail=[]
        for i in range(8):
            draws.append(sim.simulate(p,g,65536,61500401+138027*i).T)
            tail.append(sim.last_tail)
        pred=np.mean(draws,axis=0)
        se=np.std(draws,axis=0,ddof=1)/np.sqrt(len(draws))
        preds[label]=pred;errors[label]=se
        deltas=np.array([de(a,b) for a,b in zip(obs,pred,strict=True)])
        for group,ix in groups.items():
            if label=='v1_control' and group=='all':continue
            rows.append(dict(run=label,group=group,count=ix.sum(),g=g,rmse_pp=rmse(pred[ix]-obs[ix]),
                    bias_pp=100*np.mean(pred[ix]-obs[ix]),mean_de00=deltas[ix].mean(),
                    median_mc_se_pp=100*np.median(se[ix]),p95_mc_se_pp=100*np.percentile(se[ix],95),
                    max_cutoff_weight_pp=100*np.mean(tail,axis=0).max()))
        print(label,round(g,5),[round(rmse(pred[ix]-obs[ix]),3) for ix in groups.values()],flush=True)
    # Test predictions for each left-out thickness; the other 40 spectra were refit from V1.
    cv=np.zeros_like(obs);held=[]
    for i,idx in enumerate(np.flatnonzero(tags!='old')):
        key=names[idx];label=f'cv{i}'
        p,g=check_run(root,label,[name for name in names if name!=key])
        test=model({key:specs[key]},rho)
        cv[idx]=test.simulate(p,g,524288,68099999+1009*i).ravel()
        held.append(dict(name=key,ink=tags[idx],g=g,measured_mean_pct=100*obs[idx].mean(),
                reference='V1' if tags[idx]=='K' else 'no_extinction_control',
                before_rmse_pp=rmse(preds['v1_control'][idx]-obs[idx]),after_rmse_pp=rmse(preds['main'][idx]-obs[idx]),
                cv_rmse_pp=rmse(cv[idx]-obs[idx]),cv_de00=de(obs[idx],cv[idx])))
    for key in ('K','E'):
        ix=tags==key
        rows.append(dict(run='leave_one_thickness_out',group='new'+key,count=ix.sum(),g='',
                         rmse_pp=rmse(cv[ix]-obs[ix]),bias_pp=100*np.mean(cv[ix]-obs[ix]),
                         mean_de00=np.mean([de(a,b) for a,b in zip(obs[ix],cv[ix],strict=True)])))
    write(root/'loo.csv',held);write(root/'comparison.csv',rows)
    for label,folder in [('main','materials'),('locked','locked_materials')]:
        export(root/folder,*params[label],engine.n,label)
    np.savez_compressed(root/'fit.npz',version=2,cohort=tags,wl=WL,measured=obs,before=preds['v1_control'],
              after=preds['main'],cv=cv,mc_se=errors['main'],n=engine.n,names=names,g=params['main'][1],
              g_before=g0,alternatives=np.stack([preds[k] for k in STARTS]))
    np.savez_compressed(root/'predictions.npz',**preds)
    spreads=[]
    for i,w in enumerate(WL):
        for m,ink in enumerate(ALL):
            for k,x in enumerate(['sigma_a','sigma_s','sigma_s_reduced','sigma_t']):
                def coef(p,g):
                    a,s=p[i,m]
                    return (a,s,s*(1-g),a+s)[k]
                new=[coef(*params[key]) for key in STARTS]
                prev=[coef(*v1(key)) for key in STARTS] if ink!='E' else None
                spreads.append(dict(wavelength_nm=w,ink=ink,coefficient=x,
                    v1_min=min(prev) if prev else '',v1_max=max(prev) if prev else '',
                    minimum=min(new),maximum=max(new),**dict(zip(STARTS,new))))
    write(root/'parameter_spread.csv',spreads)
    print('held out:',[(r['name'],round(r['cv_rmse_pp'],3)) for r in held])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--jacobian',action='store_true')
    args=parser.parse_args()
    (svd if args.jacobian else validate)(args.root)
