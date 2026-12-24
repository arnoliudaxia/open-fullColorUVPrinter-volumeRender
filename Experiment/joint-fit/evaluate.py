"""Independent-seed checks, noise diagnostics and data-only Jacobians for a fit suite."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from transport import INKS, MATERIAL, SHIFT, Transport, WL, load, start_materials

STARTS = ['main','low','high','flat']
CONTROLS = ['unregularized','g50','g65','g75','g85','holdout']


def state(root,label):
    if label=='before':
        return start_materials(),.5
    with np.load(root/label/'state.npz') as d:
        np.testing.assert_equal(d['wl'],WL)
        np.testing.assert_equal(d['inks'],list(INKS))
        return d['coeff'],float(d['g'])


def write(out, rows):
    with out.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader();w.writerows(rows)


def export(root, params, g, engine):
    folder=root/'materials'
    folder.mkdir(exist_ok=True)
    for i, ink in enumerate(INKS):
        a,s = params[:,i].T
        total = a+s
        alb = np.divide(s,total,out=np.zeros_like(s),where=total>0)
        np.savetxt(folder/(MATERIAL[ink]+'.csv'),np.column_stack((WL,a,s,total,alb)),fmt=['%d']+['%.15g']*4,
                   header='wavelength_nm,sigma_a_per_layer,sigma_s_per_layer,sigma_t_per_layer,albedo',delimiter=',',comments='')
    (folder/'settings.json').write_text(json.dumps(dict(g=g, layer_thickness_um=14, wavelengths_nm=WL.tolist(),
           n=engine.n.tolist(),clear=None,notes='Effective coefficients; no E data. K scale not identifiable. Use the fitted g and n(λ), not renderer defaults.'),indent=2)+'\n')


def jacobians(root,engine):
    coeff,g = state(root,'main')
    halves=[]
    for step in (.08,.04):
        # Independent groups for estimating random variation and step dependence.
        trials=[]
        for b in range(8):
            _, J = engine.simulate(coeff,g,131072,20100301+36517*b,True,step=step,g_step=step/4)
            trials.append(J)
            print('Jacobian',step,b+1,flush=True)
        halves.append(np.stack(trials))
    raw, fine = halves
    def full(x):
        return np.pad(x[...,:-1],[(0,0),(0,0),(0,0),(0,2)])
    draws=full(raw)
    jac=draws.mean(axis=0)
    sv=np.linalg.svd(jac,compute_uv=False)
    # Operator-norm noise proxy of the ensemble mean; not a confidence level.
    noise=2*np.sqrt(np.mean(np.linalg.norm(draws-jac,ord=2,axis=(-2,-1))**2,axis=0)/(len(draws)-1))
    rank=(sv>noise[:,None]).sum(axis=1)
    delta=full(fine).mean(axis=0)-jac
    step_drift=np.linalg.norm(delta,ord='fro',axis=(1,2))/np.linalg.norm(jac,ord='fro',axis=(1,2))
    opts=[state(root,label) for label in STARTS]
    np.savez_compressed(root/'diagnostics.npz',inks=INKS,wl=WL,initial=start_materials(),
             solutions=np.stack([x for x,g in opts]), gs=[g for x,g in opts],
             sv=sv,noise=noise,rank=rank,jac=jac,raw=raw,fine=fine,step_drift=step_drift,shift=SHIFT)
    rows=[]
    for j,nm in enumerate(WL):
        rows.append(dict(wavelength_nm=nm,rank=rank[j],noise_threshold=noise[j],relative_step_drift=step_drift[j],
                     **{f's{k+1}':v for k,v in enumerate(sv[j])}))
    write(root/'rank.csv',rows)
    assert np.max(rank)<=9
    print('effective ranks',rank,'median relative step drift',np.median(step_drift))


def evaluate(root, engine, observed):
    # No training seeds. Same validation paths across solutions to limit noise in contrasts.
    prediction={};errors={};stats=[]
    opt=[state(root,label)[0] for label in STARTS]
    export(root,opt[0],state(root,'main')[1],engine)
    rows=[]
    for k,nm in enumerate(WL):
        for j,ink in enumerate(INKS):
            for h,coef in enumerate(['sigma_a','sigma_s']):
                vals=[v[k,j,h] for v in opt]
                rows.append(dict(wavelength_nm=nm,ink=ink,coefficient=coef,minimum=min(vals),maximum=max(vals),**dict(zip(STARTS,vals))))
    write(root/'parameter_spread.csv',rows)
    for label in ['before']+STARTS+CONTROLS:
        coeff,g = state(root,label)
        draws=[];tail=[]
        for b in range(8):
            p=engine.simulate(coeff,g,131072,13557701+91307*b)
            draws.append(p.T);tail.append(engine.last_tail.T)
        pred = np.mean(draws,axis=0)
        se = np.std(draws,axis=0,ddof=1)/np.sqrt(len(draws))
        prediction[label]=pred;errors[label]=se
        err=pred-observed
        residuals=np.sqrt(np.mean((np.array(draws)-observed)**2,axis=(1,2)))
        stat=dict(run=label,g=g,rmse_pp=100*np.sqrt(np.mean(err**2)),mean_absolute_pp=100*np.mean(abs(err)),
                  bias_pp=100*np.mean(err),median_mc_se_pp=np.median(se)*100,p95_mc_se_pp=np.percentile(se,95)*100,
                  max_mc_se_pp=se.max()*100,rmse_mc_se_pp=residuals.std(ddof=1)/np.sqrt(len(draws))*100,
                  max_mean_cutoff_weight_pp=100*np.max(np.mean(tail,axis=0)))
        print(stat,flush=True)
        stats.append(stat)
    write(root/'comparison.csv',stats)
    y=prediction['main']
    np.savez_compressed(root/'fit.npz',names=engine.names,wl=WL,measured=observed,before=prediction['before'],
            after=y,mc_se=errors['main'],n=engine.n,g=state(root,'main')[1],
            alternatives=np.stack([prediction[k] for k in STARTS]))
    np.savez_compressed(root/'all_predictions.npz',**prediction)
    hold=json.loads((root/'holdout/options.json').read_text())['holdout']
    sel=[engine.names.index(n) for n in hold]
    rows=[]
    for name,idx in list(zip(hold,sel))+[('pooled',sel)]:
        v={label+'_rmse_pp':100*np.sqrt(np.mean((prediction[label][idx]-observed[idx])**2)) for label in ('before','holdout','main')}
        rows.append({'name':name,**v})
    write(root/'holdout.csv',rows)
    print(rows,flush=True)
    print('prediction spread (median, 95th, max) pp',np.percentile(np.ptp(np.stack([prediction[k] for k in STARTS]),axis=0),[50,95,100])*100)
    # Compare finite depth bias with the random error of the signal.
    specs,_,rho=load()
    shallow=Transport(specs,rho,depth=4096)
    p=engine.simulate(*state(root,'main'),262144,42911)
    delta=p-shallow.simulate(*state(root,'main'),262144,42911)
    print('Depth 32768 minus 4096 max and RMS [pp]',100*abs(delta).max(),100*np.mean(delta**2)**.5)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--jacobian',action='store_true')
    args=parser.parse_args()
    spec,obs,rho=load()
    eng=Transport(spec,rho)
    if args.jacobian:
        jacobians(args.root,eng)
    else:
        evaluate(args.root,eng,obs)
