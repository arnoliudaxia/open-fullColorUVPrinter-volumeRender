"""V2: joint CMYKWE refit in log-shifted absorption and reduced scattering."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from evaluate import write
from fit import physical, run
from transport import DATA, HERE, INKS, SHIFT, WL, Transport, load, read_csv, v1_names

ALL = (*INKS, 'E')
STARTS = ('main','low','high','flat')
FIXED = {'g50':.5,'g75':.75,'gV1':None}
EXTRA = ('unregularized','absorption','locked','thick')


def model(specs, rho):
    return Transport(specs,rho,inks=ALL,reduced=True)


def cohort(specs):
    old = set(v1_names())
    if not old.issubset(specs):
        raise ValueError('Missing V1 samples')
    labels = []
    for key, spec in specs.items():
        if key in old:
            labels.append('old')
        else:
            a,b = spec['layers']
            ink, = a['fractions']
            if ink not in ('K','E') or b != {'count':360,'fractions':{'W':1}} or spec['backing']!='air':
                raise ValueError(f'Review cohort for {key}')
            labels.append(ink)
    return np.array(labels)


def v1(which='main'):
    # Keep training, reference and CV independent of later edits to config/Material.
    table=read_csv(HERE/'results/comparison.csv','run')
    g=float(table[which]['g'])
    with (HERE/'results/parameter_spread.csv').open(encoding='utf-8-sig',newline='') as f:
        lookup={(int(r['wavelength_nm']),r['ink'],r['coefficient']):float(r[which]) for r in csv.DictReader(f)}
    coeff=np.zeros((len(WL),len(ALL),2))
    coeff[:,:-1]=[[[lookup[w,ink,'sigma_'+k] for k in 'as'] for ink in INKS] for w in WL]
    return coeff,g  # Zero extinction in E is an explicit control, not a V1 estimate.


def seed_params(label):
    variant = label if label in STARTS else 'main'
    p,g=v1(variant)
    p[:,:,1] *= 1-g
    if FIXED.get(label) is not None:
        g=FIXED[label]
    # These E starts are specified independently of all 9 new measurements.
    p[:,-1,:]={'main':(.001,.0003),'low':(.0001,.00001),
               'high':(.005,.01),'flat':(.0005,.05)}[variant]
    if label=='absorption':
        p[:,-1,1]=0.
    return np.r_[np.log1p(p/SHIFT).ravel(),g]


def state(root,label):
    with np.load(root/label/'state.npz',allow_pickle=False) as f:
        np.testing.assert_equal(f['wl'],WL)
        np.testing.assert_equal(f['inks'],list(ALL))
        return f['coeff'],float(f['g'])


def inputs_digest():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.iterdir())
            if p.suffix in ('.csv','.json')}


def train(root,label,seed,steps,paths):
    digest=inputs_digest()
    specs,obs,rho=load(expanded=True)
    tags=cohort(specs)
    keep=np.ones(len(specs),bool)
    if label.startswith('cv'):
        i=int(label[2:]); idx=np.flatnonzero(tags!='old')[i]
        keep[idx]=False
    elif label not in (*STARTS,*FIXED,*EXTRA):
        raise ValueError(label)
    if label=='thick':
        for name,tag in zip(specs,tags,strict=True):
            if tag!='old':
                specs[name]['layers'][1]['count']=540
    selected={name:s for flag,(name,s) in zip(keep,specs.items(),strict=True) if flag}
    engine=model(selected,rho)
    frozen=[]
    if label=='absorption':
        frozen=[2*ALL.index('E')+1]
    elif label=='locked':
        frozen=[i for i in range(len(ALL)*2) if ALL[i//2] not in ('K','E')]
    args=argparse.Namespace(seed=seed,steps=steps,paths=paths,alpha=0 if label=='unregularized' else 2e-7,
                            fixed_g=label in FIXED or label=='locked',fixed_columns=frozen)
    init=seed_params(label)
    folder=root/label
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'options.json').write_text(json.dumps(dict(**vars(args),run=label,inputs=digest,
        holdout=np.array(list(specs))[~keep].tolist()),indent=2,ensure_ascii=False)+'\n')
    x,hist=run(engine,obs[keep].T,args,initial=init)
    out,g=physical(x,True)
    if digest!=inputs_digest():raise ValueError('Measurements changed during training')
    write(folder/'history.csv',hist)
    np.savez(folder/'state.npz',coeff=out,g=g,x=x,wl=WL,inks=ALL,names=engine.names,initial=init)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('label')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--steps',type=int,default=24)
    parser.add_argument('--paths',type=int,default=8192)
    a=parser.parse_args()
    train(a.root,a.label,a.seed,a.steps,a.paths)
