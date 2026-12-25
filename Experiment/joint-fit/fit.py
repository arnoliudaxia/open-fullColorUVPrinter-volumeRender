"""Joint constrained spectral least squares using repeated, paired normal-view simulations."""

import argparse
import csv
from functools import cache
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from transport import INKS, SHIFT, Transport, WL, load, start_materials

L = len(WL)


@cache
def regularizer(dim):
    diff = np.kron(np.diff(np.eye(L), 2, axis=0), np.eye(dim))
    return diff, diff.T @ diff


def physical(x, reduced=False):
    coeff = SHIFT*np.expm1(x[:-1].reshape(L,-1,2))
    if reduced:
        coeff[:,:,1] /= 1-x[-1]
    return coeff, x[-1]


def start(variant, g):
    coeff = start_materials()
    if variant == 'low':
        coeff *= .40
    elif variant == 'high':
        coeff *= 2.5
    elif variant == 'flat':
        coeff[:] = np.median(coeff,axis=0)
    elif variant != 'original':
        raise ValueError(variant)
    return np.r_[np.log1p(coeff/SHIFT).ravel(),g]


def step_model(x, err, jac, penalty, damping, tune_g, max_step, reduced=False, fixed_columns=()):
    # Block diagonal dependence on wavelengths plus one global g.
    dim = jac.shape[2]-1
    _, curvature = regularizer(dim)
    limits = np.log1p(np.array([2., .4 if reduced else 2.])/SHIFT)
    J = np.zeros((L,err.shape[1],x.size))
    for k in range(L):
        J[k,:,k*dim:(k+1)*dim] = jac[k,:,:dim]
    J[:,:,-1] = jac[:,:,-1]
    J = J.reshape(-1,x.size)
    h = J.T @ J
    grad = J.T @ err.ravel()
    h[:-1,:-1] += penalty * curvature
    grad[:-1] += penalty * (curvature @ x[:-1])
    h += damping * np.diag(np.r_[np.ones(x.size-1), 16.])
    radius = np.r_[np.full(x.size-1,max_step), min(.10,max_step*.25) if tune_g else 0.]
    for col in fixed_columns:
        radius[col:-1:dim] = 0.
    lb = np.maximum(np.r_[np.zeros(x.size-1),-.9]-x, -radius)
    ub = np.minimum(np.r_[np.tile(limits,L*dim//2),.9]-x, radius)

    def quadratic(delta):
        v = h @ delta
        return (v*.5+grad)@delta, v+grad

    sol = minimize(quadratic, np.zeros_like(x), jac=True, method='L-BFGS-B',
                   bounds=list(zip(lb,ub)),options={'maxiter':120,'ftol':1.e-12,'gtol':1.e-8})
    return sol.x


def run(engine, target, args, initial=None):
    if initial is not None:
        x = initial.copy()
    elif args.restart:
        with np.load(args.restart) as data:
            np.testing.assert_equal(data['names'],engine.names)
            np.testing.assert_equal(data['wl'],WL)
            np.testing.assert_equal(data['inks'],list(INKS))
            coeff = data['coeff']
            # Escape the nearly flat K direction when the initial scatter is zero.
            # Re-seed its albedo at 0.5, preserve total extinction. Then release
            # ALL coefficients again, including both K variables and shared g.
            k = INKS.index('K')
            coeff[:,k,:] = coeff[:,k,:].mean(axis=1, keepdims=True)
            x = np.r_[np.log1p(coeff/SHIFT).ravel(), float(data['g'])]
    else:
        x = start(args.start, args.g)
    diff, _ = regularizer(len(engine.inks)*2)
    fixed = getattr(args,'fixed_columns', ())
    weight = target.size * args.alpha
    damping = .012**2
    radius = .75
    first = time.monotonic()
    log = []
    # Same random numbers for each local Jacobian and for trial-step comparisons.
    # Refresh streams between iterations; use disjoint seeds for final evaluation.
    for it in range(args.steps):
        level = int(it >= args.steps*.45)+int(it >= args.steps*.75)
        paths = args.paths * (1 << level)
        seed = args.seed + it*1571
        pred, jac = engine.simulate(*physical(x,engine.reduced),paths,seed,True,
                                    step=(.12,.08,.055)[level],g_step=(.04,.03,.02)[level])
        err = pred-target
        delta = step_model(x,err,jac,weight,damping,not args.fixed_g,radius,engine.reduced,fixed)
        def loss(e, v):
            return np.sum(e**2)+weight*np.sum((diff @ v[:-1])**2)
        old = loss(err,x)
        for scale in (1.,.5,.25):
            trial = x + scale*delta
            test = engine.simulate(*physical(trial,engine.reduced),paths,seed)
            new = loss(test-target, trial)
            if new < old:
                x = trial
                err = test-target
                break
        else:
            scale = 0.
        if scale==1.:
            damping = max(.003**2, damping*.72)
            radius = min(.75,radius*1.25)
        else:
            damping = min(.04**2, damping*2.)
            radius = max(.04,radius*.65)
        row = dict(iteration=it+1, paths=paths, g=x[-1], step_scale=scale,
                   rmse=float(np.mean(err**2)**.5), objective=loss(err,x)/target.size,
                   seconds=time.monotonic()-first)
        log.append(row)
        print(f"{it+1:02d}  g={x[-1]:+.5f}  RMSE={100*row['rmse']:.4f}pp  "
              f"loss={row['objective']:.7f}  step={scale:.2f}  {row['seconds']:.1f}s",flush=True)
    return x,log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', choices=['original','low','high','flat'],default='original')
    parser.add_argument('--g',type=float,default=.5)
    parser.add_argument('--fixed-g',action='store_true')
    parser.add_argument('--restart',type=Path,help='Joint refinement after a positive-albedo restart for K')
    parser.add_argument('--steps',type=int,default=30)
    parser.add_argument('--paths',type=int,default=16384)
    parser.add_argument('--seed',type=int,default=93501)
    parser.add_argument('--alpha',type=float,default=2e-7)
    parser.add_argument('--holdout',nargs='+',default=[],help='Exact sample names to exclude from fitting')
    args = parser.parse_args()
    if not -.9<=args.g<=.9 or args.steps<1 or args.alpha<0 or args.paths%128 or args.paths<128:
        parser.error('Invalid g, steps, alpha or paths')
    specs, target, rho = load()
    if set(args.holdout)-specs.keys():
        parser.error('Unknown holdout sample')
    chosen = [k for k in specs if k not in args.holdout]
    engine = Transport({k:specs[k] for k in chosen},rho)
    subset = [list(specs).index(k) for k in chosen]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'options.json').write_text(json.dumps(vars(args),default=str,ensure_ascii=False,indent=2)+'\n')
    x, log = run(engine,target[subset].T,args)
    coeff,g = physical(x)
    with (args.output/'history.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=log[0].keys());writer.writeheader();writer.writerows(log)
    np.savez(args.output/'state.npz',coeff=coeff,g=g,x=x,wl=WL,inks=INKS,names=chosen)


if __name__ == '__main__':
    main()
