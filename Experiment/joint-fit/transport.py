"""Batch normal-view Monte Carlo for stacks of one or two laterally uniform prints."""

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / 'config/光谱数据'
WL = np.arange(400, 701, 10)
INKS = ('C', 'M', 'Y', 'K', 'W')  # Original experiment; E is a solid resin, not air.
MATERIAL = dict(zip(INKS, ['blue', 'red', 'yellow', 'black', 'white']))
SHIFT = np.array([0.0004, 0.003])


def ior(nm):
    u = (np.asarray(nm) / 1000.)**2
    return np.sqrt(1 + .4251*u/(u+.0328) + .8176*u/(u-.0274))


def diffuse_fresnel(n):
    # Scalar interface correction only, not a hemispherical sample prediction.
    x, w = np.polynomial.legendre.leggauss(64)
    mu = (x[:, None]+1)/2
    t = np.sqrt(1-(1-mu**2)/n**2)
    f = .5*((mu-n*t)/(mu+n*t))**2 + .5*((n*mu-t)/(n*mu+t))**2
    return w @ (mu*f)


def read_csv(path, key):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    table = {r[key]: r for r in rows}
    if len(rows) != len(table):
        raise ValueError(f'Duplicate {key} in {path}')
    return table


def start_materials():
    """Use the pre-fit tables even after promoting the solution to config/Material."""
    coeff = []
    for material in MATERIAL.values():
        table = read_csv(HERE/'baseline'/f'{material}.csv', 'wavelength_nm')
        coeff.append([[float(table[str(w)][f'sigma_{x}_per_layer']) for x in 'as'] for w in WL])
    return np.asarray(coeff).transpose(1, 0, 2).copy()


# Only translate historical IDs when reading archived metrics or fit snapshots.
# Newly measured rows are always matched by their exact CSV name.
RENAMED_IDS = {
    '纯黑50x50x10mm': '新-纯黑50x50x10mm',
    '50层下面空': '50层白下面空',
    '50层下朗伯': '50层白下面反',
}


# Different measurements, not aliases: this substitution is ONLY for new fits.
REFIT_REPLACEMENTS = {'70层白下面空': '50层白下面空', '70层白下面反': '50层白下面反'}


def v1_names():
    """Current five-ink baseline, in the original experiment's order."""
    names = read_csv(HERE/'results/metrics.csv', 'name')
    return [REFIT_REPLACEMENTS.get(k, RENAMED_IDS.get(k, k)) for k in names]


def load(*, expanded=False):
    config = json.loads((DATA/'色差仪光谱.layers.json').read_text(encoding='utf-8-sig'))
    if config['layer_order'] != 'top_to_bottom' or config['layer_thickness_um'] != 14:
        raise ValueError('Expected 14 µm, top-to-bottom')
    specs = config['samples']
    if not expanded:
        # Only explicitly approved replacements change the baseline cohort.
        specs = {name: specs[name] for name in v1_names()}
    rows = read_csv(DATA/config['source_csv'], config['id_column'])
    ref = read_csv(DATA/config['reflector_spectrum_csv'], 'wavelength_nm')
    measured = np.array([[float(rows[name][f'{w}nm']) / 100 for w in WL] for name in specs])
    rho = np.array([float(ref[str(w)]['reflectance']) for w in WL])
    if not all(np.all((x>=0)&(x<=1)) for x in (rho, measured)):
        raise ValueError('Expected reflectance in [0, 1]')
    return specs, measured, rho


class Transport:
    """The last two dimensions of coeff are (ink, absorption/scattering)."""
    def __init__(self, specs, rho, n=None, depth=32768, *, inks=INKS, reduced=False):
        self.inks = tuple(inks)
        self.reduced = reduced
        self.n = ior(WL) if n is None else np.asarray(n)
        self.depth = depth
        self.names = list(specs)
        self.count = len(specs)
        self.mix = np.zeros((self.count, 2, len(self.inks)))
        self.layers = np.zeros((self.count, 2))
        self.refl = np.zeros((len(WL), self.count))
        gain = rho/(1-rho*diffuse_fresnel(self.n))
        for j, item in enumerate(specs.values()):
            if item['backing'] == 'reflector':
                self.refl[:,j] = gain
            elif item['backing'] != 'air':
                raise ValueError(item['backing'])
            if not 1 <= len(item['layers']) <= 2:
                raise ValueError('Only 1 or 2 contiguous, equal-ior strata supported')
            for k, layer in enumerate(item['layers']):
                self.layers[j,k] = layer['count']
                for mat, weight in layer['fractions'].items():
                    self.mix[j,k,self.inks.index(mat)] = weight
                mix = self.mix[j,k]
                if not np.isclose(mix.sum(), 1) or np.min(mix)<0 or self.layers[j,k]<=0:
                    raise ValueError(f'Invalid recipe {self.names[j]}')
        self.kernel = None

    def jobs(self, coeff, g, differences=False, step=.08, g_step=.025):
        if (coeff.shape != (len(WL),len(self.inks),2) or not np.isfinite(coeff).all()
                or np.any(coeff<0) or not -1<g<1):
            raise ValueError('Check optical parameters')
        dim = 2*len(self.inks)
        # The simulator always accepts physical coefficients. Only the paired
        # perturbations use shifted-log coordinates (optionally reduced scattering).
        if self.reduced and differences:
            coeff = coeff.copy()
            coeff[:,:,1] *= 1-g
        # Sparse finite differences: skip samples that contain none of ink m.
        bands, samples = np.indices((len(WL), self.count)).reshape(2,-1)
        keys = [(bands, samples, -1, 0)]
        active = self.mix.sum(axis=1)>0
        if differences:
            for i in range(dim+1):
                mask = active[samples,i//2] if i<dim else np.ones(len(samples),bool)
                keys.extend((bands[mask],samples[mask],i,d) for d in (1,-1))
        packed, streams, indices = [], [], []
        for waves, rows, i, direction in keys:
            q = coeff[waves]
            gg = g
            if i == dim:
                gg = np.clip(g+direction*g_step, -.98, .98)
                displacement = gg-g
            elif i>=0:
                s = SHIFT[i%2]
                col = q[:,i//2,i%2]
                old = np.log1p(col/s)
                new = np.maximum(old + direction*step, 0.)
                col[:] = s*np.expm1(new)
                displacement = new-old
            else:
                displacement = 0.
            if self.reduced and differences:
                q[:,:,1] /= 1-gg
            mixed = self.mix[rows] @ q
            total = mixed.sum(axis=2)
            albedo = np.divide(mixed[:,:,1], total, where=total>0, out=np.zeros_like(total))
            packed.append(np.column_stack((total*self.layers[rows],albedo,self.n[waves],
                                           np.full(len(waves),gg), self.refl[waves,rows])))
            streams.append(waves*self.count + rows)
            indices.append((waves, rows, i, displacement))
        return np.vstack(packed).astype(np.float32), np.concatenate(streams).astype(np.uint32), indices

    def simulate(self, coeff, g, paths, seed, differences=False, step=.08, g_step=.025):
        import cupy as cp
        if self.kernel is None:
            self.kernel = cp.RawKernel((HERE/'slab.cu').read_text(), 'paths', options=('--use_fast_math',))
        if paths<=0 or paths%128:
            raise ValueError('paths must be a positive multiple of 128')
        config, streams, indices = self.jobs(coeff, g, differences, step, g_step)
        if len(config)>65535:
            raise ValueError('Too many jobs')
        # Accumulate bounded batches of per-warp statistics in double precision.
        delta = min(paths, 131072)
        jobs = cp.asarray(config)
        ids = cp.asarray(streams)
        sums = cp.zeros((len(config),2), dtype=cp.float64)
        for offset in range(0,paths,delta):
            size = min(delta, paths-offset)
            out = cp.empty((len(config),size//32,2), dtype=cp.float32)
            self.kernel((size//128,len(config)), (128,),
                        (jobs,ids,np.uint32((seed+(offset//delta)*2654435761)%2**32),np.int32(self.depth),out))
            sums += out.sum(axis=1,dtype=cp.float64)
        values, tail = (sums.get()/paths).T
        if not np.all(np.isfinite(values)):
            raise FloatingPointError('Non-finite reflectance')
        k = len(WL)*self.count
        base = values[:k].reshape(len(WL),self.count)
        self.last_tail = tail[:k].reshape(len(WL),self.count)
        if not differences:
            return base
        jac = np.zeros((*base.shape,2*len(self.inks)+1))
        for (_,_,_,dp),(m,r,i,dm) in zip(indices[1::2],indices[2::2],strict=True):
            length = len(r)
            jac[m,r,i] = (values[k:k+length]-values[k+length:k+2*length])/(dp-dm)
            k += 2*length
        assert k == len(values)
        return base,jac
