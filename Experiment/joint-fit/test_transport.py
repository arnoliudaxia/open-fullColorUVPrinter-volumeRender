"""Slab limiting cases and cross-check against archived Render normal-view trials."""
import os
import unittest

import numpy as np

from transport import HERE, INKS, WL, Transport, ior, load, read_csv, start_materials


class Inputs(unittest.TestCase):
    def test_recipes_and_jacobian_tasks(self):
        samples, y, rho = load()
        engine = Transport(samples, rho)
        params = start_materials()
        configs, streams, _ = engine.jobs(params, .5, True)
        self.assertTrue(np.all(np.isfinite(configs)))
        self.assertEqual(y.shape, (len(samples), len(WL)))
        # Only samples containing C are scheduled for its perturbations.
        n0 = len(samples)*len(WL)
        selected = np.flatnonzero(engine.mix[:,:,0].sum(axis=1)>0)
        n1 = len(selected)*len(WL)
        np.testing.assert_equal(streams[n0:n0+len(selected)], streams[selected])
        np.testing.assert_equal(streams[n0:n0+n1],streams[n0+n1:n0+2*n1])
        idx = engine.names.index('100层 半蓝半白')
        self.assertAlmostEqual(configs[idx,0],50*(params[0,0]+params[0,-1]).sum(), places=5)
        self.assertEqual(configs[idx,1],0)
        self.assertAlmostEqual(ior(550),1.510810573,places=8)
        self.assertTrue(np.all(np.diff(ior(WL))<0))


class ExpandedInputs(unittest.TestCase):
    def test_added_samples_and_baseline(self):
        from update import cohort, v1
        old, y0, _ = load()
        samples, y, _ = load(expanded=True)
        group = cohort(samples)
        self.assertEqual(list(old), [k for k,t in zip(samples,group) if t=='old'])
        np.testing.assert_equal(y0,y[group=='old'])
        for ink,expected in [('K',[10,20,30,40,50]),('E',[20,30,40,50])]:
            layers = [s['layers'][0]['count'] for s,t in zip(samples.values(),group) if t==ink]
            self.assertEqual(sorted(layers),expected)
        p,g=v1()
        self.assertTrue(np.all(p[:,-1]==0))
        self.assertAlmostEqual(g,.8755770565)

    def test_reduced_coordinates(self):
        from update import model, seed_params
        from fit import physical
        samples,_,rho=load(expanded=True)
        key='20层透明在白上'
        engine=model({key:samples[key]},rho)
        init=seed_params('main')
        coeff,g=physical(init,True)
        packed,streams,jobs=engine.jobs(coeff,g,True,step=.04,g_step=.02)
        # Check each +/- job against an independent perturbation of the solver coordinates.
        i=0
        for wave,rows,col,delta in jobs:
            if not len(rows):continue
            perturbed=init.copy()
            if col==12:
                perturbed[-1]+=delta
            elif col>=0:
                perturbed[col:-1:12]+=delta
            cfg,seeds,_=engine.jobs(*physical(perturbed,True))
            np.testing.assert_allclose(packed[i:i+31],cfg,rtol=1e-6,atol=1e-7)
            np.testing.assert_equal(streams[i:i+31],seeds)
            i+=31
        self.assertEqual(len(packed),i)


@unittest.skipUnless(os.getenv('RUN_FORWARD_CUDA_TESTS')=='1', 'requires CUDA and CuPy')
class CUDA(unittest.TestCase):
    def test_clear_and_absorbing_limits(self):
        _,_,rho = load()
        layer = dict(count=100, fractions={'C':1.})
        samples = {b:dict(layers=[layer],backing=b) for b in ('air','reflector')}
        engine = Transport(samples, rho)
        c = np.zeros((len(WL),len(INKS),2))
        n = engine.n
        r0 = ((n-1)/(n+1))**2
        # Exact incident-angle reflectance of an incoherent transparent sheet.
        x, w = np.polynomial.legendre.leggauss(96)
        u = (x[:,None]+1)/2
        t = np.sqrt(1-(1-u*u)/n**2)
        f = .5*((u-n*t)/(u+n*t))**2+.5*((n*u-t)/(n*u+t))**2
        rbar = w @ (u * 2*f/(1+f))
        bare = 2*r0/(1+r0)
        backed = bare+(1-bare)*rho*(1-rbar)/(1-rho*rbar)
        pred = engine.simulate(c,.5,524288,4391)
        print('clear (air/plate) max abs error:',np.max(abs(pred-np.column_stack([bare, backed])),axis=0))
        np.testing.assert_allclose(pred[:,0],bare,atol=.0006)
        np.testing.assert_allclose(pred[:,1],backed,atol=.0016)
        c[:,:,:1] = 1.
        p = engine.simulate(c,.5,1024,997)
        np.testing.assert_allclose(p,np.column_stack([r0,r0]),atol=1.e-6)

    def test_previous_renderer(self):
        specs,_,rho = load()
        archive = read_csv(HERE/'baseline/render_normal.csv', 'wavelength_nm')
        names = [f'{k}层黄+足够厚白' for k in range(10,51,10)]+['100层 半蓝半白']
        engine = Transport({k:specs[k] for k in names},rho,n=np.full(len(WL),1.45))
        ref = [[float(archive[str(w)][name]) for w in WL] for name in names]
        pred = engine.simulate(start_materials(),.4,524288,9991)
        err = pred.T-np.array(ref)
        print('archived Render (n=1.45,g=0.4) sample RMSE [pp]',100*np.sqrt((err**2).mean(axis=1)))
        self.assertLess(np.sqrt((err**2).mean()),.0015)

    def test_crn_limit_and_layer_invariance(self):
        layer = lambda k:dict(count=k,fractions={'W':1.})
        single = {'a':dict(layers=[layer(40)],backing='air')}
        double = {'a':dict(layers=[layer(10),layer(30)],backing='air')}
        rho = np.zeros(len(WL))
        a = Transport(single,rho)
        b = Transport(double,rho)
        coeff = start_materials()
        vals,j = a.simulate(coeff,.5,8192,323,True)
        np.testing.assert_allclose(vals,b.simulate(coeff,.5,8192,323),atol=.0002)
        self.assertTrue(np.all(j[:,:,:8]==0))
        # More absorption at fixed scattering should decrease reflectance on average.
        self.assertLess(j[:,:,8].mean(),0)


if __name__=='__main__':
    unittest.main()
