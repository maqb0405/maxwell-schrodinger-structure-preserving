"""Degree-4 reference: solve the field blocks and both scalar constraints."""
import json
import time

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from runners.spatial import Space, weights


def derivative(nodes, points):
    out = np.empty((len(points), len(nodes)-1))
    for j, origin in enumerate(nodes[1:]):
        other = np.delete(nodes, j+1)
        out[:, j] = sum(np.prod(points[:, None]-np.delete(other, i), axis=1)
                        for i in range(len(other)))/np.prod(origin-other)
    return out


class Step:
    def __init__(self, s, n):
        k = 4
        self.s, self.dt = s, 1/n
        x, w = np.polynomial.legendre.leggauss(k)
        y, v = np.polynomial.legendre.leggauss(2*k)
        x, y = (1+x)/2, (1+y)/2
        self.nodes = np.r_[0., x]
        self.d1, self.d2 = (derivative(self.nodes, q) for q in (x, y))
        self.w1, self.w2 = w/2, v/2
        self.b = weights(self.nodes, y)[:, 1:]
        self.end = weights(self.nodes, [1])[0, 1:]
        self.proj = weights(x, y).T*v[None, :]/w[:, None]
        eye, ic = sp.eye(k), sp.eye(s.mc.shape[0])
        self.zlu = splu((sp.kron(self.d1, s.m)+.5j*self.dt*sp.kron(eye, s.k)).tocsc())
        self.emlu = splu(sp.bmat([[sp.kron(self.d1, ic), self.dt*sp.kron(eye, ic)],
                                  [-self.dt*sp.kron(eye, s.cc), sp.kron(self.d1, s.mc)]], format='csc'))

    def advance(self, z, a, e):
        s, h, b = self.s, self.dt, self.b
        kz, ce = s.k@z, s.cc@a
        ra = -h*np.tile(e, 4)
        zero = (np.zeros((4, len(z)), complex), np.zeros((4, len(a))), np.zeros((4, len(e))))

        def fields(lm, guess):
            dz, da, de = guess
            l1, l2 = lm
            for _ in range(20):
                nz, nj = s.nonlinear((z+b@dz).T, (a+b@da).T)
                rhs = -.5j*kz+(-1j+l2)*(self.proj@nz)
                if l1 or l2:
                    zp = (z+dz).T
                    rhs += l1*(s.m@zp).T+.5*l2*(s.k@zp).T
                newz = self.zlu.solve(h*rhs.ravel()).reshape(4, -1)
                ae = self.emlu.solve(np.r_[ra, (h*(ce+self.proj@nj)).ravel()]).reshape(2, 4, -1)
                err = max(np.max(abs(u-v)) for u, v in zip((newz, *ae), (dz, da, de)))
                dz, da, de = newz, ae[0], ae[1]
                if err < 2e-16:
                    return dz, da, de
            raise ArithmeticError(('physical stage iteration', err))

        def moments(inc):
            # The two scalar test rows in _build_form; derivatives are on [0,1].
            dz, da, _ = inc
            ddz = self.d1@dz
            zp = (z+dz).T
            nz, _ = s.nonlinear((z+b@dz).T, (a+b@da).T)
            def term(w, v, f):
                return np.einsum('i,ij,ij->', w, v.conj(), f).real
            return np.array([term(self.w1, ddz, (s.m@zp).T),
                             term(self.w1, ddz, .5*(s.k@zp).T)+term(self.w2, self.d2@dz, nz)])

        # Predict at zero multipliers, then correct the two scalar moment equations.
        lm = np.zeros(2)
        inc = fields(lm, zero)
        r = moments(inc)
        predictor_r = max(abs(r))
        if predictor_r > 2e-18:
            eps = 1e-5
            jac = np.column_stack([(moments(fields(eps*col, inc))-r)/eps for col in np.eye(2)])
            for _ in range(3):
                lm -= np.linalg.solve(jac, r)
                inc = fields(lm, inc)
                r = moments(inc)
                if max(abs(r)) < 2e-18:
                    break
        if not np.all(np.isfinite(r)) or max(abs(r)) > 5e-17:
            raise ArithmeticError(('two scalar constraints', r, lm))
        return inc, lm, predictor_r, max(abs(r))


def solve(n, directory):
    start = time.perf_counter()
    s = Space(directory / "spatial.npz")
    step = Step(s, n)
    state = tuple(v.copy() for v in s.start)
    invariants = np.array(s.invariants(*state))
    max_drifts = np.zeros(2)
    lm = np.empty((n, 2))
    logs = np.empty((n, 2))
    for i in range(n):
        inc, lm[i], logs[i, 0], logs[i, 1] = step.advance(*state)
        state = tuple(left+step.end@delta for left, delta in zip(state, inc))
        max_drifts = np.maximum(max_drifts, np.abs(np.array(s.invariants(*state))-invariants))
    stats = dict(k=4, N=n, T=1, spatial_order=1, Ns=8, elements=138,
                 predictor_max_constraint=float(logs[:, 0].max()),
                 constrained_max_constraint=float(logs[:, 1].max()),
                 max_abs_multipliers=np.max(abs(lm), axis=0).tolist(),
                 max_mass_energy_drifts=max_drifts.tolist(), seconds=time.perf_counter()-start)
    dest = directory / ("k4_N%d.npz" % n)
    with dest.with_suffix(".part").open("wb") as stream:
        np.savez(stream, end_z=state[0], end_a=state[1], end_e=state[2],
                 lm=lm, constraints=logs, stats=json.dumps(stats))
    dest.with_suffix(".part").replace(dest)
    print(json.dumps(stats), flush=True)


def compute(directory):
    for n in (800, 1600):
        solve(n, directory)
