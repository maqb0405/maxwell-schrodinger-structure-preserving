"""Conservative Gauss finite element method for Maxwell-Schrödinger equations.

The two scalar Lagrange multipliers impose the discrete mass and energy
constraints described in the manuscript.
"""

import operator
import os
import sys
from functools import reduce

import numpy as np

sys.path.append(
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Packages")
)

from ngsolve import *  # noqa: F401,F403
from gauss_quadrature.gauss_legendre import (
    diff_lagrange_basis_matrix,
    generate_gauss_formula,
    lagrange_basis,
)


class MSGaussConservative:
    def __init__(
        self,
        mesh,
        order,
        k,
        dt,
        N_T,
        exact_u_re,
        exact_u_im,
        exact_a,
        exact_e,
        V_func,
        f_re_func=None,
        f_im_func=None,
        g_func=None,
        enforce_invariants=True,
        newton_tol=1e-10,
        newton_maxiter=50,
        bonus_intorder=None,
    ):
        self.mesh = mesh
        self.order = order
        self.k = k
        self.dt = dt
        self.N_T = N_T

        self.exact_u_re = exact_u_re
        self.exact_u_im = exact_u_im
        self.exact_a = exact_a
        self.exact_e = exact_e
        self.V_func = V_func
        self.f_re_func = f_re_func
        self.f_im_func = f_im_func
        self.g_func = g_func
        self.enforce_invariants = enforce_invariants

        self.newton_tol = newton_tol
        self.newton_maxiter = newton_maxiter
        self.bio = bonus_intorder if bonus_intorder else 2 * order + 4

        self._setup_time_integration()
        self._setup_fem_spaces()
        self._store_initial_data(0.0)

    def _setup_time_integration(self):
        k, dt = self.k, self.dt
        self.g1_nodes, self.g1_weights = generate_gauss_formula(0, dt, k)
        self.g2_nodes, self.g2_weights = generate_gauss_formula(0, dt, 2 * k)
        self.lag_nodes = np.concatenate([[0.0], self.g1_nodes])

        D = diff_lagrange_basis_matrix(self.lag_nodes)
        self.dL = D[1:, :]

        self.S = np.zeros((k + 1, 2 * k))
        for j in range(k + 1):
            for m in range(2 * k):
                self.S[j, m] = lagrange_basis(j, self.lag_nodes, self.g2_nodes[m])

        self.T_test = np.zeros((k, 2 * k))
        for i in range(k):
            for m in range(2 * k):
                self.T_test[i, m] = lagrange_basis(i, self.g1_nodes, self.g2_nodes[m])

        self.L_end = np.array(
            [lagrange_basis(j, self.lag_nodes, dt) for j in range(k + 1)]
        )

        self.dL2 = np.zeros((2 * k, k + 1))
        for m in range(2 * k):
            for j in range(k + 1):
                self.dL2[m, j] = self._eval_lagrange_deriv(
                    j, self.lag_nodes, self.g2_nodes[m]
                )

    @staticmethod
    def _eval_lagrange_deriv(j, nodes, t):
        n = len(nodes)
        result = 0.0
        for l in range(n):
            if l == j:
                continue
            term = 1.0
            for m in range(n):
                if m == j or m == l:
                    continue
                term *= (t - nodes[m]) / (nodes[j] - nodes[m])
            term /= nodes[j] - nodes[l]
            result += term
        return result

    def _setup_fem_spaces(self):
        k = self.k
        p = self.order
        mesh = self.mesh

        self.fes_h1 = H1(mesh, order=p, dirichlet=".*")
        self.fes_hc = HCurl(mesh, order=p, dirichlet=".*")

        spaces = []
        for _ in range(2 * k):
            spaces.append(H1(mesh, order=p, dirichlet=".*"))
        for _ in range(2 * k):
            spaces.append(HCurl(mesh, order=p, dirichlet=".*"))
        spaces.append(NumberSpace(mesh))
        spaces.append(NumberSpace(mesh))

        self.fes = reduce(operator.mul, spaces)

        trial_list = list(self._flatten(self.fes.TrialFunction()))
        test_list = list(self._flatten(self.fes.TestFunction()))

        self.U_re = trial_list[0:k]
        self.U_im = trial_list[k : 2 * k]
        self.A_tr = trial_list[2 * k : 3 * k]
        self.E_tr = trial_list[3 * k : 4 * k]
        self.lam1 = trial_list[4 * k]
        self.lam2 = trial_list[4 * k + 1]

        self.V_re = test_list[0:k]
        self.V_im = test_list[k : 2 * k]
        self.W_A = test_list[2 * k : 3 * k]
        self.W_E = test_list[3 * k : 4 * k]
        self.eta1 = test_list[4 * k]
        self.eta2 = test_list[4 * k + 1]

        self.gfu = GridFunction(self.fes)
        self.ure_n = GridFunction(self.fes_h1)
        self.uim_n = GridFunction(self.fes_h1)
        self.A_n = GridFunction(self.fes_hc)
        self.E_n = GridFunction(self.fes_hc)

    @staticmethod
    def _flatten(obj):
        if isinstance(obj, (tuple, list)):
            for item in obj:
                yield from MSGaussConservative._flatten(item)
        else:
            yield obj

    def _get_gfu_components(self):
        return list(self._flatten(self.gfu.components))

    def _store_initial_data(self, t):
        self.ure_n.Set(self.exact_u_re(t))
        self.uim_n.Set(self.exact_u_im(t))
        self.A_n.Set(self.exact_a(t))
        self.E_n.Set(self.exact_e(t))

    def _dt_at_g1(self, i):
        dt_ure = float(self.dL[i, 0]) * self.ure_n
        dt_uim = float(self.dL[i, 0]) * self.uim_n
        dt_A = float(self.dL[i, 0]) * self.A_n
        dt_E = float(self.dL[i, 0]) * self.E_n
        grad_dt_ure = float(self.dL[i, 0]) * grad(self.ure_n)
        grad_dt_uim = float(self.dL[i, 0]) * grad(self.uim_n)
        for j in range(self.k):
            c = float(self.dL[i, j + 1])
            dt_ure = dt_ure + c * self.U_re[j]
            dt_uim = dt_uim + c * self.U_im[j]
            dt_A = dt_A + c * self.A_tr[j]
            dt_E = dt_E + c * self.E_tr[j]
            grad_dt_ure = grad_dt_ure + c * grad(self.U_re[j])
            grad_dt_uim = grad_dt_uim + c * grad(self.U_im[j])
        return dt_ure, dt_uim, dt_A, dt_E, grad_dt_ure, grad_dt_uim

    def _interpolate_on_g2(self, m):
        s0 = float(self.S[0, m])
        ure_m = s0 * self.ure_n
        uim_m = s0 * self.uim_n
        A_m = s0 * self.A_n
        grad_ure_m = s0 * grad(self.ure_n)
        grad_uim_m = s0 * grad(self.uim_n)
        dt_ure_m = float(self.dL2[m, 0]) * self.ure_n
        dt_uim_m = float(self.dL2[m, 0]) * self.uim_n
        grad_dt_ure_m = float(self.dL2[m, 0]) * grad(self.ure_n)
        grad_dt_uim_m = float(self.dL2[m, 0]) * grad(self.uim_n)

        for j in range(self.k):
            sj = float(self.S[j + 1, m])
            dj = float(self.dL2[m, j + 1])
            ure_m = ure_m + sj * self.U_re[j]
            uim_m = uim_m + sj * self.U_im[j]
            A_m = A_m + sj * self.A_tr[j]
            grad_ure_m = grad_ure_m + sj * grad(self.U_re[j])
            grad_uim_m = grad_uim_m + sj * grad(self.U_im[j])
            dt_ure_m = dt_ure_m + dj * self.U_re[j]
            dt_uim_m = dt_uim_m + dj * self.U_im[j]
            grad_dt_ure_m = grad_dt_ure_m + dj * grad(self.U_re[j])
            grad_dt_uim_m = grad_dt_uim_m + dj * grad(self.U_im[j])

        return (
            ure_m,
            uim_m,
            A_m,
            grad_ure_m,
            grad_uim_m,
            dt_ure_m,
            dt_uim_m,
            grad_dt_ure_m,
            grad_dt_uim_m,
        )

    def _build_form(self, t_base):
        k = self.k
        dx_b = dx(bonus_intorder=self.bio)
        a = BilinearForm(self.fes)

        for i in range(k):
            w1 = float(self.g1_weights[i])
            t_i = t_base + self.g1_nodes[i]
            V_i = self.V_func(t_i)

            dt_ure, dt_uim, dt_A, dt_E, grad_dt_ure, grad_dt_uim = self._dt_at_g1(i)

            ure_i = self.U_re[i]
            uim_i = self.U_im[i]
            A_i = self.A_tr[i]
            E_i = self.E_tr[i]

            # Base system
            a += w1 * (-dt_uim * self.V_re[i]) * dx_b
            a += w1 * (-0.5 * InnerProduct(grad(ure_i), grad(self.V_re[i]))) * dx_b
            a += w1 * (-V_i * ure_i * self.V_re[i]) * dx_b

            a += w1 * (dt_ure * self.V_im[i]) * dx_b
            a += w1 * (-0.5 * InnerProduct(grad(uim_i), grad(self.V_im[i]))) * dx_b
            a += w1 * (-V_i * uim_i * self.V_im[i]) * dx_b

            if self.f_re_func is not None:
                a += w1 * (-self.f_re_func(t_i) * self.V_re[i]) * dx_b
            if self.f_im_func is not None:
                a += w1 * (-self.f_im_func(t_i) * self.V_im[i]) * dx_b

            a += w1 * InnerProduct(dt_A, self.W_A[i]) * dx_b
            a += w1 * InnerProduct(E_i, self.W_A[i]) * dx_b
            a += w1 * InnerProduct(dt_E, self.W_E[i]) * dx_b
            a += w1 * (-curl(A_i) * curl(self.W_E[i])) * dx_b

            if self.g_func is not None:
                a += w1 * InnerProduct(self.g_func(t_i), self.W_E[i]) * dx_b

            if self.enforce_invariants:
                # lambda_1 i psi contribution
                a += w1 * (self.lam1 * uim_i * self.V_re[i]) * dx_b
                a += w1 * (-self.lam1 * ure_i * self.V_im[i]) * dx_b

                # lambda_2 i H psi contribution: +lambda_2 * b on real test,
                # -lambda_2 * a on imaginary test.
                a += w1 * self.lam2 * (
                    0.5 * InnerProduct(grad(uim_i), grad(self.V_re[i]))
                    + V_i * uim_i * self.V_re[i]
                ) * dx_b
                a += w1 * self.lam2 * (
                    -0.5 * InnerProduct(grad(ure_i), grad(self.V_im[i]))
                    - V_i * ure_i * self.V_im[i]
                ) * dx_b

                # Constraint (33): mass
                a += w1 * (dt_ure * ure_i + dt_uim * uim_i) * self.eta1 * dx_b

                # Linear part of constraint (34): energy
                a += (
                    0.5
                    * w1
                    * (
                        InnerProduct(grad(ure_i), grad_dt_ure)
                        + InnerProduct(grad(uim_i), grad_dt_uim)
                    )
                    * self.eta2
                    * dx_b
                )
                a += w1 * V_i * (ure_i * dt_ure + uim_i * dt_uim) * self.eta2 * dx_b

        for m in range(2 * k):
            w2 = float(self.g2_weights[m])
            (
                ure_m,
                uim_m,
                A_m,
                grad_ure_m,
                grad_uim_m,
                dt_ure_m,
                dt_uim_m,
                grad_dt_ure_m,
                grad_dt_uim_m,
            ) = self._interpolate_on_g2(m)

            A_sq = InnerProduct(A_m, A_m)
            psi_sq = ure_m * ure_m + uim_m * uim_m

            for i in range(k):
                T_im = float(self.T_test[i, m])
                if abs(T_im) < 1e-16:
                    continue
                c = w2 * T_im

                a += c * (-0.5 * A_sq * ure_m * self.V_re[i]) * dx_b
                a += c * (-0.5 * InnerProduct(A_m, grad_uim_m) * self.V_re[i]) * dx_b
                a += c * (
                    0.5 * uim_m * InnerProduct(A_m, grad(self.V_re[i]))
                ) * dx_b

                a += c * (-0.5 * A_sq * uim_m * self.V_im[i]) * dx_b
                a += c * (
                    0.5 * InnerProduct(A_m, grad_ure_m) * self.V_im[i]
                ) * dx_b
                a += c * (
                    -0.5 * ure_m * InnerProduct(A_m, grad(self.V_im[i]))
                ) * dx_b

                J_m = uim_m * grad_ure_m - ure_m * grad_uim_m - psi_sq * A_m
                a += c * InnerProduct(J_m, self.W_E[i]) * dx_b

                if self.enforce_invariants:
                    # lambda_2 nonlinear coupling
                    a += c * self.lam2 * (
                        0.5 * A_sq * uim_m * self.V_re[i]
                        - 0.5 * InnerProduct(A_m, grad_ure_m) * self.V_re[i]
                        - 0.5 * ure_m * InnerProduct(A_m, grad(self.V_re[i]))
                    ) * dx_b
                    a += c * self.lam2 * (
                        -0.5 * A_sq * ure_m * self.V_im[i]
                        - 0.5 * InnerProduct(A_m, grad_uim_m) * self.V_im[i]
                        + 0.5 * uim_m * InnerProduct(A_m, grad(self.V_im[i]))
                    ) * dx_b

            if self.enforce_invariants:
                energy_nl = (
                    0.5 * A_sq * (ure_m * dt_ure_m + uim_m * dt_uim_m)
                    + 0.5 * InnerProduct(A_m, grad_uim_m) * dt_ure_m
                    - 0.5 * uim_m * InnerProduct(A_m, grad_dt_ure_m)
                    - 0.5 * InnerProduct(A_m, grad_ure_m) * dt_uim_m
                    + 0.5 * ure_m * InnerProduct(A_m, grad_dt_uim_m)
                )
                a += w2 * energy_nl * self.eta2 * dx_b

        return a

    def _set_initial_guess_exact(self, t_base):
        k = self.k
        comp = self._get_gfu_components()
        for j in range(k):
            t_j = t_base + self.g1_nodes[j]
            comp[j].Set(self.exact_u_re(t_j))
            comp[k + j].Set(self.exact_u_im(t_j))
            comp[2 * k + j].Set(self.exact_a(t_j))
            comp[3 * k + j].Set(self.exact_e(t_j))
        comp[4 * k].vec.FV().NumPy()[:] = 0.0
        comp[4 * k + 1].vec.FV().NumPy()[:] = 0.0

    def _set_initial_guess_constant(self):
        k = self.k
        comp = self._get_gfu_components()
        for j in range(k):
            comp[j].Set(self.ure_n)
            comp[k + j].Set(self.uim_n)
            comp[2 * k + j].Set(self.A_n)
            comp[3 * k + j].Set(self.E_n)
        comp[4 * k].vec.FV().NumPy()[:] = 0.0
        comp[4 * k + 1].vec.FV().NumPy()[:] = 0.0

    def _newton_solve(self, a):
        res = self.gfu.vec.CreateVector()
        du = self.gfu.vec.CreateVector()
        trial = self.gfu.vec.CreateVector()
        trial_res = self.gfu.vec.CreateVector()

        a.Apply(self.gfu.vec, res)
        res_norm = res.Norm()
        for it in range(self.newton_maxiter):
            a.AssembleLinearization(self.gfu.vec)
            inv = a.mat.Inverse(self.fes.FreeDofs())
            du.data = inv * res

            alpha = 1.0
            accepted = False
            for _ in range(8):
                trial.data = self.gfu.vec
                trial.data -= alpha * du
                a.Apply(trial, trial_res)
                trial_norm = trial_res.Norm()
                if trial_norm < res_norm:
                    accepted = True
                    break
                alpha *= 0.5

            if accepted:
                self.gfu.vec.data = trial
                res.data = trial_res
                res_norm = trial_norm
            else:
                self.gfu.vec.data -= du
                a.Apply(self.gfu.vec, res)
                res_norm = res.Norm()

            err = alpha * du.Norm() if accepted else du.Norm()
            if it < 3 or it % 10 == 0 or err < self.newton_tol or alpha < 1.0:
                if accepted and alpha < 1.0:
                    print(
                        f"    Newton it {it:3d}: |du| = {err:.4e}, alpha = {alpha:.3f}",
                        flush=True,
                    )
                else:
                    print(f"    Newton it {it:3d}: |du| = {err:.4e}", flush=True)
            if err < self.newton_tol:
                return True, it + 1

        print(
            f"  WARNING: Newton did not converge ({self.newton_maxiter} iters, |du|={err:.3e})",
            flush=True,
        )
        return False, self.newton_maxiter

    def _extrapolate_to_step_end(self):
        k = self.k
        comp = self._get_gfu_components()
        fields = [
            (self.ure_n, 0),
            (self.uim_n, k),
            (self.A_n, 2 * k),
            (self.E_n, 3 * k),
        ]
        for prev_gf, offset in fields:
            tmp = prev_gf.vec.CreateVector()
            tmp.data = float(self.L_end[0]) * prev_gf.vec
            for j in range(k):
                tmp.data += float(self.L_end[j + 1]) * comp[offset + j].vec
            prev_gf.vec.data = tmp

    def compute_errors(self, t):
        psi_re_ex = self.exact_u_re(t)
        psi_im_ex = self.exact_u_im(t)
        A_ex = self.exact_a(t)
        E_ex = self.exact_e(t)

        err_psi = sqrt(
            Integrate(
                (self.ure_n - psi_re_ex) ** 2 + (self.uim_n - psi_im_ex) ** 2,
                self.mesh,
                order=2 * self.order + 4,
            )
        )
        err_A = sqrt(
            Integrate(
                InnerProduct(self.A_n - A_ex, self.A_n - A_ex),
                self.mesh,
                order=2 * self.order + 4,
            )
        )
        err_E = sqrt(
            Integrate(
                InnerProduct(self.E_n - E_ex, self.E_n - E_ex),
                self.mesh,
                order=2 * self.order + 4,
            )
        )
        return err_psi, err_A, err_E

    def solve(self, use_exact_init_guess=False):
        self.errors = []

        for n in range(self.N_T):
            t_base = n * self.dt
            t_end = t_base + self.dt
            print(f"  Step {n+1}/{self.N_T}: [{t_base:.4f}, {t_end:.4f}]", flush=True)

            a = self._build_form(t_base)
            if use_exact_init_guess:
                self._set_initial_guess_exact(t_base)
            else:
                self._set_initial_guess_constant()

            converged, n_it = self._newton_solve(a)
            print(f"    Newton done ({n_it} iters, converged={converged})", flush=True)

            self._extrapolate_to_step_end()
            errs = self.compute_errors(t_end)
            self.errors.append(errs)
            print(
                f"    L2 errors: |psi|={errs[0]:.4e}, |A|={errs[1]:.4e}, |E|={errs[2]:.4e}",
                flush=True,
            )

        return self.errors
