"""Damped Newton iteration shared by the two boundary-condition variants."""

import math

from ngsolve import Projector


def solve_damped_newton(gfu, form, free_dofs, tolerance, max_iterations):
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Newton tolerance must be finite and positive")
    if max_iterations < 1:
        raise ValueError("Newton maximum iterations must be positive")

    res = gfu.vec.CreateVector()
    du = gfu.vec.CreateVector()
    trial = gfu.vec.CreateVector()
    trial_res = gfu.vec.CreateVector()
    projector = Projector(free_dofs, True)
    history = []
    step_norm = 0.0

    def residual_at(vec, result):
        form.Apply(vec, result)
        # Prescribed boundary rows are reactions, not equations to be solved.
        result.data = projector * result
        return result.Norm()

    def finish(converged, iterations, reason):
        return {
            "converged": converged,
            "iterations": iterations,
            "residual_norm": res_norm,
            "step_norm": step_norm,
            "reason": reason,
            "history": history,
        }

    res_norm = residual_at(gfu.vec, res)
    if not math.isfinite(res_norm):
        return finish(False, 0, "nonfinite_residual")
    if res_norm == 0.0:
        return finish(True, 0, "converged")

    for it in range(max_iterations):
        form.AssembleLinearization(gfu.vec)
        du.data = form.mat.Inverse(free_dofs) * res
        du.data = projector * du
        correction_norm = du.Norm()
        if not math.isfinite(correction_norm):
            return finish(False, it + 1, "nonfinite_correction")

        # A root accurate to roundoff need not allow a further residual decrease.
        if correction_norm <= tolerance and res_norm <= tolerance:
            step_norm = 0.0
            history.append({
                "iteration": it + 1, "correction_norm": correction_norm,
                "step_norm": 0.0, "residual_norm": res_norm,
                "alpha": 0.0, "accepted": False,
            })
            return finish(True, it + 1, "converged")

        alpha = 1.0
        accepted = False
        for _ in range(8):
            trial.data = gfu.vec
            trial.data -= alpha * du
            trial_norm = residual_at(trial, trial_res)
            if math.isfinite(trial_norm) and trial_norm < res_norm:
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            # Keep the last accepted iterate; do not take an untested full step.
            history.append({
                "iteration": it + 1, "correction_norm": correction_norm,
                "step_norm": 0.0, "residual_norm": res_norm,
                "alpha": 0.0, "accepted": False,
            })
            step_norm = 0.0
            return finish(False, it + 1, "line_search_failed")

        gfu.vec.data = trial
        res.data = trial_res
        res_norm = trial_norm
        step_norm = alpha * correction_norm
        history.append({
            "iteration": it + 1, "correction_norm": correction_norm,
            "step_norm": step_norm, "residual_norm": res_norm,
            "alpha": alpha, "accepted": True,
        })
        if it < 3 or it % 10 == 0 or alpha < 1.0:
            print(
                f"    Newton it {it:3d}: |step|={step_norm:.4e}, "
                f"|res|={res_norm:.4e}, alpha={alpha:.6f}",
                flush=True,
            )
        if step_norm <= tolerance and res_norm <= tolerance:
            return finish(True, it + 1, "converged")

    return finish(False, max_iterations, "maximum_iterations")
