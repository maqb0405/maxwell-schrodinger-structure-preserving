"""Use a one-step unconstrained solution only as the constrained Newton guess."""
import math
import time


PHASE_COLUMNS = ["predictor_iterations", "corrector_iterations", "predictor_seconds",
                 "corrector_seconds", "predictor_residual_norm", "predictor_step_norm",
                 "predictor_correction_norm"]


def _predict(method, t0):
    predictor = type(method)(
        mesh=method.mesh, order=method.order, k=method.k, dt=method.dt, N_T=1,
        exact_u_re=method.exact_u_re, exact_u_im=method.exact_u_im,
        exact_a=method.exact_a, exact_e=method.exact_e, V_func=method.V_func,
        f_re_func=method.f_re_func, f_im_func=method.f_im_func, g_func=method.g_func,
        enforce_invariants=False, bonus_intorder=method.bio,
        newton_tol=method.newton_tol, newton_maxiter=method.newton_maxiter)
    for name in ("ure_n", "uim_n", "A_n", "E_n"):
        getattr(predictor, name).vec.data = getattr(method, name).vec
    predictor._set_initial_guess_constant()
    ok, _ = predictor._newton_solve(predictor._build_form(t0))
    if ok:
        # Only field stages cross over. Both multiplier guesses are reset to zero.
        method._set_initial_guess_constant()
        src = predictor._get_gfu_components()
        dst = method._get_gfu_components()
        if len(src) != 4 * method.k or len(dst) != len(src) + 2:
            raise ValueError("Unexpected predictor/corrector stage layout")
        for dest, source in zip(dst, src):
            dest.vec.data = source.vec
    return predictor.last_newton_result


def _correct(method, t0):
    method._newton_solve(method._build_form(t0))
    return method.last_newton_result


def solve_stages(method, t0, n, record):
    stats, history = {}, []
    for phase, action in (("predictor", _predict), ("corrector", _correct)):
        print("  Step {} {}: started".format(n, phase), flush=True)
        record(n, phase, "newton_started")
        start = time.perf_counter()
        try:
            result = action(method, t0)
        except (Exception, KeyboardInterrupt) as exc:
            record(n, phase, "newton_failed", seconds=time.perf_counter() - start,
                   reason="{}: {}".format(type(exc).__name__, exc))
            raise
        seconds = time.perf_counter() - start
        res, update = result["residual_norm"], result["step_norm"]
        iters = result["iterations"]
        record(n, phase, "newton_finished", seconds=seconds, converged=result["converged"],
               iterations=iters, reason=result["reason"],
               residual_norm=res if math.isfinite(res) else None,
               step_norm=update if math.isfinite(update) else None)
        print("  Step {} {}: {}, iterations={}, seconds={:.2f}, |res|={:.3e}, "
              "|update|={:.3e}".format(n, phase, result["reason"], iters, seconds,
                                       res, update), flush=True)
        if not result["converged"]:
            raise RuntimeError("Step {} {} failed: {}".format(n, phase, result["reason"]))
        stats[phase + "_seconds"] = seconds
        stats[phase + "_iterations"] = iters
        prefix = "predictor_" if phase == "predictor" else ""
        stats[prefix + "residual_norm"] = res
        stats[prefix + "step_norm"] = update
        stats[prefix + "correction_norm"] = (result["history"][-1]["correction_norm"]
                                             if result["history"] else 0.0)
        for item in result["history"]:
            history.append(dict(item, phase=phase, phase_iteration=item["iteration"],
                                iteration=len(history) + 1))
    stats.update(newton_history=history, convergence_reason=result["reason"],
                 newton_iterations=stats["predictor_iterations"] + stats["corrector_iterations"])
    return stats


def write_iterations(directory, steps, atomic_csv):
    rows = (dict(item, step=step["step"], t=step["t"])
            for step in steps for item in step["newton_history"])
    atomic_csv(directory / "newton_iterations.csv", rows,
               ["step", "t", "iteration", "phase", "phase_iteration", "residual_norm",
                "correction_norm", "step_norm", "alpha", "accepted"])


def phase_totals(steps):
    totals = {}
    for phase in ("predictor", "corrector"):
        for field, prefix in (("iterations", "total"), ("seconds", "completed")):
            key = phase + "_" + field
            totals[prefix + "_" + key] = sum(row[key] for row in steps)
    return totals


def print_saved(row, target):
    print(("Saved step {step}/{target}: predictor={predictor_iterations} ({predictor_seconds:.2f}s), "
           "corrector={corrector_iterations} ({corrector_seconds:.2f}s), total_iters={newton_iterations}, "
           "step_seconds={step_seconds:.2f}, elapsed_seconds={elapsed_seconds:.2f}, |res|={residual_norm:.3e}, "
           "lambda_1={lambda_1:.6e}, lambda_2={lambda_2:.6e}, M={mass:.12e}, E={energy:.12e}, "
           "|dM|={mass_error:.3e}, |dE|={energy_error:.3e}").format(target=target, **row), flush=True)
