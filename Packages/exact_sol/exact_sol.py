"""Exact solutions for numerical tests.

Example 5.1 convergence test (2D) of the Maxwell-Schrödinger system:
  Ψ = e^{-it/2} sin(πx/2) sin(πy/2)
  A = cos(πt) [cos(πx/3) sin(πy/2), sin(πx/2) cos(πy/3)]
  E = -∂_tA = π sin(πt) [cos(πx/3) sin(πy/2), sin(πx/2) cos(πy/3)]
  V = 0

Domain: Ω = (0,2)², T = 1.

Section 4.1 (2018-SIAM-2D) initial conditions (no exact solution):
  Ψ(0) = 2√2 sin(πx₁) sin(πx₂)
  A(0) = (10x₁x₂(1-x₂), 10x₁x₂(1-x₁))
  ∂_tA(0) = (0, 0)  =>  E(0) = (0, 0)
  V = 0
"""

import numpy as np
from ngsolve import (
    CF,
    CoefficientFunction,
    cos,
    exp,
    sin,
    sqrt,
    x,
    y,
)

pi = np.pi


# ============================================================
# Example 5.1: convergence-test exact solutions
# ============================================================
def _exact_u_sch_maxwell_sin(t):
    """Ψ = e^{-it/2} sin(πx/2) sin(πy/2)."""
    S = sin(pi * x / 2) * sin(pi * y / 2)
    return exp(-0.5j * t) * S


def _exact_a_sch_maxwell_sin(t):
    """A = cos(πt) [cos(πx/3)sin(πy/2), sin(πx/2)cos(πy/3)]."""
    A1 = cos(pi * t) * cos(pi * x / 3) * sin(pi * y / 2)
    A2 = cos(pi * t) * sin(pi * x / 2) * cos(pi * y / 3)
    return CF((A1, A2))


def _exact_e_sch_maxwell_sin(t):
    """E = -∂_tA = π sin(πt) [cos(πx/3)sin(πy/2), sin(πx/2)cos(πy/3)]."""
    E1 = pi * sin(pi * t) * cos(pi * x / 3) * sin(pi * y / 2)
    E2 = pi * sin(pi * t) * sin(pi * x / 2) * cos(pi * y / 3)
    return CF((E1, E2))


def _exact_v_sch_maxwell_sin(t):
    """V = 0."""
    return CF(0)


def _exact_f_sch_maxwell_sin(t):
    """Source term f for Schrödinger equation.

    f = i∂_tΨ - ½(i∇-A)²Ψ - VΨ
      = e^{-it/2}[(½ - π²/4)S + i/2(∇·A)S + iA·∇S - ½|A|²S]

    where S = sin(πx/2)sin(πy/2).
    """
    S = sin(pi * x / 2) * sin(pi * y / 2)
    C = cos(pi * t)

    # A components
    A1 = C * cos(pi * x / 3) * sin(pi * y / 2)
    A2 = C * sin(pi * x / 2) * cos(pi * y / 3)

    # |A|²
    A_sq = A1 * A1 + A2 * A2

    # ∇·A = ∂_xA₁ + ∂_yA₂
    div_A = C * (-pi / 3) * sin(pi * x / 3) * sin(pi * y / 2) + \
            C * sin(pi * x / 2) * (-pi / 3) * sin(pi * y / 3)

    # ∇S = (∂_xS, ∂_yS)
    dS_dx = (pi / 2) * cos(pi * x / 2) * sin(pi * y / 2)
    dS_dy = sin(pi * x / 2) * (pi / 2) * cos(pi * y / 2)

    # A·∇S
    A_dot_gradS = A1 * dS_dx + A2 * dS_dy

    # f = e^{-it/2} * [...]
    bracket = (0.5 - pi**2 / 4) * S + 0.5j * div_A * S + 1j * A_dot_gradS - 0.5 * A_sq * S
    return exp(-0.5j * t) * bracket


def _exact_g_sch_maxwell_sin(t):
    """Source term g for Maxwell equation (2-component vector).

    g = ∂_ttA + ∇×(∇×A) - Re[Ψ*(i∇-A)Ψ]
      = ∂_ttA + ∇×(∇×A) + S²A

    where S = sin(πx/2)sin(πy/2), since Re[Ψ*(i∇Ψ)] = 0 and
    Re[-Ψ*AΨ] = -|Ψ|²A = -S²A.

    Explicitly:
      g₁ = cos(πt)[-3π²/4 cos(πx/3)sin(πy/2) - π²/6 cos(πx/2)sin(πy/3) + S²cos(πx/3)sin(πy/2)]
      g₂ = cos(πt)[-3π²/4 sin(πx/2)cos(πy/3) - π²/6 sin(πx/3)cos(πy/2) + S²sin(πx/2)cos(πy/3)]
    """
    S = sin(pi * x / 2) * sin(pi * y / 2)
    S2 = S * S
    C = cos(pi * t)

    g1 = C * (
        -3 * pi**2 / 4 * cos(pi * x / 3) * sin(pi * y / 2)
        - pi**2 / 6 * cos(pi * x / 2) * sin(pi * y / 3)
        + S2 * cos(pi * x / 3) * sin(pi * y / 2)
    )
    g2 = C * (
        -3 * pi**2 / 4 * sin(pi * x / 2) * cos(pi * y / 3)
        - pi**2 / 6 * sin(pi * x / 3) * cos(pi * y / 2)
        + S2 * sin(pi * x / 2) * cos(pi * y / 3)
    )
    return CF((g1, g2))


# ============================================================
# Section 4.1: 2018-SIAM-2D initial conditions (no source terms)
# ============================================================
def _exact_u_siam2d(t):
    """Initial condition only: Ψ(0) = 2√2 sin(πx₁)sin(πx₂).

    No exact solution known for t > 0. Use only for conservation tests.
    """
    return 2 * sqrt(CF(2)) * sin(pi * x) * sin(pi * y)


def _exact_a_siam2d(t):
    """A(0) = (10x₁x₂(1-x₂), 10x₁x₂(1-x₁))."""
    A1 = 10 * x * y * (1 - y)
    A2 = 10 * x * y * (1 - x)
    return CF((A1, A2))


def _exact_e_siam2d(t):
    """E(0) = -∂_tA(0) = -(0, 0) = (0, 0)."""
    return CF((0, 0))


def _exact_v_siam2d(t):
    """V = 0."""
    return CF(0)


def _exact_f_zero(t):
    """Zero source term."""
    return CF(0)


def _exact_g_zero(t):
    """Zero source term (2D vector)."""
    return CF((0, 0))


# ============================================================
# Placeholder initial-condition-only test (iniSoliton)
# ============================================================
def _exact_u_ini_soliton(t):
    return 2 * sqrt(CF(2)) * sin(pi * x) * sin(pi * y)


def _exact_a_ini_soliton(t):
    return CF((0, 0))


def _exact_e_ini_soliton(t):
    return CF((0, 0))


def _exact_v_ini_soliton(t):
    return CF(0)


# ============================================================
# Dictionaries
# ============================================================
Exact_u_Dict = {
    "Sch-Maxwell-sin": _exact_u_sch_maxwell_sin,
    "2018-SIAM-2D": _exact_u_siam2d,
    "iniSoliton": _exact_u_ini_soliton,
}

Exact_a_Dict = {
    "Sch-Maxwell-sin": _exact_a_sch_maxwell_sin,
    "2018-SIAM-2D": _exact_a_siam2d,
    "iniSoliton": _exact_a_ini_soliton,
}

Exact_e_Dict = {
    "Sch-Maxwell-sin": _exact_e_sch_maxwell_sin,
    "2018-SIAM-2D": _exact_e_siam2d,
    "iniSoliton": _exact_e_ini_soliton,
}

Exact_V_Dict = {
    "Sch-Maxwell-sin": _exact_v_sch_maxwell_sin,
    "2018-SIAM-2D": _exact_v_siam2d,
    "iniSoliton": _exact_v_ini_soliton,
}

Exact_f_Dict = {
    "Sch-Maxwell-sin": _exact_f_sch_maxwell_sin,
    "2018-SIAM-2D": _exact_f_zero,
    "iniSoliton": _exact_f_zero,
}

Exact_g_Dict = {
    "Sch-Maxwell-sin": _exact_g_sch_maxwell_sin,
    "2018-SIAM-2D": _exact_g_zero,
    "iniSoliton": _exact_g_zero,
}

# Lagrange multiplier placeholders (λ₁, λ₂)
Exact_k0_Dict = {
    "Sch-Maxwell-sin": lambda t: CF(0),
    "2018-SIAM-2D": lambda t: CF(0),
    "iniSoliton": lambda t: CF(0),
}

Exact_k1_Dict = {
    "Sch-Maxwell-sin": lambda t: CF(0),
    "2018-SIAM-2D": lambda t: CF(0),
    "iniSoliton": lambda t: CF(0),
}
