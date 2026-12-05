#!/usr/bin/env python3
"""Numeric checks for DGM HW2 theory identities (ELBO gap, CoV Jacobian)."""
from __future__ import annotations
import math
import numpy as np


def check_elbo_jensen_toy():
    """solutions.md warm-up: discrete 2-point ELBO gap."""
    p_xz = np.array([0.3, 0.1])
    q = np.array([0.5, 0.5])
    p_x = p_xz.sum()
    elbo = np.sum(q * np.log(p_xz / q))
    assert elbo < math.log(p_x) - 1e-12
    assert abs(np.sum(q * (p_xz / q)) - p_x) < 1e-12
    print(f"PASS ELBO Jensen toy: ELBO={elbo:.4f} < log p(x)={math.log(p_x):.4f}")


def check_gaussian_kl():
    """Closed-form KL(N(μ,σ²)||N(0,1)) = -0.5(1+log σ² - μ² - σ²)."""
    mu, logvar = 0.5, -1.0
    var = math.exp(logvar)
    kl = -0.5 * (1 + logvar - mu**2 - var)
    # Monte Carlo
    rng = np.random.default_rng(0)
    z = mu + math.sqrt(var) * rng.normal(size=200_000)
    log_q = -0.5 * (math.log(2 * math.pi) + logvar + (z - mu) ** 2 / var)
    log_p = -0.5 * (math.log(2 * math.pi) + z**2)
    kl_mc = float(np.mean(log_q - log_p))
    assert abs(kl_mc - kl) < 0.02, (kl_mc, kl)
    print(f"PASS Gaussian KL closed form≈{kl:.4f} MC≈{kl_mc:.4f}")


def check_affine_coupling_jacobian():
    """Affine coupling: x1=u1, x2=u2*exp(s(u1))+t(u1) → log|det J|=sum s(u1)."""
    u1 = np.array([0.2, -0.1])
    u2 = np.array([1.0, 0.5])
    s = 0.3 * u1  # scale net
    t = 0.1 * u1
    x1 = u1
    x2 = u2 * np.exp(s) + t
    # Finite-diff Jacobian logdet of map u→x
    def f(u):
        a, b = u[:2], u[2:]
        ss = 0.3 * a
        tt = 0.1 * a
        return np.concatenate([a, b * np.exp(ss) + tt])

    u = np.concatenate([u1, u2])
    eps = 1e-5
    J = np.zeros((4, 4))
    fu = f(u)
    for i in range(4):
        du = np.zeros(4)
        du[i] = eps
        J[:, i] = (f(u + du) - fu) / eps
    logdet_fd = np.linalg.slogdet(J)[1]
    logdet_exact = float(np.sum(s))
    assert abs(logdet_fd - logdet_exact) < 1e-4, (logdet_fd, logdet_exact)
    print(f"PASS affine coupling log|det| exact={logdet_exact:.6f} fd={logdet_fd:.6f}")


def check_change_of_variables_1d():
    """z=f(u)=2u+1, u~N(0,1) ⇒ log p(z)=log φ((z-1)/2)-log 2."""
    z = 1.5
    u = (z - 1) / 2
    log_p = -0.5 * math.log(2 * math.pi) - 0.5 * u**2 - math.log(2)
    # density of N(1, 4) at z
    log_true = -0.5 * math.log(2 * math.pi * 4) - 0.5 * (z - 1) ** 2 / 4
    assert abs(log_p - log_true) < 1e-12
    print("PASS 1D change-of-variables density")


def main():
    check_elbo_jensen_toy()
    check_gaussian_kl()
    check_affine_coupling_jacobian()
    check_change_of_variables_1d()
    print("ALL DGM THEORY CHECKS PASSED")


if __name__ == "__main__":
    main()
