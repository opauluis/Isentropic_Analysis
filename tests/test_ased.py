import numpy as np
import pytest

from isentropic import ased_solve, ased_cores, ased_coefficients, ased_classify, ased_streams

NSL = 20
PR_E = np.linspace(-1.0, 1.0, NSL + 1)
PR_M = 0.5 * (PR_E[:-1] + PR_E[1:])
LF = 3.3e5


def _forward(scale_e=2e-6, scale_d=1.6e-6, f_ice=0.05):
    '''Slab budgets of a prescribed two-stream exchange: A on pr > 0, B on pr < 0.

    G_E and G_D are tents in pr (zero at both ends), the slab air increases with pr, and the
    budgets are built with the stream air that ased_streams gives for these rates.
    '''
    GE = scale_e * (1.0 - np.abs(PR_E))
    GD = scale_d * (1.0 - PR_E ** 2)
    e, d = GE[:-1] - GE[1:], GD[:-1] - GD[1:]
    h = 335e3 + 12e3 * PR_M + 2e3 * PR_M ** 2
    q = 0.012 + 0.006 * PR_M
    lf = np.full(NSL, LF * f_ice)
    h_e0, q_e0, h_d0, q_d0 = 330e3, 0.008, 345e3, 0.017
    _, _, HE, QE, HD, QD = ased_streams(e[None], d[None], h[None], q[None], np.full((1, NSL + 1), h_e0),
                                        np.full((1, NSL + 1), q_e0), np.full((1, NSL + 1), h_d0),
                                        np.full((1, NSL + 1), q_d0))
    HE, QE, HD, QD = HE[0], QE[0], HD[0], QD[0]
    a_side = PR_M > 0
    # starred air: A takes in G_E air (e > 0) and gives its own to G_D; B the mirror
    hE = np.where(a_side, HE[:-1], h); qE = np.where(a_side, QE[:-1], q)
    hD = np.where(a_side, h, HD[1:]); qD = np.where(a_side, q, QD[1:])
    p = 1e-3 * np.abs(e)
    gq = e * qE - d * qD - p
    gh = e * hE - d * hD + lf * p
    dm = e - d
    return dict(dm=dm[None], gh=gh[None], gq=gq[None], h=h[None], q=q[None], lf=lf[None],
                h_e0=np.array([h_e0]), q_e0=np.array([q_e0]), h_d0=np.array([h_d0]), q_d0=np.array([q_d0]),
                e=e, d=d, p=p, GE=GE, GD=GD)


def _solve(f, **kw):
    return ased_solve(f['dm'], f['gh'], f['gq'], f['h'], f['q'], f['lf'],
                      f['h_e0'], f['q_e0'], f['h_d0'], f['q_d0'], PR_M, **kw)


def test_recovers_prescribed_exchange():
    f = _forward()
    r = _solve(f, tol_e=1e-9, tol_h=1e-6, tol_q=1e-12, n_iter=3000)
    assert r['converged'].all()
    np.testing.assert_allclose(r['e'][0], f['e'], rtol=1e-4, atol=1e-4 * np.abs(f['e']).max())
    np.testing.assert_allclose(r['d'][0], f['d'], rtol=1e-4, atol=1e-4 * np.abs(f['d']).max())
    np.testing.assert_allclose(r['p'][0], f['p'], rtol=1e-3, atol=1e-3 * f['p'].max())
    np.testing.assert_allclose(r['GE'][0], f['GE'], atol=1e-4 * f['GE'].max())
    np.testing.assert_allclose(r['GD'][0], f['GD'], atol=1e-4 * f['GD'].max())
    assert (r['case'][0] == np.where(PR_M > 0, 0, 1)).all()
    assert np.isnan(r['r']).all()                    # budgets close exactly: no residual reported


def test_streams_stay_nonnegative():
    # energy budgets perturbed so that the unconstrained exchange would empty a stream
    f = _forward()
    rng = np.random.default_rng(1)
    nz = 4
    g = {k: np.repeat(f[k], nz, 0) for k in ('dm', 'gh', 'gq', 'h', 'q', 'lf')}
    g['gh'] = g['gh'] * (1.0 + 0.5 * rng.normal(size=g['gh'].shape))
    g.update({k: np.repeat(f[k], nz) for k in ('h_e0', 'q_e0', 'h_d0', 'q_d0')})
    r = _solve(g)
    ok = r['converged']
    assert ok.any()
    gmax = np.nanmax(np.abs(np.r_['-1', r['GE'], r['GD']]))
    # G_D(-1) = -sum dm/dz is the mass inconsistency, not bounded (0 here up to roundoff)
    assert (r['GE'][ok] >= -1e-6 * gmax).all() and (r['GD'][ok][:, 1:] >= -1e-6 * gmax).all()
    assert np.allclose(r['GE'][ok][:, [0, -1]], 0.0)
    # the bounds are active somewhere (an interior edge of a stream at zero)
    assert (np.abs(np.r_['-1', r['GE'][ok][:, 1:-1], r['GD'][ok][:, 1:-1]]) < 1e-9 * gmax).any()
    # mass is exact: e - d = dm/dz
    np.testing.assert_allclose((r['e'] - r['d'])[ok], g['dm'][ok], atol=1e-12)


def test_residual_continuous_across_case_boundaries():
    rng = np.random.default_rng(2)
    n = 50
    dm, gh, gq = rng.normal(size=n) * 1e-6, rng.normal(size=n), rng.normal(size=n) * 1e-5
    h, q, lf = 3.4e5 + rng.normal(size=n) * 1e4, 0.01 + rng.normal(size=n) * 1e-3, np.full(n, 1e4)
    air = (3.3e5 + rng.normal(size=n) * 1e4, 0.008 + rng.normal(size=n) * 1e-3,
           3.5e5 + rng.normal(size=n) * 1e4, 0.015 + rng.normal(size=n) * 1e-3)
    res = lambda c, e: np.subtract(*[x * w for x, w in zip(ased_coefficients(np.full(n, c), dm, gh, gq, h, q, lf, *air), (1.0, e))])
    for c1, c2, e in ((0, 2, 0.0), (1, 3, 0.0), (0, 3, dm), (1, 2, dm)):   # e = 0: A/C, B/D; d = 0: A/D, B/C
        np.testing.assert_allclose(res(c1, e), res(c2, e), rtol=1e-12, atol=1e-12 * np.abs(gh).max())


def test_classify_and_cores():
    e = np.array([[1.0, -1.0, -1.0, 1.0, 1e-12]])
    d = np.array([[1.0, -1.0, 1.0, -1.0, 1.0]])
    c = ased_classify(e, d, np.ones((1, 5)), np.array([[0, 0, 0, 0, 2]]))
    assert c.tolist() == [[0, 1, 2, 3, 2]]          # a vanishing e keeps the sign of its previous case (C)
    eps, dlt = ased_cores(np.array([1.0, 2.0]), np.array([0.5, 1.0]), np.array([2.0, 0.0]))
    assert eps[0] == 0.5 and dlt[0] == 0.25 and np.isnan(eps[1])


def test_loose_tolerance_keeps_last_iterate():
    # too few iterations to converge strictly: without loose tolerances the level is NaN, with them it is kept
    f = _forward()
    strict = _solve(f, n_iter=3)
    assert not strict['converged'].any() and not strict['loose'].any()
    assert np.isnan(strict['e']).all()
    loose = _solve(f, n_iter=3, tol_h_loose=1e9, tol_q_loose=1.0)
    assert loose['loose'].all() and not loose['converged'].any()
    assert np.isfinite(loose['e']).all() and np.isfinite(loose['GE']).all()
    tight = _solve(f, n_iter=3, tol_h_loose=1e-12, tol_q_loose=1e-15)
    assert not tight['loose'].any()
