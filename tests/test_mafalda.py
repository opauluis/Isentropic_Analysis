import numpy as np
import pytest

from isentropic import mafalda as mf

# Quadratic bowl Psi = -(1 - X^2 - Z^2): the isolines Psi = -L are ellipses of area pi a b (1 - L),
# with upward motion at high theta_e, as for convection.
N = 10
A, B = 15.0, 6000.0          # half-widths in theta_e (K) and z (m)
TH0, Z0 = 325.0, 8000.0


@pytest.fixture
def bowl():
    z = np.linspace(0.0, 16000.0, 321)
    theta_edge = np.linspace(300.5, 350.5, 501)
    X = (theta_edge[None, :] - TH0) / A
    Z = (z[:, None] - Z0) / B
    psi = -(1.0 - X**2 - Z**2)
    return psi, z, theta_edge


def areas():
    L = (2 * np.arange(1, N + 1) - 1) / (2 * N)
    return np.pi * A * B * (1.0 - L)


def test_cycle_integral_square():
    # counterclockwise unit square: cyc x dy = +1
    x = np.array([0.0, 1.0, 1.0, 0.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert mf.cycle_integral(x, y) == pytest.approx(1.0)
    assert mf.cycle_integral(y, x) == pytest.approx(-1.0)


def test_trajectories_levels_and_orientation(bowl):
    psi, z, theta_edge = bowl
    traj = mf.trajectories(psi, z, theta_edge, N)
    assert len(traj) == N
    for k, t in enumerate(traj, start=1):
        assert t['level'] == pytest.approx(-(2 * k - 1) / (2 * N) * 1.0, rel=1e-3)
        assert t['dpsi'] == pytest.approx(1.0 / N, rel=1e-3)
        # rising on the high theta_e side of the ellipse, sinking on the low side
        dz = np.roll(t['z'], -1) - t['z']
        half_width = A * np.sqrt(1.0 + t['level'])
        assert np.all(dz[t['theta_e'] > TH0 + 0.5 * half_width] > -1e-6)
        assert np.all(dz[t['theta_e'] < TH0 - 0.5 * half_width] < 1e-6)
        assert np.sum(dz[t['theta_e'] > TH0]) > 0
    # deepest cycle first
    assert np.ptp(traj[0]['z']) > np.ptp(traj[-1]['z'])


def test_work_terms_match_ellipse_areas(bowl):
    psi, z, theta_edge = bowl
    dth = theta_edge[1] - theta_edge[0]
    theta = theta_edge - 0.5 * dth
    ZZ, TT = np.meshgrid(z, theta, indexing='ij')
    c, gamma, beta, d, e = 2.0, 6.5e-3, 1.0e-3, 1.0e-3, 50.0
    fields = {
        'T': 300.0 - gamma * ZZ,   # Wmax = c gamma Area
        's': c * TT,
        'b': beta * TT,            # Wb = beta Area
        'rt': d * TT,              # Wp = G d Area
        'rv': d * TT,
        'gv': e * ZZ,              # Dg = e d Area
    }
    cycles = mf.mafalda(psi, z, theta_edge, theta, fields, n=N)
    area = areas()
    got = {key: np.array([cy[key] for cy in cycles]) for key in ('Wmax', 'Wb', 'Wp', 'Dg')}
    np.testing.assert_allclose(got['Wmax'], c * gamma * area, rtol=2e-3)
    np.testing.assert_allclose(got['Wb'], beta * area, rtol=2e-3)
    np.testing.assert_allclose(got['Wp'], mf.G * d * area, rtol=2e-3)
    np.testing.assert_allclose(got['Dg'], e * d * area, rtol=2e-3)
    assert 'Wmax' in cycles[0] and len(cycles[0]['path']['T']) == len(cycles[0]['z'])


def test_thermo_fields():
    T = np.array([300.0, 250.0])
    f = mf.thermo_fields(np.array([1.0e5, 5.0e4]), T, np.array([0.015, 0.001]), np.zeros(2), np.zeros(2))
    assert set(f) == {'s', 'rt', 'gv', 'gl', 'gi'}
    assert all(np.shape(v) == (2,) for v in f.values())
    # unsaturated vapor has a lower Gibbs free energy than liquid water at the same temperature
    assert np.all(f['gv'] < f['gl'])


def _state_loop(npts=2000):
    t = np.linspace(0.0, 2 * np.pi, npts + 1)[:-1]
    p = 7.0e4 + 2.5e4 * np.cos(t)
    T = 270.0 + 25.0 * np.cos(t) + 5.0 * np.sin(t)
    rv = 0.008 + 0.006 * np.cos(t + 0.3)
    rl = 0.001 * (1.0 + np.sin(t))
    ri = 0.0005 * (1.0 - np.cos(t))
    path = mf.state_fields(p, T, rv, rl, ri)
    path.update(p=p, T=T, z=np.zeros_like(t))
    return path


def test_gibbs_relation_closes_on_a_cycle():
    # thermo.py state functions obey T ds = dh - alpha_d dp - sum g dr: Q_in + Q_out = W
    out = mf.work_budget(_state_loop())
    assert abs(out['res_gibbs']) < 1e-3 * out['Q_in']
    # P16 Eq. 9: Wmax = W + Dg up to the same residual
    assert out['Wmax'] == pytest.approx(out['W'] + out['Dg'] + out['res_gibbs'], rel=1e-9, abs=1e-9)


def test_pz17_entropy_identity_is_exact():
    # Q_in/T_in + Q_out/T_out + DG/T_out = cyc ds = 0 (PZ17 Eq. 8), for any loop
    rng = np.random.default_rng(1)
    path = {'T': 250.0 + 30.0 * rng.random(50), 's': rng.normal(size=50) * 100.0, 'z': np.zeros(50)}
    for g, r in mf.WATER:
        path[g] = rng.normal(size=50) * 1e3
        path[r] = rng.random(50) * 1e-2
    out = mf.work_budget(path)
    total = out['Q_in'] / out['T_in'] + out['Q_out'] / out['T_out'] + out['DG'] / out['T_out']
    assert abs(total) < 1e-10 * out['Q_in'] / out['T_in']


def test_carnot_rectangle():
    # dry Carnot cycle: heating at T_h, cooling at T_c, adiabats in between
    th, tc, ds = 300.0, 200.0, 50.0
    T = np.array([th, th, tc, tc])
    s = np.array([0.0, ds, ds, 0.0])
    path = {'T': T, 's': s, 'z': np.zeros(4), 'rv': np.zeros(4), 'gv': np.zeros(4)}
    out = mf.work_budget(path)
    assert out['Q_in'] == pytest.approx(th * ds)
    assert out['T_in'] == pytest.approx(th)
    assert out['T_out'] == pytest.approx(tc)
    assert out['eta_C'] == pytest.approx(1.0 - tc / th)
    assert out['Wcarnot'] == pytest.approx(out['Wmax'])
    assert out['DG'] == pytest.approx(0.0)


def test_buoyancy_sam_zero_mean():
    rng = np.random.default_rng(2)
    shape = (5, 30)
    area = rng.random(shape)
    T = 280.0 + rng.normal(size=shape)
    qv, qn, qp = (rng.random(shape) * 1e-2 for _ in range(3))
    b = mf.buoyancy_sam(T, qv, qn, qp, area)
    np.testing.assert_allclose((area * b).sum(-1), 0.0, atol=1e-12)
    # warm, dry anomaly at fixed water: b = G dT / T0 (1 + epsv qv0 - qn0 - qp0)
    b2 = mf.buoyancy_sam(T + 1.0 * (np.arange(30) == 0), qv, qn, qp, area)
    assert np.all(b2[:, 0] > b[:, 0])


def test_totals_and_surface_row(bowl):
    psi, z, theta_edge = bowl
    dth = theta_edge[1] - theta_edge[0]
    theta = theta_edge - 0.5 * dth
    ZZ, TT = np.meshgrid(z, theta, indexing='ij')
    fields = {'T': 300.0 - 6.5e-3 * ZZ, 's': 2.0 * TT, 'rv': 1e-3 * TT, 'gv': 50.0 * ZZ,
              'rt': 1e-3 * TT, 'b': 1e-3 * TT}
    cycles = mf.mafalda(psi, z, theta_edge, theta, fields, n=N)
    tot = mf.totals(cycles)
    assert tot['Wmax'] == pytest.approx(sum(c['dpsi'] * c['Wmax'] for c in cycles))
    assert tot['Q_in'] / tot['S_in'] == pytest.approx(tot['T_in'])
    assert all(c['closed'] for c in cycles)
    # streamfunction starting above the surface (cuts the deep ellipses): a Psi = 0 row is added
    # at z = 0, so that the cut cycles still close, through the surface
    k0 = np.searchsorted(z, 4000.0)
    cyc2 = mf.mafalda(psi[k0:], z[k0:], theta_edge, theta, {k: v[k0:] for k, v in fields.items()}, n=N)
    assert all(c['closed'] for c in cyc2)
    assert cyc2[0]['z_bot'] < z[k0]          # closes in the added layer (Psi linear to 0 at z = 0)
    assert cyc2[-1]['z_bot'] > z[k0]
    assert np.isfinite(cyc2[0]['Wmax'])


def test_uneven_bands(bowl):
    psi, z, theta_edge = bowl
    e = mf.band_edges(N, 2.0)
    assert e[0] == 0.0 and e[-1] == 1.0 and np.all(np.diff(np.diff(e)) > 0)
    traj = mf.trajectories(psi, z, theta_edge, N, power=2.0)
    np.testing.assert_allclose(sum(t['dpsi'] for t in traj), 1.0, rtol=1e-3)
    np.testing.assert_allclose([t['level'] for t in traj], -0.5 * (e[1:] + e[:-1]), rtol=1e-3)
    # power = 1 is P16 Eq. 5
    t1 = mf.trajectories(psi, z, theta_edge, N, power=1.0)
    t0 = mf.trajectories(psi, z, theta_edge, N)
    assert [t['level'] for t in t1] == [t['level'] for t in t0]
    # Wb = beta * area, area linear in the level: sum dpsi * Wb = beta pi A B / 2 for both spacings
    dth = theta_edge[1] - theta_edge[0]
    theta = theta_edge - 0.5 * dth
    ZZ, TT = np.meshgrid(z, theta, indexing='ij')
    f = {'b': 1e-3 * TT}
    w1 = mf.totals(mf.mafalda(psi, z, theta_edge, theta, f, n=40))['Wb']
    w2 = mf.totals(mf.mafalda(psi, z, theta_edge, theta, f, n=40, power=2.0))['Wb']
    assert w1 == pytest.approx(1e-3 * np.pi * A * B / 2, rel=1e-3)
    assert w2 == pytest.approx(1e-3 * np.pi * A * B / 2, rel=1e-3)


def test_band_sums_mass_and_flux():
    # descent in the low-theta half, ascent in the high half, zero net: Psi <= 0 everywhere.
    # Band sums of MF cancel between the branches; band sums of any flux add up to its total.
    rng = np.random.default_rng(3)
    nz, nh = 6, 20
    g = rng.random((nz, nh)) + 0.1
    mf_ = np.concatenate([-g, g[:, rng.permutation(nh)]], -1)
    psi = np.cumsum(mf_, -1)
    assert np.all(psi <= 1e-12)
    e = mf.band_edges(8, 1.5)
    np.testing.assert_allclose(mf.band_sums(psi, mf_, e), 0.0, atol=1e-12)
    np.testing.assert_allclose(mf.band_sums(psi, np.maximum(mf_, 0), e).sum(0), g.sum(-1), rtol=1e-12)
    x = rng.normal(size=mf_.shape)
    np.testing.assert_allclose(mf.band_sums(psi, mf_ * x, e).sum(0), (mf_ * x).sum(-1), atol=1e-12)


def test_flux_matches_cycle_integral(bowl):
    # for a flux MF * X with X the conditional mean, the band integral equals dpsi cyc X dz
    psi, z, theta_edge = bowl
    dth = theta_edge[1] - theta_edge[0]
    theta = theta_edge - 0.5 * dth
    ZZ, TT = np.meshgrid(z, theta, indexing='ij')
    X = 1e-3 * TT
    mf_ = np.diff(np.concatenate([np.zeros((len(z), 1)), psi], 1), axis=1)
    cycles = mf.mafalda(psi, z, theta_edge, theta, {'b': X}, n=N, power=1.5, fluxes={'b': mf_ * X})
    for c in cycles:
        assert c['flux_b'] == pytest.approx(c['Wb'], rel=2e-2)
    tot_flux = sum(c['dpsi'] * c['flux_b'] for c in cycles)
    assert tot_flux == pytest.approx(1e-3 * np.pi * A * B / 2, rel=2e-3)
