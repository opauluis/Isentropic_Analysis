import numpy as np
import pytest

from isentropic import (iso_multi_integral, streamfunction, conditional_mean, isentropic_distribution,
                        diabatic_tendency, isentropic_mean_tendency, two_stream,
                        entrainment_two_stream, entrainment_two_stream_water, entrainment_flux_water,
                        streamfunction_percentile)

TH = dict(th_min=300.0, th_max=350.0, nbin=51)
DTH = 1.0


@pytest.fixture
def random_flow():
    # theta_e exactly at bin centers, so the binning involves no splitting between bins
    rng = np.random.default_rng(0)
    nz, nx, ny = 4, 20, 15
    theta = 300.0 + rng.integers(0, 51, (nz, nx, ny)).astype(float)
    rhow = rng.normal(size=(nz, nx, ny))
    q = rng.uniform(0.0, 0.02, (nz, nx, ny))
    out, area = iso_multi_integral(np.stack([rhow, q, rhow * q]), theta, False, 1.0, **TH)
    return theta, rhow, q, out, area


def test_streamfunction_matches_direct_sum(random_flow):
    theta, rhow, q, out, area = random_flow
    psi = streamfunction(out[0], area)
    npts = theta[0].size
    for k in range(theta.shape[0]):
        for i in (0, 10, 25, 50):
            direct = rhow[k][theta[k] <= 300.0 + i].sum() / npts
            np.testing.assert_allclose(psi[k, i], direct, atol=1e-12)
    # last bin: horizontal-mean mass flux
    np.testing.assert_allclose(psi[:, -1], rhow.mean((1, 2)))


def test_distribution_integrates_to_mean(random_flow):
    theta, rhow, q, out, area = random_flow
    dist = isentropic_distribution(out[1], area, DTH)
    np.testing.assert_allclose(dist.sum(-1) * DTH, q.mean((1, 2)))


def test_conditional_mean(random_flow):
    theta, rhow, q, out, area = random_flow
    qm = conditional_mean(out[1], area)
    k, i = 2, 17
    sel = theta[k] == 300.0 + i
    if sel.any():
        np.testing.assert_allclose(qm[k, i], q[k][sel].mean())
    empty = area == 0
    np.testing.assert_allclose(qm[empty], np.broadcast_to(q.mean((1, 2))[:, None], qm.shape)[empty])


def test_two_stream(random_flow):
    theta, rhow, q, out, area = random_flow
    ts = two_stream(out[0], area, {'q': out[2]})
    np.testing.assert_allclose(ts['M_up'] + ts['M_down'], rhow.mean((1, 2)))
    assert np.all(ts['M_up'] >= 0) and np.all(ts['M_down'] <= 0)
    # q in the mean ascent, Eq. (17a), computed directly
    k = 1
    up = np.zeros(theta[k].shape, bool)
    for i in range(51):
        sel = theta[k] == 300.0 + i
        up |= sel & (rhow[k][sel].sum() > 0)
    np.testing.assert_allclose(ts['f_up']['q'][k], (rhow[k] * q[k])[up].sum() / rhow[k][up].sum())


def test_diabatic_tendency_of_cooling_updraft():
    # Steady flow with constant density: an updraft covering a fraction a of the domain, whose
    # theta_e decreases with height at rate gamma (diabatic cooling w * dtheta_e/dz = -W gamma),
    # and a compensating downdraft at constant theta_e (no diabatic tendency).
    nz, ncol = 41, 100
    z = np.linspace(0.0, 4000.0, nz)
    W, a, gamma = 2.0, 0.1, 5.0e-3
    nup = int(a * ncol)
    theta = np.full((nz, ncol), 305.0)
    theta[:, :nup] = 345.0 - gamma * z[:, None]
    rhow = np.full((nz, ncol), -W * a / (1 - a))
    rhow[:, :nup] = W
    out, area = iso_multi_integral(rhow[None], theta, False, 1.0, **TH)
    psi = streamfunction(out[0], area)
    tend = diabatic_tendency(psi, z)
    # Integrated over theta_e: domain-mean rho * dtheta_e/dt = -a W gamma
    np.testing.assert_allclose(tend.sum(-1)[1:-1] * DTH, -a * W * gamma, rtol=1e-6)
    # No diabatic tendency in the downdraft bin
    np.testing.assert_allclose(tend[:, 4], 0.0, atol=1e-12)
    # Isentropic-mean tendency is -W gamma where the updraft is, and finite only where there is air
    mean_tend = isentropic_mean_tendency(psi, z, area, np.ones(nz), DTH)
    k = 20
    i_up = slice(int(theta[k, 0] - 300.0) - 1, int(theta[k, 0] - 300.0) + 1)
    np.testing.assert_allclose(np.nansum(mean_tend[k, i_up] * area[k, i_up]) / area[k, i_up].sum(),
                               -W * gamma, rtol=0.05)
    assert np.isnan(mean_tend[k, 20])


@pytest.mark.parametrize("with_source", [False, True])
def test_entrainment_two_stream_recovers_plume(with_source):
    # Plume with prescribed E(z), D(z): M_up from dM/dz = (E - D) M, an arbitrary h_up(z), and
    # h_mean chosen so that dh_up/dz = E (h_mean - h_up) + S / M_up holds exactly.
    z = np.linspace(500.0, 8000.0, 3000)  # no level where dh_up/dz = 0 exactly (0/0)
    ent = 1e-4 + 5e-4 * np.exp(-z / 3000.0)
    det = 2e-4 + 1e-3 * np.exp(-z / 2000.0)
    m_up = 0.03 * np.exp(np.concatenate([[0.0], np.cumsum(0.5 * np.diff(z) * ((ent - det)[1:] + (ent - det)[:-1]))]))
    h_up = 345e3 - 4e3 * np.sin(z / 8000.0 * np.pi)
    src = 1e-3 * m_up * np.exp(-z / 4000.0) if with_source else None
    dh = np.gradient(h_up, z)
    h_mean = h_up + (dh - (src / m_up if with_source else 0.0)) / ent
    e, d = entrainment_two_stream(m_up, h_up, h_mean, z, src)
    inner = slice(1, -1)  # one-sided differences at the ends
    np.testing.assert_allclose(e[inner], ent[inner], rtol=1e-4)
    np.testing.assert_allclose(d[inner], det[inner], rtol=1e-3, atol=1e-7)


def test_entrainment_two_stream_no_ascent():
    z = np.arange(5.0) * 100.0
    e, d = entrainment_two_stream(np.zeros(5), np.full(5, 1.0), np.zeros(5), z)
    assert np.all(np.isnan(d))


def test_entrainment_two_stream_water_recovers_plume():
    # Plume with prescribed E, D and precipitation P; qt_mean and h_mean built so that the
    # water and energy budgets hold exactly, with ice precipitation lf_ice * P as the source.
    z = np.linspace(500.0, 9000.0, 3000)
    ent = 1e-4 + 5e-4 * np.exp(-z / 3000.0)
    det = 2e-4 + 1e-3 * np.exp(-z / 2000.0)
    m_up = 0.03 * np.exp(np.concatenate([[0.0], np.cumsum(0.5 * np.diff(z) * ((ent - det)[1:] + (ent - det)[:-1]))]))
    prec = 2e-8 * np.exp(-((z - 4000.0) / 2000.0) ** 2) * m_up / 0.01
    lf_ice = 0.3336e6 * np.clip((273.16 - (300.0 - 6.5e-3 * z)) / 20.0, 0.0, 1.0)
    qt_up = 0.018 * np.exp(-z / 2500.0) + 1e-3
    h_up = 345e3 - 4e3 * np.sin(z / 8000.0 * np.pi)
    qt_mean = qt_up + (np.gradient(qt_up, z) + prec / m_up) / ent
    h_mean = h_up + (np.gradient(h_up, z) - lf_ice * prec / m_up) / ent
    e, d, p = entrainment_two_stream_water(m_up, h_up, h_mean, qt_up, qt_mean, z, lf_ice)
    inner = slice(1, -1)
    np.testing.assert_allclose(e[inner], ent[inner], rtol=1e-4)
    np.testing.assert_allclose(d[inner], det[inner], rtol=1e-3, atol=1e-7)
    np.testing.assert_allclose(p[inner], prec[inner], rtol=1e-3, atol=1e-12)
    # no ice: same E and D as entrainment_two_stream without source
    e0, d0, _ = entrainment_two_stream_water(m_up, h_up, h_mean, qt_up, qt_mean, z, 0.0)
    e1, d1 = entrainment_two_stream(m_up, h_up, h_mean, z)
    np.testing.assert_allclose(e0, e1)
    np.testing.assert_allclose(d0, d1)


def test_entrainment_flux_water():
    # Plume with prescribed E, D, P, detrained h_det, qt_det and fluxes that differ from
    # M h_det, M qt_det by a covariance term; h_mean, qt_mean built so that the budgets hold.
    z = np.linspace(500.0, 9000.0, 3000)
    ent = 1e-4 + 5e-4 * np.exp(-z / 3000.0)
    det = 2e-4 + 1e-3 * np.exp(-z / 2000.0)
    m = 0.03 * np.exp(np.concatenate([[0.0], np.cumsum(0.5 * np.diff(z) * ((ent - det)[1:] + (ent - det)[:-1]))]))
    prec = 2e-8 * np.exp(-((z - 4000.0) / 2000.0) ** 2) * m / 0.01
    lf_ice = 0.3336e6 * np.clip((273.16 - (300.0 - 6.5e-3 * z)) / 20.0, 0.0, 1.0)
    qt_det = 0.018 * np.exp(-z / 2500.0) + 1e-3
    h_det = 345e3 - 4e3 * np.sin(z / 8000.0 * np.pi)
    f_qt = m * (qt_det * (1.0 + 0.1 * np.exp(-z / 4000.0)))
    f_h = m * (h_det + 800.0 * np.cos(z / 5000.0))
    md = m * ent - np.gradient(m, z)     # M D, consistent with the finite-difference dM/dz
    qt_mean = (np.gradient(f_qt, z) + md * qt_det + prec) / (m * ent)
    h_mean = (np.gradient(f_h, z) + md * h_det - lf_ice * prec) / (m * ent)
    e, d, p = entrainment_flux_water(m, f_h, h_det, f_qt, qt_det, h_mean, qt_mean, z, lf_ice)
    inner = slice(1, -1)
    np.testing.assert_allclose(e[inner], ent[inner], rtol=1e-4)
    np.testing.assert_allclose(d[inner], det[inner], rtol=1e-3, atol=1e-7)
    np.testing.assert_allclose(p[inner], prec[inner], rtol=1e-3, atol=1e-12)
    # sources: the same plume with radiative cooling and a residual in both budgets
    add_h = 50.0 * np.exp(-z / 5000.0)          # flux added by the sources (W m-2, kg m-2 s-1)
    add_q = -2e-6 * np.exp(-z / 2000.0)
    src_h, src_q = np.gradient(add_h, z), np.gradient(add_q, z)
    e3, d3, p3 = entrainment_flux_water(m, f_h + add_h, h_det, f_qt + add_q, qt_det,
                                        h_mean, qt_mean, z, lf_ice, source_h=src_h, source_qt=src_q)
    np.testing.assert_allclose(e3, e, rtol=1e-6)
    np.testing.assert_allclose(d3, d, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(p3, p, rtol=1e-6, atol=1e-15)
    # fluxes equal to M h_det, M qt_det: same as entrainment_two_stream_water, up to the
    # finite-difference product rule (d(M h)/dz - h dM/dz vs M dh/dz)
    e1, d1, p1 = entrainment_flux_water(m, m * h_det, h_det, m * qt_det, qt_det, h_mean, qt_mean, z, lf_ice)
    e2, d2, p2 = entrainment_two_stream_water(m, h_det, h_mean, qt_det, qt_mean, z, lf_ice)
    np.testing.assert_allclose(e1[inner], e2[inner], rtol=5e-3)
    np.testing.assert_allclose(d1[inner], d2[inner], rtol=5e-3, atol=1e-8)
    np.testing.assert_allclose(p1[inner], p2[inner], rtol=5e-3, atol=1e-12)
    # descending stream: the mirrored plume (M, fluxes and P of opposite sign) has the same E, D
    # per unit M, and the default (ascending) call masks it
    em, dmn, pm = entrainment_flux_water(-m, -f_h, h_det, -f_qt, qt_det, h_mean, qt_mean, z, lf_ice,
                                         descending=True)
    np.testing.assert_allclose(em, e, rtol=1e-12)
    np.testing.assert_allclose(dmn, d, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(pm, -p, rtol=1e-12, atol=1e-20)
    assert np.all(np.isnan(entrainment_flux_water(-m, -f_h, h_det, -f_qt, qt_det, h_mean, qt_mean, z, lf_ice)[0]))
    assert np.all(np.isnan(entrainment_flux_water(m, f_h, h_det, f_qt, qt_det, h_mean, qt_mean, z, lf_ice,
                                                  descending=True)[0]))


def test_streamfunction_percentile():
    # edges 299.5 ... 305.5; Psi = 0, -2, -3, -1, -1, -2, 0: minimum at 301.5. Bin 304 descends
    # inside the ascent (a secondary cell) and is left out of the ascending branch.
    theta = 300.0 + np.arange(6.0)
    mf = np.array([[-2.0, -1.0, 2.0, 0.0, -1.0, 2.0],
                   [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]])    # Psi >= 0: a reversed cell
    area = np.full_like(mf, 1.0 / 6.0)                     # A = 1 at each level
    q = np.array([1.0, 2.0, 10.0, 0.0, 5.0, 20.0])
    pr = np.array([-1.0, -1.0 / 3.0, 0.0, 0.25, 0.5, 1.0])
    out = streamfunction_percentile(mf, area, theta, 1.0, pr, {'q': mf * q})
    np.testing.assert_allclose([out['M_down'][0], out['M_up'][0], out['psi_ext'][0]], [-3.0, 4.0, -3.0])
    assert not out['reversed'][0]
    # descent: -1 at 299.5, -1/3 at 300.5, 0 at 301.5; ascent: bin 302 carries pr 0-0.5, bin 305
    # pr 0.5-1 (bins 303, 304 skipped)
    np.testing.assert_allclose(out['theta'][0], [299.5, 300.5, 301.5, 302.0, 302.5, 305.5])
    # Psi of the kept bins (the secondary descent at 304 is left out, so it ends at +1)
    np.testing.assert_allclose(out['psi'][0], [0.0, -2.0, -3.0, -2.0, -1.0, 1.0])
    np.testing.assert_allclose(out['f']['q'][0], [1.0, 2.0, 10.0, 10.0, 20.0])
    # the ascending classes average to the two-stream ascent
    ts = two_stream(mf, area, {'q': mf * q})
    np.testing.assert_allclose((out['f']['q'][0, 2:] * np.diff(pr)[2:]).sum(), ts['f_up']['q'][0])
    # second level: ascent in the lowest bin, descent in the highest
    assert out['reversed'][1]
    np.testing.assert_allclose(out['theta'][1, [0, 2, -1]], [305.5, 300.5, 299.5])


def test_streamfunction_percentile_top_bins_without_ascent():
    theta = 300.0 + np.arange(4.0)
    mf = np.array([[-4.0, 2.0, 2.0, 0.0]])
    out = streamfunction_percentile(mf, np.full_like(mf, 0.25), theta, 1.0, np.array([-1.0, 0.0, 0.5, 1.0]))
    np.testing.assert_allclose(out['theta'][0], [299.5, 300.5, 301.5, 302.5])


def test_streamfunction_percentile_reversed_cell():
    # ascent at low theta, descent at high theta: Psi = 0, 2, 3, 2, 0, maximum at 301.5
    theta = 300.0 + np.arange(4.0)
    mf = np.array([[2.0, 1.0, -1.0, -2.0]])
    area = np.full_like(mf, 0.25)
    f = np.array([1.0, 2.0, 3.0, 4.0])
    pr = np.array([-1.0, -1.0 / 3.0, 0.0, 1.0 / 3.0, 1.0])
    out = streamfunction_percentile(mf, area, theta, 1.0, pr, {'f': mf * f})
    assert out['reversed'][0]
    np.testing.assert_allclose([out['M_up'][0], out['M_down'][0], out['psi_ext'][0]], [3.0, -3.0, 3.0])
    # pr = +1 at the lowest theta (end of the ascent), -1 at the highest (end of the descent)
    np.testing.assert_allclose(out['theta'][0], [303.5, 302.5, 301.5, 300.5, 299.5])
    np.testing.assert_allclose(out['f']['f'][0], [4.0, 3.0, 2.0, 1.0])
    # below the threshold: left out
    weak = streamfunction_percentile(mf, area, theta, 1.0, pr, psi_threshold=5.0)
    assert np.all(np.isnan(weak['theta']))


def test_streamfunction_percentile_open_region_min():
    # an open region: descent of 1 in the cold bins, ascent of 3 in the warm ones (net ascent W = 2)
    th = np.arange(300.0, 310.0, 1.0)
    mf = np.array([[-0.5, -0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]])
    area = np.ones_like(mf)
    pr = np.linspace(-1, 1, 5)
    r_abs = streamfunction_percentile(mf, area, th, 1.0, pr)
    assert np.isnan(r_abs['theta']).all()              # |W| > |min Psi|: no valid split with 'abs', level lost
    r = streamfunction_percentile(mf, area, th, 1.0, pr, extremum='min')
    a = area.sum()
    assert not r['reversed'][0]
    assert np.isclose(r['M_down'][0], -1.0 / a) and np.isclose(r['M_up'][0], 3.0 / a)
    assert np.isclose(r['psi_ext'][0], -1.0 / a)
    # pr = -0.5: half of the descent; pr = 0.5: half of the ascent (1.5 of 3)
    assert np.isclose(r['theta'][0, 1], 300.5) and np.isclose(r['theta'][0, 2], 301.5) and np.isclose(r['theta'][0, 3], 307.0)
    # closed cells: 'min' and 'abs' agree
    mf2 = np.array([[-0.5, -0.5, 0.0, 0.5, 0.5]]); th2 = th[:5]
    r1 = streamfunction_percentile(mf2, np.ones_like(mf2), th2, 1.0, pr)
    r2 = streamfunction_percentile(mf2, np.ones_like(mf2), th2, 1.0, pr, extremum='min')
    assert np.allclose(r1['theta'], r2['theta'])
