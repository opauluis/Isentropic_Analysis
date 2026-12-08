# Isentropic diagnostics from conditional sums (Pauluis and Mrowiec 2013)
# Olivier Pauluis
#
# All functions take the conditional sums produced by binning.iso_integral and friends,
# with height and theta_e as the last two axes (..., nz, nbin). Sums over several times
# (or ensemble members) can simply be added together before calling these functions.
#
# Notation: AREA = conditional sum of area, MF = conditional sum of rho*w*area,
# A_tot(z) = AREA.sum(-1) = total area at each level.

import numpy as np


def isentropic_distribution(field_sum, area, dth):
    '''Isentropic distribution <f>(z, theta_e) [units of f per K], Eq. (1).

    field_sum: conditional sum of f * area (..., nz, nbin)
    area: conditional sum of area (..., nz, nbin)
    dth: bin width (K)
    '''
    return field_sum / (np.sum(area, -1, keepdims=True) * dth)


def streamfunction(mf_sum, area):
    '''Isentropic streamfunction Psi(z, theta_e) [kg m-2 s-1], Eq. (3).

    Psi[..., k, i] is the net upward mass flux per unit area at level k of all air
    with theta_e below the upper edge of bin i (theta_bin[i] + dth/2).

    mf_sum: conditional sum of rho * w * area (..., nz, nbin)
    area: conditional sum of area (..., nz, nbin)
    '''
    return np.cumsum(mf_sum, -1) / np.sum(area, -1, keepdims=True)


def conditional_mean(field_sum, area, profile=None, tiny=1e-10):
    '''Conditional (isentropic) mean of f at each height and theta_e bin.

    field_sum: conditional sum of f * area (..., nz, nbin)
    area: conditional sum of area (..., nz, nbin)
    profile: value used in bins with (almost) no area, (..., nz); defaults to the
             horizontal mean of f.
    '''
    if profile is None:
        profile = np.sum(field_sum, -1) / np.sum(area, -1)
    return (tiny * np.expand_dims(profile, -1) + field_sum) / (tiny + area)


def diabatic_tendency(psi, z):
    '''Mass-weighted diabatic tendency <rho dtheta_e/dt> = -dPsi/dz, Eq. (10).

    psi: streamfunction (..., nz, nbin)
    z: heights (nz)
    Returns <rho dtheta_e/dt> [kg m-3 s-1] at the upper edge of each bin; summed over
    bins and multiplied by dth, it gives the total diabatic tendency at each level.
    '''
    return -np.gradient(psi, z, axis=-2)


def isentropic_mean_tendency(psi, z, area, rho, dth, tiny=1e-10):
    '''Isentropic-mean diabatic tendency of theta_e [K s-1]: <rho dtheta_e/dt> / <rho>.

    psi: streamfunction (..., nz, nbin)
    z: heights (nz)
    area: conditional sum of area (..., nz, nbin)
    rho: density profile (nz)
    dth: bin width (K)
    Bins with no air are set to NaN.
    '''
    # <rho> [kg m-3 K-1] at the upper bin edges (mean of the two adjacent bins)
    frac = area / np.sum(area, -1, keepdims=True)
    frac_edge = 0.5 * (frac + np.concatenate([frac[..., 1:], frac[..., -1:]], -1))
    rho_iso = np.asarray(rho)[:, None] * frac_edge / dth
    tend = diabatic_tendency(psi, z)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(rho_iso > tiny, tend / rho_iso, np.nan)


def two_stream(mf_sum, area, flux_sums=None):
    '''Two-stream decomposition into a mean ascent and a mean descent, Eqs. (14)-(17).

    mf_sum: conditional sum of rho * w * area (..., nz, nbin)
    area: conditional sum of area (..., nz, nbin)
    flux_sums: optional dict {name: conditional sum of rho * w * f * area}

    Returns a dict with
      'M_up', 'M_down': upward and downward mass transports [kg m-2 s-1] (..., nz)
      'f_up', 'f_down': dicts {name: value of f in the mean ascent / descent} (..., nz)
    '''
    a_tot = np.sum(area, -1)
    up = mf_sum > 0
    mf_up = np.sum(np.where(up, mf_sum, 0.0), -1)
    mf_down = np.sum(np.where(up, 0.0, mf_sum), -1)
    out = {'M_up': mf_up / a_tot, 'M_down': mf_down / a_tot, 'f_up': {}, 'f_down': {}}
    with np.errstate(invalid='ignore', divide='ignore'):
        for name, fs in (flux_sums or {}).items():
            out['f_up'][name] = np.sum(np.where(up, fs, 0.0), -1) / mf_up
            out['f_down'][name] = np.sum(np.where(up, 0.0, fs), -1) / mf_down
    return out


def entrainment_two_stream(m_up, h_up, h_mean, z, source=None):
    '''Bulk entrainment and detrainment rates of the mean ascent, Eqs. (20)-(23).

    The mean ascent of the two-stream decomposition is treated as a single plume:
        dM_up/dz = (E - D) M_up,
        d(M_up h_up)/dz = E M_up h_mean - D M_up h_up + S,
    with h a conserved variable (the paper uses the moist static energy, Eq. 19), entrained
    air at the horizontal mean h_mean, and S a source of h in the ascent (the paper's
    L_f P_ice, ice removed by precipitation). Solved for
        E = (S / M_up - dh_up/dz) / (h_up - h_mean),   D = E - dln(M_up)/dz.

    m_up: mass transport of the mean ascent M_up [kg m-2 s-1] (..., nz), e.g. two_stream()['M_up']
    h_up: h in the mean ascent (..., nz), e.g. two_stream()['f_up'][name]
    h_mean: horizontal mean of h (..., nz)
    z: heights (nz) [m]
    source: optional S [units of h times kg m-3 s-1] (..., nz); default 0
    Returns E, D [m-1] (..., nz). E < 0 where h_up increases with height (the paper uses the
    result in the lower 8-10 km only); levels with M_up <= 0 or h_up == h_mean give NaN.
    '''
    m_up = np.asarray(m_up, dtype=float)
    h_up = np.asarray(h_up, dtype=float)
    with np.errstate(invalid='ignore', divide='ignore'):
        rhs = -np.gradient(h_up, z, axis=-1)
        if source is not None:
            rhs = rhs + np.asarray(source, dtype=float) / m_up
        ent = rhs / (h_up - np.asarray(h_mean, dtype=float))
        dlnm = np.gradient(np.log(np.where(m_up > 0, m_up, np.nan)), z, axis=-1)
    return ent, ent - dlnm


def entrainment_two_stream_water(m_up, h_up, h_mean, qt_up, qt_mean, z, lf_ice):
    '''Bulk entrainment, detrainment and precipitation of the mean ascent, with the ice
    removed by precipitation (the L_f P_ice of Eq. 21) closed by a total-water budget.

    The mean ascent is a single plume with
        dM_up/dz = (E - D) M_up,
        d(M_up qt_up)/dz = E M_up qt_mean - D M_up qt_up - P,
        d(M_up h_up)/dz = E M_up h_mean - D M_up h_up + lf_ice P,
    where qt is the non-precipitating total water, P >= 0 the net conversion of it to
    precipitation [kg m-3 s-1], and lf_ice = L_f * (ice fraction of the precipitation).
    Eliminating P:
        E = (dh_up/dz + lf_ice dqt_up/dz) / (h_mean - h_up + lf_ice (qt_mean - qt_up)),
        D = E - dln(M_up)/dz,   P = M_up (E (qt_mean - qt_up) - dqt_up/dz).
    With lf_ice = 0 this reduces to entrainment_two_stream with no source.

    m_up, h_up, h_mean, qt_up, qt_mean: (..., nz); qt in kg/kg, h in J/kg
    z: heights (nz) [m]; lf_ice: scalar or (..., nz) [J/kg]
    Returns E, D [m-1] and P [kg m-3 s-1] (..., nz). P < 0 (net evaporation into the ascent)
    is returned as is; levels with M_up <= 0 give NaN.
    '''
    m_up = np.asarray(m_up, dtype=float)
    h_up = np.asarray(h_up, dtype=float)
    qt_up = np.asarray(qt_up, dtype=float)
    dq = np.gradient(qt_up, z, axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        ent = ((np.gradient(h_up, z, axis=-1) + lf_ice * dq)
               / (np.asarray(h_mean, dtype=float) - h_up + lf_ice * (np.asarray(qt_mean, dtype=float) - qt_up)))
        m = np.where(m_up > 0, m_up, np.nan)
        dlnm = np.gradient(np.log(m), z, axis=-1)
        prec = m * (ent * (np.asarray(qt_mean, dtype=float) - qt_up) - dq)
    return ent, ent - dlnm, prec


def _interp_ascent(pr, x, y):
    '''Linear interpolation of y at pr along x, which increases from 0 to 1 but has flat
    stretches (bins with no ascent): each pr > 0 is placed in the segment [k-1, k] with k the
    first point where x >= pr, and pr = 0 at the last point where x = 0 (the top of the ascent).
    '''
    k = np.clip(np.searchsorted(x, pr, side='left'), 1, x.size - 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        w = np.clip((pr - x[k - 1]) / (x[k] - x[k - 1]), 0.0, 1.0)
    out = y[k - 1] + w * (y[k] - y[k - 1])
    return np.where(pr <= 0.0, y[np.searchsorted(x, 0.0, side='right') - 1], out)


def mass_flux_percentile(mf_sum, area, theta, dth, pr=None, flux_sums=None):
    '''The ascending mass flux recast in (z, pr), pr the percentile of the upward mass flux.

    At each level the ascending bins (<rho w> > 0) are cumulated from the highest theta down:
        Psi_up(z, theta) = A^-1 sum_{theta' >= theta, <rho w> > 0} MF,   pr = Psi_up / M_up,
    so that pr = 0 at the top of the theta range and pr = 1 at its bottom, and the class
    [pr_k, pr_k+1] is the fraction pr_k+1 - pr_k of the ascent with the highest theta below
    the top pr_k. Within a bin the mass flux is taken as uniform in theta (as the linear
    interpolation of Psi between bin edges). Descending bins are left out, so that pr is
    monotonic even where <rho w> changes sign more than once.

    mf_sum: conditional sum of rho * w * area (..., nz, nbin)
    area: conditional sum of area (..., nz, nbin)
    theta: bin centres (nbin); dth: bin width
    pr: percentile edges, increasing from 0 to 1 (default 0, 0.05, ..., 1)
    flux_sums: optional dict {name: conditional sum of rho * w * f * area}

    Returns a dict with
      'pr': the edges (npr); 'M_up': mass flux of the ascent [kg m-2 s-1] (..., nz)
      'theta': theta at the edges, theta(z, pr) (..., nz, npr): the isopleths of the ascent
      'f': {name: mean of f over each class, (..., nz, npr - 1)}, weighted by rho * w
    Levels with no ascent give NaN.
    '''
    pr = np.linspace(0.0, 1.0, 21) if pr is None else np.asarray(pr, dtype=float)
    mf = np.asarray(mf_sum, dtype=float)
    up = mf > 0
    lead, nbin = mf.shape[:-1], mf.shape[-1]
    a_tot = np.sum(area, -1)
    # theta at the bin edges, from the top down, and the cumulative sums at those edges
    edges = np.concatenate([np.asarray(theta, dtype=float) - 0.5 * dth, [theta[-1] + 0.5 * dth]])[::-1]

    def cum_from_top(x):
        c = np.cumsum(np.where(up, x, 0.0)[..., ::-1], -1)
        return np.concatenate([np.zeros(lead + (1,)), c], -1).reshape(-1, nbin + 1)

    cm = cum_from_top(mf)
    cf = {name: cum_from_top(np.asarray(fs, dtype=float)) for name, fs in (flux_sums or {}).items()}
    n = cm.shape[0]
    th_out = np.full((n, pr.size), np.nan)
    f_out = {name: np.full((n, pr.size - 1), np.nan) for name in cf}
    for i in range(n):
        tot = cm[i, -1]
        if not tot > 0:
            continue
        x = cm[i] / tot
        th_out[i] = _interp_ascent(pr, x, edges)
        for name, c in cf.items():
            cpr = _interp_ascent(pr, x, c[i])
            f_out[name][i] = np.diff(cpr) / (np.diff(pr) * tot)
    return {'pr': pr, 'M_up': cm[:, -1].reshape(lead) / a_tot,
            'theta': th_out.reshape(lead + (pr.size,)),
            'f': {name: v.reshape(lead + (pr.size - 1,)) for name, v in f_out.items()}}
