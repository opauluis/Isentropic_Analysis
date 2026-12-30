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


def entrainment_flux_water(m_up, f_h, h_det, f_qt, qt_det, h_mean, qt_mean, z, lf_ice,
                           source_h=0.0, source_qt=0.0, descending=False):
    '''Bulk entrainment, detrainment and precipitation of a plume from its measured fluxes.

    Same budgets as entrainment_two_stream_water, but with the upward fluxes of moist static
    energy f_h = sum(rho w h) and total water f_qt = sum(rho w qt) taken from the data (they
    include the covariance of w and h within the plume), and the detrained air carrying
    h_det and qt_det (e.g. the plume's area-mean or class-mean values):
        dM/dz = (E - D) M,
        df_qt/dz = E M qt_mean - D M qt_det - P + source_qt,
        df_h/dz = E M h_mean - D M h_det + lf_ice P + source_h,
    where h_mean, qt_mean are the properties of the entrained air (the horizontal mean in
    PM13, or e.g. the mean of the air outside the plume), and source_h, source_qt other sources
    per unit volume [W m-3, kg m-3 s-1] (radiative heating, a residual of the budget).
    Eliminating D and P, with g_h = df_h/dz - source_h and g_q = df_qt/dz - source_qt:
        E = (g_h - h_det dM/dz + lf_ice (g_q - qt_det dM/dz))
            / (M (h_mean - h_det + lf_ice (qt_mean - qt_det))),
        D = E - dln(M)/dz,   P = E M (qt_mean - qt_det) + qt_det dM/dz - g_q.
    With f_h = M h_det and f_qt = M qt_det this is entrainment_two_stream_water.

    m_up, f_h, h_det, f_qt, qt_det, h_mean, qt_mean: (..., nz); fluxes per unit area
    [kg m-2 s-1 times J/kg or kg/kg]; z: heights (nz) [m]; lf_ice: scalar or (..., nz) [J/kg]
    Returns E, D [m-1] and P [kg m-3 s-1] (..., nz); levels with M <= 0 give NaN.

    descending=True solves the same budgets for a descending stream (M < 0, e.g. a slab of the
    subsiding branch), and levels with M >= 0 give NaN instead. E and D are still per unit M, so
    with M < 0 the mass exchange rates are E M (inflow, at h_mean) and D M (outflow, at h_det),
    both >= 0 for a stream that takes in and gives out air; P < 0 is net evaporation.
    '''
    m_up, f_h, h_det, f_qt, qt_det = (np.asarray(x, dtype=float) for x in (m_up, f_h, h_det, f_qt, qt_det))
    m = np.where((m_up < 0) if descending else (m_up > 0), m_up, np.nan)
    dm = np.gradient(m, z, axis=-1)
    dfq = np.gradient(f_qt, z, axis=-1) - source_qt
    with np.errstate(invalid='ignore', divide='ignore'):
        ent = ((np.gradient(f_h, z, axis=-1) - source_h - h_det * dm + lf_ice * (dfq - qt_det * dm))
               / (m * (np.asarray(h_mean, dtype=float) - h_det
                       + lf_ice * (np.asarray(qt_mean, dtype=float) - qt_det))))
        det = ent - dm / m
        prec = ent * m * (np.asarray(qt_mean, dtype=float) - qt_det) + qt_det * dm - dfq
    return ent, det, prec


def _interp_ascent(pr, x, y):
    '''Linear interpolation of y at pr along x, which increases from 0 to 1 but has flat
    stretches: each pr > 0 is placed in the segment [k-1, k] with k the first point where
    x >= pr, and pr = 0 at the last point where x = 0.
    '''
    k = np.clip(np.searchsorted(x, pr, side='left'), 1, x.size - 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        w = np.clip((pr - x[k - 1]) / (x[k] - x[k - 1]), 0.0, 1.0)
    out = y[k - 1] + w * (y[k] - y[k - 1])
    return np.where(pr <= 0.0, y[np.searchsorted(x, 0.0, side='right') - 1], out)


def streamfunction_percentile(mf_sum, area, theta, dth, pr=None, flux_sums=None, psi_threshold=0.0, extremum='abs'):
    '''The isentropic streamfunction recast in (z, pr), pr in [-1, 1] a signed percentile.

    Psi(z, theta) (Eq. 3, cumulated from the lowest theta) is split at theta*(z), the theta of
    its extremum of largest magnitude, Psi_ext. In the lower and middle troposphere Psi_ext < 0:
    air descends at theta < theta* and ascends at theta > theta*. Where the cell is reversed
    (Psi_ext > 0, e.g. in the upper troposphere, where the ascent has lower theta than the
    subsidence), it ascends at theta < theta* and descends at theta > theta*. pr follows the
    direction of motion: pr > 0 on the ascending branch, pr < 0 on the descending one,
    0 at theta* and |pr| = 1 at the end of each branch away from theta*. Each branch keeps only
    the bins moving its way, so that pr is monotonic in theta (the weaker cells are left out):
        |pr| = 1 - (mass flux of the branch between theta and its far end) / (that of the branch).
    Within a bin the mass flux is uniform in theta.

    mf_sum: conditional sum of rho * w * area (..., nz, nbin)
    area: conditional sum of area (..., nz, nbin)
    theta: bin centres (nbin); dth: bin width
    pr: percentile edges, increasing from -1 to 1 (default -1, -0.95, ..., 1)
    flux_sums: optional dict {name: conditional sum of rho * w * f * area}
    psi_threshold: levels with |Psi_ext| below this [kg m-2 s-1] are left out (NaN)
    extremum: 'abs' (default), theta* at the extremum of Psi of largest magnitude; 'min', theta* at
        the minimum of Psi (the usual cell only, reversed cells left out). Use 'min' for an open
        region (a box or group of boxes), whose Psi ends at its net vertical mass flux W instead of
        0: the two branches are then normalised by their own mass fluxes, M_down = -min Psi and
        M_up = W - min Psi, and a large net ascent W is not taken for a reversed cell.

    Returns a dict with
      'pr': the edges (npr)
      'M_up', 'M_down': mass flux of the ascending (> 0) and descending (< 0) branch (..., nz)
      'psi_ext': Psi at theta* (..., nz); 'reversed': Psi_ext > 0 (..., nz)
      'theta': theta(z, pr) at the edges (..., nz, npr); theta(z, 0) = theta*
      'psi': Psi of the two branches (the bins kept) at theta(z, pr) (..., nz, npr)
      'f': {name: mean of f over each class [pr_k, pr_k+1], weighted by rho * w (..., nz, npr - 1)}
    '''
    if extremum not in ('abs', 'min'):
        raise ValueError(f"extremum must be 'abs' or 'min', not {extremum!r}")
    pr = np.linspace(-1.0, 1.0, 41) if pr is None else np.asarray(pr, dtype=float)
    mf = np.asarray(mf_sum, dtype=float)
    lead, nbin = mf.shape[:-1], mf.shape[-1]
    a_tot = np.sum(area, -1).reshape(-1)
    edges = np.concatenate([np.asarray(theta, dtype=float) - 0.5 * dth, [theta[-1] + 0.5 * dth]])
    mf2 = mf.reshape(-1, nbin)
    fs2 = {name: np.asarray(v, dtype=float).reshape(-1, nbin) for name, v in (flux_sums or {}).items()}
    n = mf2.shape[0]
    out = {k: np.full((n, pr.size), np.nan) for k in ('theta', 'psi')}
    f_out = {name: np.full((n, pr.size - 1), np.nan) for name in fs2}
    m_up, m_dn, pext = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    b = np.arange(nbin)
    for i in range(n):
        psi = np.concatenate([[0.0], np.cumsum(mf2[i])]) / a_tot[i]
        j = int(np.argmin(psi)) if extremum == 'min' else int(np.argmax(np.abs(psi)))   # edge of theta*
        sgn = np.sign(psi[j])              # -1: usual cell, +1: reversed cell
        if sgn == 0 or not abs(psi[j]) >= psi_threshold:
            continue
        # below theta*: bins moving with sign sgn (descent if sgn < 0), above: sign -sgn
        sel = ((b < j) & (sgn * mf2[i] > 0)) | ((b >= j) & (sgn * mf2[i] < 0))
        cm = np.concatenate([[0.0], np.cumsum(np.where(sel, mf2[i], 0.0))]) / a_tot[i]
        lo, hi = cm[j], cm[-1] - cm[j]
        if not (sgn * lo > 0 and sgn * hi < 0):
            continue
        # q: -1 at the lowest theta, 0 at theta*, 1 at the highest; pr = q (usual) or -q (reversed)
        q = np.where(np.arange(nbin + 1) <= j, -1.0 + cm / lo, (cm - cm[j]) / hi)
        qs = 0.5 * (q + 1.0)
        at = 0.5 * (1.0 - sgn * pr)       # q at each pr, mapped to [0, 1]
        m_up[i], m_dn[i], pext[i] = (hi, lo, psi[j]) if sgn < 0 else (lo, hi, psi[j])
        out['theta'][i] = _interp_ascent(at, qs, edges)
        out['psi'][i] = _interp_ascent(at, qs, cm)
        for name, f in fs2.items():
            cf = np.concatenate([[0.0], np.cumsum(np.where(sel, f[i], 0.0))]) / a_tot[i]
            with np.errstate(invalid='ignore', divide='ignore'):
                f_out[name][i] = np.diff(_interp_ascent(at, qs, cf)) / np.diff(out['psi'][i])
    return {'pr': pr, 'M_up': m_up.reshape(lead), 'M_down': m_dn.reshape(lead), 'psi_ext': pext.reshape(lead),
            'reversed': (pext > 0).reshape(lead),
            'theta': out['theta'].reshape(lead + (pr.size,)), 'psi': out['psi'].reshape(lead + (pr.size,)),
            'f': {name: v.reshape(lead + (pr.size - 1,)) for name, v in f_out.items()}}
