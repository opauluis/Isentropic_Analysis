'''Mean Air Flow As Lagrangian Dynamics Approximation (MAFALDA).

Pauluis (2016, JAS 73, 4407-4425; P16) and Pauluis and Zhang (2017, JAS 74, 3367-3381; PZ17).

1. Mean trajectories are isolines of the isentropic streamfunction Psi(z, theta_e) < 0,
   Psi = (2k - 1) / (2N) min(Psi), k = 1..N (P16 Eq. 5), each carrying -min(Psi) / N.
   Optionally the bands [e_k-1, e_k] min(Psi) are uneven (band_edges, power > 1: narrower near
   Psi = 0, to resolve the deep cycles); cycle k is the isoline at mid-band and carries its band.
2. Properties along a trajectory are the conditional means at the same (z, theta_e) (P16 Eq. 6).
3. Each trajectory is a closed thermodynamic cycle, per unit mass of dry air (J/kg):

   P16 Eq. 12   Wmax = cyc T ds = Wb + Wp + Dg,
                Wb = cyc b dz,  Wp = G cyc r_T dz,  Dg = - sum_w cyc g_w dr_w  (w = v, l, i);
   total work   W = - cyc alpha_d dp = Wb + Wp + HOT  (P16 Eqs. 8-11; p = p(z) for an anelastic model);
   PZ17         dq = T ds + sum_w g_w dr_w  (= dh - alpha_d dp, Eqs. 3, 7),
                Q_in = cyc max(dq, 0),  Q_out = cyc min(dq, 0)                     (Eqs. 14-15),
                Q_in / T_in = cyc max(dq / T, 0),  Q_out / T_out = cyc min(dq / T, 0)  (Eqs. 16-17),
                eta_C = (T_in - T_out) / T_in,  Wcarnot = eta_C Q_in                 (Eq. 18),
                DG = - T_out sum_w cyc (g_w / T) dr_w                                 (Eq. 9),
                W_KE = W - Wp = Wcarnot - Wp - DG                                     (Eqs. 5, 10),
                eta = W_KE / Q_in                                                      (Eq. 1).

The loop integrals use the trapezoidal rule on the closed path (midpoint values per segment), and
dq / T per segment is ds + sum_w (g_w / T) dr_w with the same midpoint values, so that
Q_in / T_in + Q_out / T_out + DG / T_out = cyc ds = 0 holds exactly (PZ17 Eq. 8).

Two residuals check the reconstruction:
  'res_gibbs' = (Q_in + Q_out) - W: zero for exact thermodynamics on a cycle; with conditional means
                it measures how far the bin-mean states are from obeying the Gibbs relation;
  'res_hot'   = W - Wb - Wp: the higher-order term of P16 Eq. 10 (plus the anelastic/reference-state
                differences in the model's buoyancy).
Psi > 0 (overshoot, reversed upper cell) is ignored, as in P16.
'''
import numpy as np

from .thermo import (moist_entropy, moist_enthalpy, Gibbs_vapor, Gibbs_liquid, Gibbs_ice, alpha_dry,
                     es_water, vapor_pressure)

G = 9.81
EPSV = 0.61                       # SAM's virtual temperature coefficient (Rv/Rd - 1)
WATER = (('gv', 'rv'), ('gl', 'rl'), ('gi', 'ri'))
SUM_KEYS = ('Wmax', 'Wb', 'Wp', 'Dg', 'W', 'Q_in', 'Q_out', 'S_in', 'S_out', 'DG', 'W_KE',
            'Wcarnot', 'res_gibbs', 'res_hot')


def cycle_integral(a, b):
    '''Closed-loop integral cyc a db along a trajectory (trapezoidal rule, last point joins the first).'''
    a = np.asarray(a)
    b = np.asarray(b)
    return np.sum(0.5 * (a + np.roll(a, -1)) * (np.roll(b, -1) - b))


def _mid(a):
    a = np.asarray(a)
    return 0.5 * (a + np.roll(a, -1))


def _diff(a):
    a = np.asarray(a)
    return np.roll(a, -1) - a


def interp_zth(field, z, theta, zq, thq):
    '''Bilinear interpolation of field (nz, nbin) on the (z, theta) grid at points (zq, thq).'''
    def locate(x, xq):
        i = np.clip(np.searchsorted(x, xq) - 1, 0, len(x) - 2)
        t = np.clip((xq - x[i]) / (x[i + 1] - x[i]), 0.0, 1.0)
        return i, t
    k, tz = locate(np.asarray(z), np.asarray(zq))
    i, tt = locate(np.asarray(theta), np.asarray(thq))
    return ((1 - tz) * (1 - tt) * field[k, i] + (1 - tz) * tt * field[k, i + 1]
            + tz * (1 - tt) * field[k + 1, i] + tz * tt * field[k + 1, i + 1])


def band_edges(n=20, power=1.0):
    '''Edges e_0 = 0 < ... < e_n = 1, in units of min(Psi), of the bands of the n cycles: e_j = (j/n)**power.
    power = 1 gives the equal bands of P16 Eq. (5); power > 1 gives narrower bands near Psi = 0 (the deep cycles).'''
    return (np.arange(n + 1) / n) ** power


def trajectories(psi, z, theta_edge, n=20, z_surface=0.0, power=1.0, edges=None):
    '''MAFALDA mean trajectories: isolines of Psi at the levels of P16 Eq. (5).

    psi: streamfunction (nz, nbin), from analysis.streamfunction
    z: heights (nz), increasing
    theta_edge: theta_e at which psi is defined (upper bin edges, theta_bin + dth/2)
    n: number of cycles
    z_surface: if z[0] > z_surface, a row Psi = 0 (no flow through the surface) is added at
               z_surface so that the shallow cycles close; None to leave psi as it is
    power, edges: band edges in units of min(Psi), band_edges(n, power) unless edges (increasing
               from 0 to 1, n + 1 values) is given. Cycle k is the isoline at the middle of band k
               and carries its mass transport -min(Psi) (e_k - e_k-1). The default (power = 1) is
               P16 Eq. (5): Psi = (2k - 1) / (2n) min(Psi), each cycle carrying -min(Psi) / n.

    Returns a list of n dicts with
      'level': value of Psi on the trajectory
      'dpsi': mass transport of the cycle [kg m-2 s-1]
      'band': (e_k-1, e_k)
      'z', 'theta_e': closed path (last point not repeated), oriented along the flow
                      (upward where Psi increases with theta_e)
      'closed': whether the isoline is closed (an open one is closed by its chord)
      'z_top', 'z_bot': highest and lowest point
    For each level, the longest isoline is kept.
    '''
    import contourpy

    psi = np.nan_to_num(np.asarray(psi, float))
    z = np.asarray(z, float)
    theta_edge = np.asarray(theta_edge, float)
    if z_surface is not None and z[0] > z_surface:
        z = np.concatenate([[z_surface], z])
        psi = np.concatenate([np.zeros((1, psi.shape[1])), psi])
    psi_min = psi.min()
    edges = band_edges(n, power) if edges is None else np.asarray(edges, float)
    n = len(edges) - 1
    gen = contourpy.contour_generator(x=theta_edge, y=z, z=psi, line_type='Separate')
    dpsi_dz, dpsi_dth = np.gradient(psi, z, theta_edge)
    out = []
    for k in range(1, n + 1):
        level = 0.5 * (edges[k - 1] + edges[k]) * psi_min
        cyc = {'level': level, 'dpsi': -psi_min * (edges[k] - edges[k - 1]),
               'band': (float(edges[k - 1]), float(edges[k])), 'z': np.empty(0), 'theta_e': np.empty(0),
               'closed': False, 'z_top': np.nan, 'z_bot': np.nan}
        lines = gen.lines(level) if psi_min < 0 else []
        if lines:
            line = max(lines, key=len)
            cyc['closed'] = bool(np.allclose(line[0], line[-1]))
            if cyc['closed']:
                line = line[:-1]
            th, zz = line[:, 0], line[:, 1]
            # Mean flow in (z, theta_e) is along (dPsi/dtheta, -dPsi/dz)
            gz = interp_zth(dpsi_dth, z, theta_edge, zz, th)
            gth = -interp_zth(dpsi_dz, z, theta_edge, zz, th)
            if np.sum(_diff(zz) * gz + _diff(th) * gth) < 0:
                zz, th = zz[::-1], th[::-1]
            cyc.update({'z': zz, 'theta_e': th, 'z_top': zz.max(), 'z_bot': zz.min()})
        out.append(cyc)
    return out


def band_sums(psi, flux, edges):
    '''Sums of a binned flux over the Psi bands of the cycles, level by level.

    psi: streamfunction (nz, nbin) at the upper bin edges (cumulative sum of the mass flux from the
         lowest bin, so 0 at the lower edge of bin 0)
    flux: per-bin flux per unit domain area (nz, nbin) (e.g. MFB / A), or a stack (..., nz, nbin)
    edges: band edges in units of min(Psi), increasing from 0 to 1 (as in trajectories)

    Bin i spans Psi from psi[:, i-1] to psi[:, i]; the part of that interval inside band k,
    [e_k, e_k-1] min(Psi), takes the same fraction of the bin's flux (the flux spread uniformly in
    Psi across the bin). Returns (..., n, nz). For the mass flux itself this gives +dPsi_k on the
    ascending branch and -dPsi_k on the descending one; for a flux sum(rho w X) it gives
    dPsi_k (X_up - X_down) at each level, so that the z-integral is dPsi_k cyc X dz without any
    division by the mass flux. Bins with Psi > 0 (reversed cells) fall in no band.
    '''
    psi = np.nan_to_num(np.asarray(psi, float))
    flux = np.nan_to_num(np.asarray(flux, float))
    lev = np.asarray(edges, float) * psi.min()                     # 0 > lev_1 > ... > min(Psi)
    lower = np.concatenate([np.zeros(psi.shape[:-1] + (1,)), psi[..., :-1]], -1)
    lo, hi = np.minimum(lower, psi), np.maximum(lower, psi)
    width = hi - lo
    out = []
    for k in range(1, len(lev)):
        top, bot = lev[k - 1], lev[k]                              # band [bot, top], bot < top <= 0
        ov = np.clip(np.minimum(hi, top) - np.maximum(lo, bot), 0.0, None)
        inside = (psi >= bot) & (psi < top) if k > 1 else (psi >= bot) & (psi <= top)
        w = np.where(width > 0, ov / np.where(width > 0, width, 1.0), inside.astype(float))
        out.append(np.sum(flux * w, -1))
    return np.stack(out, -2)


def along(fields, z, theta, traj, profiles=None):
    '''Conditional means along a trajectory, P16 Eq. (6).

    fields: dict {name: conditional mean (nz, nbin)} on the (z, theta) grid (bin centers)
    traj: one element of trajectories()
    profiles: dict {name: profile (nz)} of functions of height only (e.g. the reference
              pressure 'p'), interpolated in z
    '''
    out = {name: interp_zth(f, z, theta, traj['z'], traj['theta_e']) for name, f in fields.items()}
    for name, f in (profiles or {}).items():
        out[name] = np.interp(traj['z'], z, f)
    return out


def work_budget(path, G=G):
    '''Work and heat budget of one cycle, P16 Eq. (12) and PZ17 Eqs. (1)-(18) [J per kg of dry air].

    path: dict of values along the cycle; uses whichever of these are present:
      'T', 's'                         -> Wmax = cyc T ds
      'b', 'z'                         -> Wb = cyc b dz
      'rt', 'z'                        -> Wp = G cyc r_T dz
      ('gv', 'rv'), ('gl', 'rl'), ('gi', 'ri') -> Dg = - sum cyc g_w dr_w
      'alpha', 'p'                     -> W = - cyc alpha_d dp
      'T', 's' and the Gibbs pairs     -> Q_in, Q_out, S_in, S_out (= Q / T), T_in, T_out, eta_C,
                                          Wcarnot, DG; with W and Wp also W_KE, eta
    and the residuals 'res_gibbs' = Q_in + Q_out - W, 'res_hot' = W - Wb - Wp.
    '''
    out = {}
    pairs = [(g, r) for g, r in WATER if g in path and r in path]
    if 'T' in path and 's' in path:
        out['Wmax'] = cycle_integral(path['T'], path['s'])
    if 'b' in path:
        out['Wb'] = cycle_integral(path['b'], path['z'])
    if 'rt' in path:
        out['Wp'] = G * cycle_integral(path['rt'], path['z'])
    if pairs:
        out['Dg'] = -sum(cycle_integral(path[g], path[r]) for g, r in pairs)
    if 'alpha' in path and 'p' in path:
        out['W'] = -cycle_integral(path['alpha'], path['p'])
    if 'T' in path and 's' in path and pairs:
        tm = _mid(path['T'])
        gdr = sum(_mid(path[g]) * _diff(path[r]) for g, r in pairs)
        gdr_t = sum(_mid(path[g]) / tm * _diff(path[r]) for g, r in pairs)
        dq = tm * _diff(path['s']) + gdr
        dq_t = _diff(path['s']) + gdr_t
        out.update(Q_in=np.sum(np.maximum(dq, 0.0)), Q_out=np.sum(np.minimum(dq, 0.0)),
                   S_in=np.sum(np.maximum(dq_t, 0.0)), S_out=np.sum(np.minimum(dq_t, 0.0)))
        out.update(_carnot(out['Q_in'], out['Q_out'], out['S_in'], out['S_out'], -np.sum(gdr_t)))
        if 'W' in out:
            out['res_gibbs'] = out['Q_in'] + out['Q_out'] - out['W']
    if 'W' in out and 'Wp' in out:
        out['W_KE'] = out['W'] - out['Wp']
        if 'Q_in' in out:
            out['eta'] = out['W_KE'] / out['Q_in'] if out['Q_in'] > 0 else np.nan
        if 'Wb' in out:
            out['res_hot'] = out['W'] - out['Wb'] - out['Wp']
    return out


def _carnot(q_in, q_out, s_in, s_out, gibbs_t):
    '''T_in, T_out, eta_C, Wcarnot and DG from the heat and entropy sums; gibbs_t = -sum cyc (g/T) dr.'''
    t_in = q_in / s_in if s_in > 0 else np.nan
    t_out = q_out / s_out if s_out < 0 else np.nan
    eta_c = (t_in - t_out) / t_in
    return {'T_in': t_in, 'T_out': t_out, 'eta_C': eta_c, 'Wcarnot': eta_c * q_in,
            'DG': t_out * gibbs_t}


def mafalda(psi, z, theta_edge, theta, fields, n=20, G=G, profiles=None, z_surface=0.0, power=1.0, edges=None,
            fluxes=None):
    '''Full MAFALDA analysis.

    psi: streamfunction (nz, nbin) at theta_edge
    z: heights (nz)
    theta_edge: theta_e of the streamfunction (upper bin edges)
    theta: theta_e of the conditional means (bin centers)
    fields: dict {name: conditional mean (nz, nbin)}, e.g. from state_fields plus 'b'
            (see work_budget for the names used)
    n: number of cycles
    profiles: dict {name: profile (nz)} of functions of height only, e.g. {'p': pbar}
    z_surface, power, edges: see trajectories
    fluxes: dict {name: per-bin flux per unit area (nz, nbin)}, e.g. the residual flux
            MFB / A - MF / A * b~ (the part of the measured flux that the conditional means miss).
            Each cycle gets 'flux_<name>' = int band_sums dz / dpsi, the flux-based counterpart
            of cyc X dz per unit mass (J/kg for b), and 'flux_<name>_z', the band sum per level.

    Returns a list of n dicts, one per cycle, with the trajectory, the fields along it
    ('path', including 'z' and 'theta_e'), and the terms of work_budget.
    totals() sums dpsi * W over the cycles for the power of the whole circulation [W m-2], P16 Eq. (14).
    '''
    cycles = trajectories(psi, z, theta_edge, n, z_surface=z_surface, power=power, edges=edges)
    zf = np.asarray(z, float)
    e = band_edges(n, power) if edges is None else np.asarray(edges, float)
    for name, f in (fluxes or {}).items():
        bs = band_sums(psi, f, e)                                  # (n, nz)
        integ = np.sum(0.5 * (bs[:, 1:] + bs[:, :-1]) * np.diff(zf), -1)
        if z_surface is not None and zf[0] > z_surface:            # flux 0 at the surface
            integ = integ + 0.5 * bs[:, 0] * (zf[0] - z_surface)
        for c, v, prof in zip(cycles, integ, bs):
            c[f'flux_{name}'] = v / c['dpsi'] if c['dpsi'] > 0 else np.nan
            c[f'flux_{name}_z'] = prof
    fields = dict(fields)
    profiles = dict(profiles or {})
    if z_surface is not None and zf[0] > z_surface:
        # extend fields and profiles to the surface row: constant, except p extrapolated linearly
        dz0 = zf[0] - z_surface
        zf = np.concatenate([[z_surface], zf])
        fields = {k: np.concatenate([np.asarray(v)[:1], np.asarray(v)]) for k, v in fields.items()}

        def extend(k, v):
            v = np.asarray(v, float)
            v0 = v[0] - dz0 * (v[1] - v[0]) / (zf[2] - zf[1]) if k == 'p' else v[0]
            return np.concatenate([[v0], v])
        profiles = {k: extend(k, v) for k, v in profiles.items()}
    for c in cycles:
        c['path'] = {'z': c['z'], 'theta_e': c['theta_e']}
        if len(c['z']) > 2:
            c['path'].update(along(fields, zf, theta, c, profiles))
            c.update(work_budget(c['path'], G))
    return cycles


def totals(cycles):
    '''Sum of dpsi * W over the cycles [W m-2], P16 Eq. (14), with the mean source and sink
    temperatures of the whole circulation (T_in = sum dpsi Q_in / sum dpsi S_in, PZ17 Eqs. 16-17)
    and its Carnot efficiency, Carnot work and DG recomputed from these sums.'''
    out = {}
    for key in SUM_KEYS:
        vals = [c['dpsi'] * c[key] for c in cycles if key in c and np.isfinite(c[key])]
        if vals:
            out[key] = float(np.sum(vals))
    if {'Q_in', 'Q_out', 'S_in', 'S_out', 'DG'} <= set(out):
        # sum of dpsi * (-cyc (g/T) dr) = -(S_in + S_out), since cyc ds = 0 on each cycle
        gibbs_t = -(out['S_in'] + out['S_out'])
        out.update(_carnot(out['Q_in'], out['Q_out'], out['S_in'], out['S_out'], gibbs_t))
        if 'W_KE' in out:
            out['eta'] = out['W_KE'] / out['Q_in']
    return out


def state_fields(p, T, rv, rl, ri):
    '''Thermodynamic state functions needed by MAFALDA, per unit mass of dry air.

    p [Pa] (any shape broadcasting against T, e.g. a reference profile p[:, None]), T [K],
    mixing ratios [kg/kg of dry air]. Either point values, to be binned in (z, theta_e) like any
    other field (exact conditional means, as in P16), or conditional means (bin-mean state, an
    approximation that is good for s, T, r_T but biased for g_v where relative humidity varies
    within a bin, P16 Sec. 6).

    Returns 's' (moist entropy, J/kg/K), 'h' (moist enthalpy, J/kg), 'alpha' (specific volume per
    unit mass of dry air, m3/kg), 'rt', 'rv', 'rl', 'ri', 'gv', 'gl', 'gi' (Gibbs free energies,
    J/kg, reference liquid water at 273.15 K), and 'RH' (relative humidity over liquid).
    '''
    p = np.asarray(p, float)
    T, rv, rl, ri = (np.asarray(a, float) for a in (T, rv, rl, ri))
    p = np.broadcast_to(p, T.shape)
    return {
        's': moist_entropy(p, T, rv, rl, ri),
        'h': moist_enthalpy(T, rv, rl, ri),
        'alpha': alpha_dry(p, T, rv),
        'rt': rv + rl + ri,
        'rv': rv, 'rl': rl, 'ri': ri,
        'gv': Gibbs_vapor(p, T, rv),
        'gl': Gibbs_liquid(T) + 0.0 * T,
        'gi': Gibbs_ice(T) + 0.0 * T,
        'RH': vapor_pressure(p, rv) / es_water(T),
    }


def thermo_fields(P, T, rv, rl, ri):
    '''Point-wise 's', 'rt', 'gv', 'gl', 'gi' (subset of state_fields, kept for compatibility).'''
    f = state_fields(P, T, rv, rl, ri)
    return {k: f[k] for k in ('s', 'rt', 'gv', 'gl', 'gi')}


def buoyancy_sam(T, qv, qn, qp, area, G=G, epsv=EPSV):
    '''Buoyancy as in SAM (buoyancy.f90), from conditional means on the (z, theta) grid.

    T, qv, qn (cloud condensate), qp (precipitation): conditional means (nz, nbin);
    area: fractional area of each bin (nz, nbin). The reference profiles T0, qv0, qn0, qp0 are the
    area-weighted horizontal means, so that sum(area * b) = 0 at every level. b is linear in the
    fields, so the conditional mean of b is exact from the conditional means.

        b = G / T0 [T0 (epsv (qv - qv0) - (qn - qn0) - (qp - qp0)) + (T - T0)(1 + epsv qv0 - qn0 - qp0)]
    '''
    area = np.asarray(area, float)
    tot = area.sum(-1, keepdims=True)

    def hmean(f):
        f = np.asarray(f, float)
        return np.nansum(area * f, -1, keepdims=True) / np.where(tot > 0, tot, np.nan)
    T0, qv0, qn0, qp0 = hmean(T), hmean(qv), hmean(qn), hmean(qp)
    return G / T0 * (T0 * (epsv * (qv - qv0) - (qn - qn0) - (qp - qp0))
                     + (T - T0) * (1.0 + epsv * qv0 - qn0 - qp0))
