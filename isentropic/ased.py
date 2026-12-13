'''Air-stream entrainment-detrainment (ASED).

Entrainment and detrainment in (z, pr), pr in [-1, 1] the signed streamfunction percentile
(streamfunction_percentile), from budgets of mass, total water and moist static energy for every
slab [pr_j, pr_j+1] of the domain. The slabs are coupled by two air streams moving along pr:
G_E (entraining stream, toward high pr) and G_D (detraining stream, toward low pr), both >= 0
and zero at pr = -1 and 1, with signed slab rates

    e_j = G_E(pr_j) - G_E(pr_j+1),    d_j = G_D(pr_j) - G_D(pr_j+1).

A stream that gains mass in a slab takes in the slab's own air (h_j, q_j); a stream that loses
mass delivers its own air (h_E, q_E arriving at the slab's lower edge, h_D, q_D at its upper
edge). The signs of e and d give four cases:

    A  e > 0, d > 0   takes in G_E air, gives its own to G_D    (ascent-like)
    B  e < 0, d < 0   takes in G_D air, gives its own to G_E    (descent-like)
    C  e < 0, d > 0   gives its own air to both streams
    D  e > 0, d < 0   takes in air of both streams

Slab budgets, with X = dm/dz, g_h = df_h/dz - s_h, g_q = df_q/dz - s_q and starred air the
stream's or the slab's own according to the case:

    X = e - d,    g_q = e q_E* - d q_D* - p,    g_h = e h_E* - d h_D* + lf p.

Water gives p. Energy + lf * water eliminates p: with ht = h + lf q (lf of the slab, also for the
stream air) and S = g_h + lf g_q, the residual r = S - e ht_E* + d ht_D* is linear in e for a
given case, r = a - b e (continuous across e = 0 and d = 0):

    A  a = S - X ht      b = ht_E - ht       p = e q_E - d q - g_q
    B  a = S - X ht_D    b = ht - ht_D       p = -d q_D + e q - g_q
    C  a = S - X ht      b = 0               p = X q - g_q
    D  a = S - X ht_D    b = ht_E - ht_D     p = e q_E - d q_D - g_q

Mass gives G_D(pr_k) = G_E(pr_k) - C_k with C_k = sum_{j>=k} X_j, so the unknowns at each level
are the interior edge values of G_E, and G_E, G_D >= 0 become lower bounds G_E(pr_k) >= max(0, C_k).
Each iteration solves, per level, the bounded least squares

    min sum_j r_j^2 + lam dh_min^2 sum_j (e_j - e_j_prev)^2   subject to the bounds,

under-relaxes e, reclassifies the slabs from the signs of e and d, and rebuilds the streams and
their air (gaining streams mix in the slab's air with convex weights). Slabs alternating between
neighbouring cases sit on a kink of r and are pinned there (e = 0 or d = 0). G_D(-1) = -sum X is
not imposed: it measures the mass inconsistency of the data.
'''
import warnings

import numpy as np

CASES = np.array(['A', 'B', 'C', 'D'])
_SIGN_E = np.array([1, -1, -1, 1])     # sign of e in cases A, B, C, D
_SIGN_D = np.array([1, -1, 1, -1])     # sign of d


def nnls(A, b, max_iter=None):
    '''Lawson-Hanson non-negative least squares: min |A x - b| subject to x >= 0.'''
    n = A.shape[1]
    P, x = np.zeros(n, bool), np.zeros(n)
    w = A.T @ (b - A @ x)
    tol = 1e-10 * max(1.0, np.abs(A).max() * max(1.0, np.abs(b).max()))
    for _ in range(max_iter or 3 * n):
        if P.all() or w[~P].max() <= tol:
            break
        P[np.argmax(np.where(P, -np.inf, w))] = True
        while True:
            zz = np.zeros(n)
            zz[P] = np.linalg.lstsq(A[:, P], b, rcond=None)[0]
            if (zz[P] > 0).all():
                x = zz
                break
            neg = P & (zz <= 0)
            alpha = np.min(x[neg] / (x[neg] - zz[neg]))
            x = x + alpha * (zz - x)
            P &= x > 0
            x[~P] = 0.0
            if not P.any():
                break
        w = A.T @ (b - A @ x)
    return x


def ased_coefficients(case, dm, gh, gq, h, q, lf, h_e, q_e, h_d, q_d):
    '''Coefficients of the energy residual r = a - b e of each slab for its case (0 A, 1 B, 2 C, 3 D).

    h_e, q_e: G_E air arriving at each slab's lower edge; h_d, q_d: G_D air at its upper edge.
    All arrays broadcast to (..., nslab).
    '''
    ht, ht_e, ht_d = h + lf * q, h_e + lf * q_e, h_d + lf * q_d
    s = gh + lf * gq
    num = s - dm * ht
    a = np.select([case == 0, case == 1, case == 3], [num, num - dm * (ht_d - ht), s - dm * ht_d], num)
    b = np.select([case == 0, case == 1, case == 3], [ht_e - ht, -(ht_d - ht), ht_e - ht_d], 0.0)
    return a, b


def ased_classify(e, d, dm, prev):
    '''Case of each slab from the signs of e and d (0 A, 1 B, 2 C, 3 D).

    A rate smaller than 1e-4 of the level's sum |dm/dz| keeps the sign that its previous case gives it.
    '''
    tol = 1e-4 * np.nansum(np.abs(dm), -1, keepdims=True)
    pv = np.where((prev >= 0) & (prev < 4), prev, 2)
    se = np.where(np.abs(e) > tol, np.sign(e), _SIGN_E[pv])
    sd = np.where(np.abs(d) > tol, np.sign(d), _SIGN_D[pv])
    return np.select([(se > 0) & (sd > 0), (se < 0) & (sd < 0), (se < 0) & (sd > 0)], [0, 1, 2], 3)


def _mix(g, qs, gain, qx):
    # stream g (its >= 0 part) carrying qs takes in gain >= 0 of air qx, with convex weights
    g = np.maximum(g, 0.0)
    tot = g + gain
    with np.errstate(invalid='ignore', divide='ignore'):
        w = np.where(tot > 0, gain / np.where(tot > 0, tot, 1.0), 1.0)
    return (1 - w) * qs + w * qx


def ased_streams(e, d, h, q, h_e0, q_e0, h_d0, q_d0):
    '''G_E integrated up from pr = -1 and G_D down from pr = 1 (edges, (..., nslab + 1)), with their air.

    h_e0, q_e0, h_d0, q_d0: (..., nslab + 1) current stream air; the entry values (G_E at pr = -1,
    G_D at pr = 1) are kept, and a gaining stream mixes in the slab's own air (h, q).
    '''
    e0, d0 = np.nan_to_num(e), np.nan_to_num(d)
    nsl = e0.shape[-1]
    GE, GD = np.zeros(e0.shape[:-1] + (nsl + 1,)), np.zeros(e0.shape[:-1] + (nsl + 1,))
    HE, QE, HD, QD = (np.array(x, dtype=float, copy=True) for x in (h_e0, q_e0, h_d0, q_d0))
    for j in range(nsl):
        GE[..., j + 1] = GE[..., j] - e0[..., j]
        gain = np.maximum(-e0[..., j], 0.0)
        HE[..., j + 1] = np.where(gain > 0, _mix(GE[..., j], HE[..., j], gain, h[..., j]), HE[..., j])
        QE[..., j + 1] = np.where(gain > 0, _mix(GE[..., j], QE[..., j], gain, q[..., j]), QE[..., j])
    for j in range(nsl - 1, -1, -1):
        GD[..., j] = GD[..., j + 1] + d0[..., j]
        gain = np.maximum(d0[..., j], 0.0)
        HD[..., j] = np.where(gain > 0, _mix(GD[..., j + 1], HD[..., j + 1], gain, h[..., j]), HD[..., j + 1])
        QD[..., j] = np.where(gain > 0, _mix(GD[..., j + 1], QD[..., j + 1], gain, q[..., j]), QD[..., j + 1])
    return GE, GD, HE, QE, HD, QD


def _edge_matrix(nsl):
    # e = E g from the interior edge values g of G_E (G_E(-1) = G_E(1) = 0)
    E = np.zeros((nsl, nsl - 1))
    E[np.arange(1, nsl), np.arange(nsl - 1)] = 1.0
    E[np.arange(nsl - 1), np.arange(nsl - 1)] = -1.0
    return E


def ased_solve(dm, gh, gq, h, q, lf, h_e0, q_e0, h_d0, q_d0, pr_mid, mask=None, **kw):
    '''Air-stream entrainment-detrainment: solve all levels (see the module docstring).

    dm, gh, gq: (nz, nslab) slab dm/dz, df_h/dz - s_h, df_q/dz - s_q per unit area
        [kg m-3 s-1, W m-3, kg m-3 s-1]; slabs ordered from pr = -1 to pr = 1.
    h, q, lf: (nz, nslab) the slab's own moist static energy [J/kg], total water [kg/kg], L_f f_ice [J/kg].
    h_e0, q_e0: (nz,) air of G_E to start with (e.g. the descent flux mean H-, q-);
    h_d0, q_d0: (nz,) air of G_D to start with (e.g. the ascent flux mean H+, q+).
    pr_mid: (nslab,) slab mid-points; the start is the PM13 two-stream: case A on pr > 0, B on pr < 0,
        e uniform on each side.
    mask: (nz,) levels to solve (default: levels with finite dm).
    alpha: under-relaxation of e and of the stream air; tol_h [J/kg], tol_q [kg/kg]: largest change of
        the stream air, tol_e: largest change of e relative to the level's sum |dm/dz|, all below for
        n_conv iterations to converge; n_pin, n_hist: pin a slab that changes sign of e or d n_pin times
        in the last n_hist iterations; lam, dh_min [J/kg]: weight of the pull toward the previous e;
        dh_ref [J/kg]: scale of the least squares; pin_weight: weight of the pin rows.
    tol_h_loose [J/kg], tol_q_loose [kg/kg]: optional looser tolerances; a level that does not converge
        but whose last changes of the stream air are below them is returned as loosely converged
        (`loose`), with its last iterate kept instead of NaN.

    Returns a dict:
        e, d, p: (nz, nslab) slab rates [kg m-3 s-1] (NaN at levels not converged, not loosely
        converged, or not solved);
        r: (nz, nslab) energy residual [W m-3] where |r| > 1e-3 of the level's largest |b e|, else NaN;
        case: (nz, nslab) 0 A, 1 B, 2 C, 3 D (-1 where not converged);
        GE, GD: (nz, nslab + 1) streams on the edges [kg m-3 s-1, sums of the slab rates];
        HE, QE, HD, QD: (nz, nslab + 1) stream air; converged: (nz,) bool; it_conv: (nz,) iteration at
        which each level converged (-1 if not); n_iter: iterations done; pin_e, pin_d: (nz, nslab) pins;
        flips: (nz, nslab) case changes; history: (n_hist, nz, nslab) last cases; dH, dq: (nz,) last changes;
        loose: (nz,) bool, levels kept by the loose tolerances (all False without tol_h_loose).
    '''
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'All-NaN slice encountered', RuntimeWarning)   # levels not solved
        warnings.filterwarnings('ignore', 'Mean of empty slice', RuntimeWarning)
        return _ased_solve(dm, gh, gq, h, q, lf, h_e0, q_e0, h_d0, q_d0, pr_mid, mask, **kw)


def _ased_solve(dm, gh, gq, h, q, lf, h_e0, q_e0, h_d0, q_d0, pr_mid, mask=None, *,
               alpha=0.3, n_iter=300, tol_h=1.0, tol_q=1e-6, tol_e=1e-3, n_conv=5,
               n_pin=6, n_hist=30, lam=1e-2, dh_min=500.0, dh_ref=1e3, pin_weight=1e2,
               tol_h_loose=None, tol_q_loose=None):
    dm, gh, gq, h, q, lf = (np.asarray(x, dtype=float) for x in (dm, gh, gq, h, q, lf))
    nz, nsl = dm.shape
    if mask is None:
        mask = np.isfinite(dm).all(-1)
    mask = np.asarray(mask, bool)
    E = _edge_matrix(nsl)
    ones = np.ones((nz, nsl + 1))
    HE, QE = np.asarray(h_e0, float)[:, None] * ones, np.asarray(q_e0, float)[:, None] * ones
    HD, QD = np.asarray(h_d0, float)[:, None] * ones, np.asarray(q_d0, float)[:, None] * ones

    # Start: PM13 two-stream, A on pr > 0 and B on pr < 0, e replaced by its mean on each side
    up = np.broadcast_to(np.asarray(pr_mid)[None, :] > 0, (nz, nsl))
    num0 = gh - h * dm + lf * (gq - q * dm)
    with np.errstate(invalid='ignore', divide='ignore'):
        e_a = num0 / (HE[:, :-1] - h + lf * (QE[:, :-1] - q))     # A: inflow e at the G_E air
        i_b = num0 / (HD[:, 1:] - h + lf * (QD[:, 1:] - q))       # B: inflow -d at the G_D air
        side = lambda x: np.where(up, np.nanmean(np.where(up, x, np.nan), -1, keepdims=True),
                                  np.nanmean(np.where(~up, x, np.nan), -1, keepdims=True))
        eprev = np.nan_to_num(side(np.where(up, e_a, dm - i_b)))
    case = np.where(up, 0, 1)

    c = np.sqrt(lam) * dh_min / dh_ref
    flips = np.zeros((nz, nsl), int)
    hist = np.full((n_hist, nz, nsl), -1)
    pin_e, pin_d = np.zeros((nz, nsl), bool), np.zeros((nz, nsl), bool)
    small, it_conv = np.zeros(nz, int), np.full(nz, -1)
    sum_dm = np.nansum(np.abs(dm), -1)
    dH = dq = np.full(nz, np.nan)
    for it in range(n_iter):
        # 1. bounded least squares per level, with the cases and stream air of the last iteration
        h_e, q_e, h_d, q_d = HE[:, :-1], QE[:, :-1], HD[:, 1:], QD[:, 1:]
        a, b = ased_coefficients(case, dm, gh, gq, h, q, lf, h_e, q_e, h_d, q_d)
        e = np.full((nz, nsl), np.nan)
        for k in np.where(mask)[0]:
            X = dm[k]
            if not np.isfinite(X).all():
                continue
            C = np.cumsum(X[::-1])[::-1]
            lb = np.maximum(0.0, C[1:])
            Gs = np.nansum(np.abs(X)) + 1e-30
            ak, bk = np.nan_to_num(a[k]), np.nan_to_num(b[k])
            ep = np.nan_to_num(eprev[k])
            Elb = E @ lb
            A_ = np.r_[bk[:, None] * E / dh_ref, c * E]
            y_ = np.r_[(ak - bk * Elb) / (dh_ref * Gs), c * (ep - Elb) / Gs]
            pe, pd = np.where(pin_e[k])[0], np.where(pin_d[k] & ~pin_e[k])[0]
            if len(pe) or len(pd):
                A_ = np.r_[A_, pin_weight * E[pe], pin_weight * E[pd]]
                y_ = np.r_[y_, pin_weight * (0.0 - E[pe] @ lb) / Gs, pin_weight * (X[pd] - E[pd] @ lb) / Gs]
            e[k] = E @ (lb + Gs * nnls(A_, y_))
        # 2. under-relax e (convex combinations stay within the bounds); 3. reclassify
        e = np.where(np.isfinite(eprev) & np.isfinite(e) & (eprev != 0), eprev + alpha * (e - eprev), e)
        d = e - dm
        cnew = ased_classify(e, d, dm, case)
        a, b = ased_coefficients(cnew, dm, gh, gq, h, q, lf, h_e, q_e, h_d, q_d)
        r = a - b * e
        p = np.select([cnew == 0, cnew == 1, cnew == 3],
                      [e * q_e - d * q - gq, -d * q_d + e * q - gq, e * q_e - d * q_d - gq], dm * q - gq)
        scale = np.nanmax(np.abs(b * e), -1, keepdims=True)
        r = np.where(np.abs(r) > 1e-3 * scale, r, np.nan)
        # 4. streams and their air; relax the air
        GE, GD, HEn, QEn, HDn, QDn = ased_streams(e, d, h, q, HE, QE, HD, QD)
        bad = ~mask[:, None] | ~np.isfinite(e)
        e, d, p, r = [np.where(bad, np.nan, x) for x in (e, d, p, r)]
        cnew = np.where(bad, -1, cnew)
        de = np.nanmax(np.abs(np.where(np.isfinite(e), e, eprev) - eprev), -1) / (sum_dm + 1e-30)
        eprev = np.where(np.isfinite(e), e, eprev)
        dH = alpha * np.nanmax(np.abs(np.r_['-1', HEn - HE, HDn - HD]), -1)
        dq = alpha * np.nanmax(np.abs(np.r_['-1', QEn - QE, QDn - QD]), -1)
        HE, QE = HE + alpha * (HEn - HE), QE + alpha * (QEn - QE)
        HD, QD = HD + alpha * (HDn - HD), QD + alpha * (QDn - QD)
        # pins: a slab alternating between neighbouring cases sits on a kink of r (sticky)
        flips += cnew != case
        hist = np.r_[hist[1:], cnew[None]]
        if n_pin:
            hs = hist[-min(n_hist, it + 1):]
            okh = (hs >= 0) & (hs < 4)
            se = np.where(okh, _SIGN_E[np.clip(hs, 0, 3)], 0)
            sd = np.where(okh, _SIGN_D[np.clip(hs, 0, 3)], 0)
            ne = ((se[1:] != se[:-1]) & okh[1:] & okh[:-1]).sum(0)
            nd = ((sd[1:] != sd[:-1]) & okh[1:] & okh[:-1]).sum(0)
            newpin = ~(pin_e | pin_d) & (np.maximum(ne, nd) >= n_pin)
            pin_e |= newpin & (ne >= nd)
            pin_d |= newpin & (nd > ne)
        case = cnew
        # convergence: r is continuous across case boundaries, so the test is on e, not on the cases
        below = (dH < tol_h) & (dq < tol_q) & (de < tol_e)
        small = np.where(below, small + 1, 0)
        it_conv = np.where((small == n_conv) & (it_conv < 0), it + 1, np.where(small == 0, -1, it_conv))
        if np.all((small >= n_conv)[mask]):
            break
    converged = mask & (small >= n_conv)
    # loosely converged: not converged, but the last change of the stream air is below the loose tolerances
    loose = np.zeros(nz, bool)
    if tol_h_loose is not None:
        with np.errstate(invalid='ignore'):
            loose = mask & ~converged & (dH < tol_h_loose) & (dq < (np.inf if tol_q_loose is None else tol_q_loose))
    keep = (converged | loose)[:, None]
    return dict(e=np.where(keep, e, np.nan), d=np.where(keep, d, np.nan), p=np.where(keep, p, np.nan),
                r=np.where(keep, r, np.nan), case=np.where(keep, case, -1),
                GE=np.where(keep, GE, np.nan), GD=np.where(keep, GD, np.nan),
                HE=HE, QE=QE, HD=HD, QD=QD, converged=converged, it_conv=it_conv, n_iter=it + 1,
                pin_e=pin_e, pin_d=pin_d, flips=flips, history=hist, dH=dH, dq=dq, loose=loose)


def ased_cores(GE, GD, m_core):
    '''Entrainment and detrainment rates of nested cores from the ASED streams.

    Everything that crosses pr_t is carried by the two streams, so the core above pr_t, with mass
    flux m_core = M_p(pr_t) > 0, has eps = G_E(pr_t)/M_p and delta = G_D(pr_t)/M_p [m-1], with
    eps - delta = dln(M_p)/dz. GE, GD, m_core: values at the same edges (..., n).
    '''
    with np.errstate(invalid='ignore', divide='ignore'):
        ok = np.asarray(m_core) > 0
        return np.where(ok, GE / m_core, np.nan), np.where(ok, GD / m_core, np.nan)
