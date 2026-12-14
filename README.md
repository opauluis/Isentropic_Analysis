# Isentropic_Analysis

Python tools for the isentropic analysis of convective motions (Pauluis and Mrowiec 2013)
and the Mean Air Flow As Lagrangian Dynamics Approximation, MAFALDA (Pauluis 2016;
Pauluis and Zhang 2017).

## Install

```
pip install -e .            # core (numpy, contourpy)
pip install -e ".[io,test]" # plus xarray/netCDF/intake for the scripts, and pytest
pip install -e ".[io,notebook]"  # plus JupyterLab, ipykernel and matplotlib
```

To use the environment from a shared Jupyter (e.g. Open OnDemand), register it as a kernel:

```
python -m ipykernel install --user --name iso --display-name "Python (iso)"
```

## Notebooks and git

Notebooks are committed without outputs. To keep running a notebook from showing up in
`git status` or blocking `git pull`, set up the nbstripout filter once in each clone:

```
pip install nbstripout          # into the venv you run Jupyter from
nbstripout --install            # in the repository root; writes .git/config only
```

`.gitattributes` applies the filter to `*.ipynb`. Git then reads notebooks with outputs
and execution counts removed, so you can run them freely. A pull that changes a notebook
replaces your copy, outputs included; to keep results, save them under another name
outside the repository first.

## Contents

- `isentropic/thermo.py`: thermodynamic constants and functions (saturation vapor pressure,
  moist entropy, equivalent potential temperature, Gibbs free energies, ...), and `retrieve_vapor`,
  the vapor mixing ratio that gives a frozen theta_e for given pressure, temperature and total water). Mixing ratios
  are per unit mass of dry air, pressure in Pa.
- `isentropic/binning.py`: conditional sums in (z, theta_e) coordinates
  (`iso_integral`, `iso_multi_integral`, `iso_multicell_integral`) and time-averaged
  conditional means (`iso_average`).
- `isentropic/analysis.py`: diagnostics from the conditional sums (Pauluis and Mrowiec 2013):
  isentropic distribution `<f>` (Eq. 1), streamfunction `Psi(z, theta_e)` (Eq. 3), conditional
  means, diabatic tendency `<rho dtheta_e/dt> = -dPsi/dz` and its isentropic mean (Eq. 10),
  and the two-stream mean ascent/descent `M_up`, `M_down`, `f_up`, `f_down` (Eqs. 14-17),
  and the bulk entrainment and detrainment rates of the mean ascent (`entrainment_two_stream`,
  Eqs. 20-23); `entrainment_two_stream_water` closes the ice-precipitation term
  with the total-water budget of the ascent; `entrainment_flux_water` does the same from measured
  fluxes sum(rho w h), sum(rho w qt), with the detrained air at given h and qt). `streamfunction_percentile` recasts Psi in (z, pr), pr in [-1, 1] a signed
  percentile of the descending (pr < 0) and ascending (pr > 0) mass flux, 0 at the extremum of Psi
  (reversed cells, with the ascent at lower theta_e than the descent, included).
- `isentropic/ased.py`: air-stream entrainment-detrainment (ASED, `ased_solve`): mass, water and
  moist static energy budgets of every pr slab on [-1, 1], coupled by two air streams in pr (G_E toward
  high pr, G_D toward low pr, both kept >= 0), solved per level by bounded least squares from a PM13
  two-stream start; `ased_cores` gives the entrainment and detrainment G_E/M_p, G_D/M_p of nested cores.
  The method is described in the module docstring.
- `isentropic/mafalda.py`: MAFALDA (Pauluis 2016; Pauluis and Zhang 2017). `mafalda` takes the
  streamfunction and conditional means on the (z, theta_e) grid and returns N cycles (isolines
  Psi = (2k-1)/(2N) min Psi), each with its path, the work decomposition `Wmax = Wb + Wp + Dg`
  (P16 Eq. 12), the total work `W = -cyc alpha_d dp`, and the heat-engine terms of PZ17 (Q_in, Q_out,
  T_in, T_out, Carnot efficiency, Gibbs penalty DG, W_KE, eta), plus the residuals
  `res_gibbs = Q_in + Q_out - W` and `res_hot = W - Wb - Wp`. `totals` gives the power of the
  whole circulation [W m-2] (P16 Eq. 14). `power` > 1 (or explicit `edges`) narrows the
  Psi bands near Psi = 0 so that more cycles resolve deep convection; each cycle carries its band.
  `band_sums` distributes a binned flux over the Psi bands level by level; with `fluxes=` (e.g. the
  residual flux MFB - MF b~ that the conditional means miss) each cycle gets its flux-based term,
  without dividing by the mass flux. `state_fields` evaluates s, h, alpha_d and the Gibbs free
  energies from (p, T, rv, rl, ri), either point-wise before binning or from conditional means;
  `buoyancy_sam` gives SAM's buoyancy from conditional means.
- `isentropic/sam.py`: SAM 3D output to mass flux, theta_e and frozen theta_e, cloud mask
  (QN > 0.01 g/kg), and the conditional sums in both coordinates.
- `scripts/sam_iso_integrals.py`: conditional sums of every snapshot of a SAM run, written to
  one netCDF file (`scripts/sam_iso_integrals.sbatch` runs it on Torch). The diagnostics are
  made from these files by `notebooks/isentropic_diagnostics.ipynb`.
- `scripts/cloud_botany_iso.py`: isentropic binning of the hourly 3D output of one Cloud Botany
  DALES member (EUREC4A intake catalog), one file per time; `scripts/cloud_botany_iso.sbatch`
  runs it on Levante as a job array over the members.
  `notebooks/cloud_botany_nan_check.ipynb` reads the `nan_log.csv` files it writes: which
  snapshots are done or must be redone, and how often reads from Swift were dropped.
  `scripts/cloud_botany_nan_report.py` lists the blocks of missing data from those logs, and
  `scripts/cloud_botany_find_chunks.py` names the Zarr chunk objects behind them that Swift
  lists but cannot serve; `scripts/cloud_botany_find_chunks.sbatch` runs both over all members.
  `cloud_botany_iso.py --refs` reads through DKRZ's reference file with the re-created chunks;
  `scripts/cloud_botany_redo.sbatch` redoes the affected snapshots with it into a separate directory.
  `scripts/cloud_botany_merge.py` (batch: `cloud_botany_merge.sbatch`) merges each member's
  per-time files into one `CB_ISO_EXP_<member>.nc` on /work, checked against the inputs.

```
python scripts/sam_iso_integrals.py RUN_DIR RUN_NAME [-o OUTPUT] [--times START:STOP:STEP]
python scripts/cloud_botany_iso.py MEMBER [TIMES] [SAVE_DIR]
```

- `fortran/era5/`: Fortran program for the daily isentropic analysis of ERA5 on pressure
  levels (theta_e bins, 3°×3° boxes, zonal-wavenumber decomposition of omega); see its README.

## Example

```python
import numpy as np
import xarray as xr
import isentropic as iso

ds = xr.open_mfdataset('EXP_001/CB_ISO_EXP_001_TIME_*.nc')   # output of scripts/cloud_botany_iso.py
area = ds.AREA.sum('time').values                    # sum over times = time average
mf = ds.MF.sum('time').values
z = ds.height.values

psi = iso.streamfunction(mf, area)                   # kg m-2 s-1 (MF in kg s-1, AREA in m2)
the_mean = iso.conditional_mean(ds.ATHE.sum('time').values, area)
ts = iso.two_stream(mf, area, {'qt': ds.RHOWQT.sum('time').values})
```

## Tests

```
pytest
```

The binning tests compare against the original loop implementation kept in
`tests/reference/iso_analysis_legacy.py`.

## References

- Pauluis, O. M., and A. A. Mrowiec, 2013: Isentropic analysis of convective motions.
  *J. Atmos. Sci.*, 70, 3673–3688.
- Pauluis, O. M., 2016: The mean air flow as Lagrangian dynamics approximation and its
  application to moist convection. *J. Atmos. Sci.*, 73, 4407–4425.
- Pauluis, O. M., and F. Zhang, 2017: Reconstruction of thermodynamic cycles in a
  high-resolution simulation of a hurricane. *J. Atmos. Sci.*, 74, 3367–3381.
