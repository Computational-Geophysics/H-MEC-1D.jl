# H-MEC 1D: Hydro-Mechanical Earthquake Cycles

**Fluid-driven strain localization and the thickness of dynamic shear bands in poromechanical fault zones.**

This repository contains the Julia and Python code accompanying

> **Dal Zilio, L. & Gerya, T.** *Fluid-driven strain localization controls fault thickness and earthquake rupture dynamics* (2026).

It implements a one-dimensional, fully two-phase (solid and fluid) **Hydro-Mechanical Earthquake Cycles (H-MEC)** solver, a 1D steady-state Couette reduction, a linear stability analysis (LSA), and the scripts that reproduce every figure of the paper.

The question is what sets the width of the shear band that forms during an earthquake. Rate-and-state friction (RSF) embedded in a continuum has no internal length scale, so the band collapses onto a single grid cell and its width follows the mesh. Coupling **rate-strengthening visco-plasticity** to **two-phase poromechanics** introduces a physical length scale, set by the competition between **pore-fluid pressure diffusion** (stabilizing) and **effective-stress weakening** (destabilizing). The resulting shear bands converge under mesh refinement, and their thickness is predicted from material parameters and slip rate.

<p align="center">
 <img src="figures/png/figure1.png" alt="Tectonic setting, fault-zone shear element and the slip spectrum" width="85%">
</p>
<p align="center"><em>Fig. 1. (a) A strike-slip fault and the arctangent profile of interseismic velocity across it. (b) A fluid-saturated fault element under shear, in which pore pressure <code>p_f</code> counteracts the normal stress. (c) The thickness of the deforming zone across the slip spectrum, from tectonic loading through slow slip to dynamic rupture.</em></p>

---

## Table of contents

- [Key result](#key-result)
- [Repository layout](#repository-layout)
- [Physics and governing equations](#physics-and-governing-equations)
- [Numerical algorithm](#numerical-algorithm)
- [Analytical theory](#analytical-theory)
- [Figures and the scripts that produce them](#figures-and-the-scripts-that-produce-them)
- [Reference parameters](#reference-parameters)
- [Getting started](#getting-started)
- [Reproducing the paper](#reproducing-the-paper)
- [Citation](#citation)
- [Authors and license](#authors-and-license)

---

## Key result

The linear stability analysis gives a cutoff wavelength $\lambda_c$ below which pore-pressure perturbations decay. In the dynamic simulations the band thickness is a fixed multiple of it,

$$
h = \kappa \lambda_c = 2\pi\kappa\sqrt{\frac{(1-\phi)\eta_\phi k}{\Lambda_w \eta_f}},
\qquad \kappa = 1.32,
$$

with $\kappa$ calibrated on the reference simulation. The same $\kappa$ predicts the band of a simulation with four times larger permeability to within 30% without adjustment. Written in terms of the slip rate $V$ across the band,

$$
h \simeq (2\pi\kappa)^2\,\frac{(1-\phi)\,k\,\tau}{\phi\,\Lambda_w\,\eta_f\,V},
\qquad h \propto k^{0.97}\,V^{-0.94}\ \text{at fixed effective pressure.}
$$

For $k=10^{-18}\ \mathrm{m^2}$ and $p_\mathrm{eff}=20$ MPa this gives 55 m at $10^{-7}$ m/s. The reference earthquake reaches an inflection width of 0.27 mm at its peak slip rate of 0.25 m/s.

<p align="center">
 <img src="figures/png/figure10.png" alt="Measured against predicted shear-band thickness" width="90%">
</p>

---

## Repository layout

```
H-MEC-1D.jl/
├── src/
│   └── h_mec_1D.jl                 # 1D H-MEC dynamic solver (both rheologies)
├── analysis/
│   ├── 1D_steady_state.jl          # Steady-state Couette reduction (Fig. 7)
│   ├── LSA_dispersion_analysis.jl  # Dispersion relation (original Julia version)
│   └── analytical_vs_modeling.jl   # Numerics against the LSA scaling (original Julia version)
├── plotting/
│   ├── plot_setup.jl               # Grid resolution (Fig. 2b)
│   ├── plot_vslip_snapshots.jl     # Slip-rate profiles (Fig. 5a,b)
│   ├── plot_eps_pf_snapshots.jl    # Strain-rate and fluid-pressure profiles (Fig. 5c,d)
│   └── plot_couette_results.jl     # Couette profiles, stress and width against velocity (Fig. 7)
├── revision_analysis/              # Python analysis and figure scripts, run table (RUNS.md)
├── figures/
│   ├── figure1.pdf ... figure13.pdf  # Figures of the paper
│   ├── png/                        # 300-dpi PNG versions shown in this README
│   └── sources/                    # Hand-drawn panels used to compose Fig. 1
├── results/                        # Default I/O directory of the Julia scripts
├── Project.toml, Manifest.toml     # Julia environment
├── LICENSE
└── README.md
```

The solver and the post-processing scripts communicate through plain-text evolution files (`EVO_*.txt`, `fault.txt`, `couette_*.txt`) and `JLD2` checkpoints. The Julia scripts read from and write to `results/` at the repository root, or to the directory given by `HMEC_RESULTS`. The Python scripts in `revision_analysis/` read the simulations from `HMEC_RUNS` (default `runs/`) and write figures to `HMEC_FIGS` (default `figures_revision/`).

---

## Physics and governing equations

H-MEC treats a fluid-saturated fault zone as a fully compressible, two-phase porous continuum in which solid deformation and fluid flow are coupled through volumetric conservation laws and an effective-stress constitutive description (Dal Zilio et al., 2022). Frictional strength and viscous compaction depend on the **effective pressure**

$$
p_\mathrm{eff} \equiv p_t - p_f,
$$

where the total pressure $p_t=-\sigma^t_{kk}/3$ is the mean total stress and $p_f$ the pore-fluid pressure.

**Total momentum**, with solid and fluid inertia,

$$
\frac{\partial \sigma^{t}_{ij}}{\partial x_j} + \rho_t g_i = (1-\phi)\rho_s\frac{D_s v^{s}_i}{Dt} + \phi\rho_f\frac{D_f v^{f}_i}{Dt},
\qquad
\sigma^{t}_{ij} = \sigma'_{ij} - p_t \delta_{ij},
$$

with $\rho_t = (1-\phi)\rho_s + \phi\rho_f$ and $\sigma'_{ij}$ the deviatoric stress.

**Darcy's law**, with the fluid acceleration,

$$
v_D = \phi\left(v^f - v^s\right) = -\frac{k}{\eta_f}\left(\nabla p_f - \rho_f\left(g - \frac{D_f v^f}{Dt}\right)\right).
$$

The fluid acceleration introduces a relaxation time $\rho_f k/(\eta_f\phi)\approx10^{-10}$ s, far below the smallest time step. Removing it (`HMEC_DARCY_INERTIA=0`) does not change the results.

**Mass conservation** of the solid and fluid phases, with shear-induced dilatancy entering with opposite signs,

$$
\nabla\cdot v^{s} = -\frac{1}{K_d}\left(\frac{D_s p_t}{Dt} - \alpha \frac{D_f p_f}{Dt}\right) - \frac{p_\mathrm{eff}}{\eta_\phi(1-\phi)} + \sin\psi\,\dot\gamma_p,
$$

$$
\nabla\cdot v_D = \frac{\alpha}{K_d}\left(\frac{D_s p_t}{Dt} - \frac{1}{B}\frac{D_f p_f}{Dt}\right) + \frac{p_\mathrm{eff}}{\eta_\phi(1-\phi)} - \sin\psi\,\dot\gamma_p,
$$

where $K_d$ is the drained bulk modulus, $\alpha$ the Biot–Willis coefficient, $B$ the Skempton coefficient, $\eta_\phi$ the compaction viscosity, $\psi$ the dilation angle and $\dot\gamma_p$ the plastic shear strain rate. The dilation angle follows the pressure-dependent relation of Zhao & Cai (2010) with a fixed plastic-strain argument (`HMEC_DILAT`, default $1.5\times10^{-4}$, i.e. $\psi=0.003^\circ$ at 60 MPa). Porosity is held fixed in the coefficients. The cumulative compaction of the simulated events is 2–3% of the porosity.

The deviatoric stress follows a Maxwell visco-elasto-plastic relation,

$$
\sigma'_{ij} = 2 \eta_\mathrm{eff} \dot\varepsilon'_{ij} \chi + \sigma'^{0}_{ij}(1-\chi),
\qquad
\chi = \frac{\Delta t\, G}{\Delta t\, G + \eta_\mathrm{eff}}.
$$

### Two constitutive choices for fault rheology

The rheology is chosen with `HMEC_RHEOLOGY` (default `rate_and_state`).

**1. Rate-and-state friction (`rate_and_state`).** The regularized form of Lapusta et al. (2000),

$$
\tau = a\, p_\mathrm{eff}\, \sinh^{-1}\left[\frac{V}{2V_0}\exp\left(\frac{\mu_0 + b\ln(V_0\theta/L)}{a}\right)\right],
$$

with the aging law $\dot\theta = 1 - V\theta/L$, is applied through a Drucker–Prager yield criterion with $V = 2\dot\varepsilon'_{II,p}\,w$ and $w$ equal to the local grid spacing. This law has no spatial diffusion operator, and the dynamic band collapses onto one cell on every grid tested (Fig. 4).

**2. Rate-strengthening visco-plasticity (`rate_strengthening`).** A non-associated, rate-dependent plasticity (Yi et al., 2018) in which the Drucker–Prager yield stress is scaled by a power law of the local shear strain rate,

$$
\tau = \left(C + \mu_0 p_\mathrm{eff}\right)\left(\frac{\dot\gamma}{\dot\gamma_0}\right)^{m},
\qquad
\dot\gamma = 2 \dot\varepsilon'_{II,p},
$$

with cohesion $C$, friction coefficient $\mu_0$, reference rate $\dot\gamma_0=2\dot\varepsilon_0$ and rate-strengthening exponent $m=0.03$. Coupled to fluid diffusion, this rheology produces a band of finite, mesh-convergent thickness (Figs. 5 and 6).

Both branches solve their yield law at each node by bisection, to an absolute stress tolerance of $10^{-3}$ Pa. The visco-plastic viscosity $\eta_{vp} = \tau_{II}/(2\dot\varepsilon_{II,p})$ is combined harmonically with the background viscosity.

### The compaction viscosity

From two-phase compaction theory (McKenzie, 1984; Connolly & Podladchikov, 1998),

$$
\eta_\phi = \frac{\eta_s}{\phi},
\qquad
\frac{1}{\eta_s} = \frac{1}{\eta_s^0} + \frac{\dot\gamma_{pl}}{\tau}
\quad\xrightarrow{\text{yielding}}\quad
\eta_s = \frac{\tau}{\dot\gamma}.
$$

Because $\eta_s \propto \tau/\dot\gamma$, the compaction viscosity responds to changes in strain rate. This rate dependence is the destabilizing feedback of the stability analysis.

---

## Numerical algorithm

The equations are discretized with a conservative finite-difference scheme on a fully staggered Eulerian grid. The reference domain is a layer 40 km thick with $N_y = 481$ nodes. The spacing grows geometrically by a factor 1.074 per cell from $\Delta y_\min = 50$ µm at the center to 1.4 km at the boundaries (Fig. 2b), so there is no constant-resolution core. During the dynamic phase the band is resolved by 5–11 cells.

```
for each time step:
  choose Δt (Lapusta–Liu stiffness criterion for RSF, adaptive for rate strengthening)
  for each global Picard iteration on the visco-plastic viscosity:
    1. update the visco-plastic and compaction viscosities and the dilation angle
    2. assemble one sparse system for the six unknowns per node
       (Pt, Vxs, Vys, Pf, VxD, VyD)
    3. solve by direct LU factorization
    4. compute strain rates, visco-elastic stresses and invariants
    5. plastic return mapping at each node (bisection on τII)
    6. check convergence of the plastic residual, adapt Δt if needed
  store stresses and pressures, append EVO_*.txt, write a JLD2 checkpoint every savematstep steps
```

The time step ranges from about $10^{8}$ s during interseismic loading to $3\times10^{-8}$ s at the coseismic peak. On the second stress invariant of the shear nodes, the out-of-plane normal deviator enters without interpolation weights. In the saved states of the simulations of the paper this changes the invariant by less than $1.2\times10^{-4}$ in relative terms.

---

## Analytical theory

### 1. Steady-state Couette reduction and the passive pressure-decay length

For steady simple shear of a layer sheared by $\pm V_p/2$ (Fig. 3), with uniform total pressure and shear stress, the effective pressure obeys

$$
\frac{k}{\eta_f} \frac{d^2 p_\mathrm{eff}}{dy^2} = \frac{p_\mathrm{eff}}{\eta_\phi(1-\phi)} - \sin\psi\,\dot\gamma,
\qquad
\ell_p = \sqrt{\frac{k\, \eta_\phi(1-\phi)}{\eta_f}}.
$$

$\ell_p$ is the distance over which Darcy flow can exchange fluid in the time the skeleton needs to compact. It is a property of the passive response and does not by itself cause localization. Appendix A of the paper derives the reduction with the vertical momentum balance retained, which changes $\ell_p$ by a factor 1.007 for $\phi=0.01$. Implemented in `analysis/1D_steady_state.jl`.

<p align="center"><img src="figures/png/figure3.png" alt="1D steady-state Couette reduction" width="70%"></p>

### 2. Linear stability analysis and the cutoff wavelength

At uniform total pressure the pore pressure obeys

$$
S \frac{\partial p_f}{\partial t} = \frac{k}{\eta_f} \frac{\partial^2 p_f}{\partial y^2} + \frac{p_\mathrm{eff}}{\eta_\phi(1-\phi)},
\qquad
S = \frac{\alpha\beta_d}{B}.
$$

Perturbing with $\delta p_f \propto e^{\Gamma t + i q y}$ at uniform shear stress defines the **weakening number**

$$
\Lambda_w = \frac{\mu_0 p_\mathrm{eff}}{m (C + \mu_0 p_\mathrm{eff})} - 1
$$

and the **dispersion relation**

$$
\Gamma(q) = -D q^2 + W,
\qquad
D = \frac{k}{\eta_f S},
\qquad
W = \frac{\Lambda_w}{S\, \eta_\phi(1-\phi)},
\qquad
q_c^2 = \frac{\Lambda_w \eta_f}{(1-\phi)\, \eta_\phi k},
\qquad
\lambda_c = \frac{2\pi}{q_c}.
$$

The storage coefficient cancels in $q_c$, so storage sets the growth rate but not the cutoff. Instability requires $\Lambda_w > 0$. Dilatancy reduces $\Lambda_w$, by less than 8% over the slip rates used to calibrate $\kappa$. Perturbation experiments in the full numerical model give a cutoff within 2% of the prediction (Fig. 8). The symbolic derivation with the vertical momentum balance is in `revision_analysis/lsa_full.py`.

---

## Figures and the scripts that produce them

The simulation behind each figure and its settings are listed in [`revision_analysis/RUNS.md`](revision_analysis/RUNS.md). Python scripts are in `revision_analysis/`.

| Fig | Content | Produced by |
|----|---------|-------------|
| 1 | Tectonic setting, fault element, slip spectrum | `fig1_context.py` (panel a), `fig1.tex` with `figures/sources/figure1_panels_bc.pdf` (b, c) |
| 2 | Model setup and grid | drawn, panel b from `plotting/plot_setup.jl` |
| 3 | Couette reduction | drawn |
| 4 | Rate-and-state friction collapses onto one cell | `fig_rsf.py` |
| 5 | Localization in the reference simulation | `plotting/plot_vslip_snapshots.jl`, `plotting/plot_eps_pf_snapshots.jl`, `compose.tex` |
| 6 | Mesh convergence and control simulations | `fig_mesh.py` |
| 7 | Steady-state Couette solutions | `analysis/1D_steady_state.jl`, `plotting/plot_couette_results.jl`, `c6.tex` |
| 8 | Numerical test of the dispersion relation | `lsa_measure.py`, `fig_lsa_num.py` |
| 9 | Structure of the dispersion relation | `fig_lsa_theory.py` |
| 10 | Measured against predicted thickness | `perm_test.py`, `fig_validation.py` |
| 11 | Permeability and dilatancy scans, slow slip | `fig_slowslip.py`, `fig_h_vs_V_dil.py` |
| 12 | Predicted thickness and its uncertainty | `param_map.py` |
| 13 | Synthesis of the mechanism | drawn |

Table 2 of the paper is produced by `mesh_table.py` and `mesh_compare.py`. The numbers quoted in the text that do not come from a figure or table script (mesh-convergence statistics, control simulations, cumulative compaction, dilatancy correction to the weakening number, widths of the slow events, Eq. 33 and the sensitivity of Sec. 5.5) are printed by `paper_numbers.py`. The band widths used by all scripts are computed in `band.py`.

### Model setup and grid (Fig. 2)

A layer 40 km thick is sheared by boundary velocities $\mp10^{-9}$ m/s. The grid is refined geometrically from 1.4 km at the boundaries to 50 µm at the center.

<p align="center"><img src="figures/png/figure2.png" alt="1D model setup and grid resolution" width="60%"></p>

### Failure of rate-and-state friction in a continuum (Fig. 4)

A layer 5 cm thick is sheared at 1 cm/s on uniform grids of 125, 62.5, 50 and 31.25 µm. On every grid the band ends in a single cell, and its half-slip width equals the grid spacing at 0.5 m/s.

<p align="center"><img src="figures/png/figure4.png" alt="RSF collapse onto one grid cell" width="90%"></p>

### Localization with rate-strengthening visco-plasticity (Fig. 5)

The reference simulation localizes from interseismic loading to a dynamic band. The inflection width decreases from 0.24 m at $6\times10^{-5}$ m/s to 0.27 mm at the peak.

<p align="center"><img src="figures/png/figure5.png" alt="Localization in the reference simulation" width="75%"></p>

### Mesh convergence and control simulations (Fig. 6)

With minimum grid spacings of 100, 50 and 25 µm, the width carrying 90% of the slip just below the peak is 0.65, 0.58 and 0.57 mm. Removing fluid acceleration changes nothing. Without the pore-pressure feedback on strength the layer creeps steadily and does not localize.

<p align="center"><img src="figures/png/figure6.png" alt="Mesh convergence and controls" width="90%"></p>

### Steady-state Couette solutions (Fig. 7)

The stress–velocity response is non-monotonic. The steady band width depends on the drainage distance as well as on the velocity, so the steady solutions do not give an intrinsic band thickness.

<p align="center"><img src="figures/png/figure7.png" alt="Couette steady-state results" width="80%"></p>

### Numerical test of the dispersion relation (Fig. 8)

Single sinusoidal pore-pressure modes in a homogeneously yielding layer. The growth rate changes sign at 1067 m⁻¹, 1.1% above the predicted cutoff.

<p align="center"><img src="figures/png/figure8.png" alt="Measured dispersion relation" width="90%"></p>

### Structure of the dispersion relation (Fig. 9)

<p align="center"><img src="figures/png/figure9.png" alt="Dispersion relation" width="85%"></p>

### Measured against predicted thickness (Fig. 10)

Shown under [Key result](#key-result). $\kappa = 1.32$ is fitted on the reference simulation and predicts the simulation with $k = 4\times10^{-18}$ m² without adjustment.

### From earthquakes to slow slip (Fig. 11)

Permeability alone gives either fast events or decaying transients. Increasing the dilation angle lowers the largest slip rate over five orders of magnitude and produces a slow event that peaks at $2\times10^{-6}$ m/s in a band 18 m thick.

<p align="center"><img src="figures/png/figure11.png" alt="Permeability and dilatancy scans" width="85%"></p>

### Predicted thickness and its uncertainty (Fig. 12)

<p align="center"><img src="figures/png/figure12.png" alt="Predicted thickness against slip rate" width="90%"></p>

### Mechanism (Fig. 13)

<p align="center"><img src="figures/png/figure13.png" alt="Strain localization and dynamic rupture" width="65%"></p>

---

## Reference parameters

Table 1 of the paper (set in `src/h_mec_1D.jl` and mirrored in the analysis scripts).

| Symbol | Description | Value |
|--------|-------------|-------|
| $\pm V_p$ | Boundary velocities | $\mp1\times10^{-9}\ \mathrm{m/s}$ |
| $G$ | Shear modulus | $3.0\times10^{10}\ \mathrm{Pa}$ |
| $\rho_s,\rho_f$ | Solid and fluid density | $3000,\ 1000\ \mathrm{kg\,m^{-3}}$ |
| $\phi_0$ | Porosity | $0.01$ |
| $k$ | Permeability | $1\times10^{-18}\ \mathrm{m^2}$ |
| $\eta_f$ | Fluid viscosity | $1\times10^{-3}\ \mathrm{Pa\,s}$ |
| $\beta_f,\beta_s$ | Fluid and solid compressibility | $4\times10^{-10},\ 2.5\times10^{-11}\ \mathrm{Pa^{-1}}$ |
| $\eta_\phi$ | Compaction viscosity | $\eta_s/\phi$ |
| $\eta^0$ | Background solid viscosity | $1\times10^{30}\ \mathrm{Pa\,s}$ |
| $\beta_d$ | Drained compressibility, $(\phi/G+\beta_s)/(1-\phi)$ | $2.56\times10^{-11}\ \mathrm{Pa^{-1}}$ |
| $\alpha$ | Biot–Willis coefficient, $1-\beta_s/\beta_d$ | $0.023$ |
| $B$ | Skempton coefficient | $0.136$ |
| $C$ | Cohesion | $5\times10^{6}\ \mathrm{Pa}$ |
| $\mu_0$ | Friction coefficient | $0.3$ |
| $m$ | Rate-strengthening exponent | $0.03$ |
| $\dot\varepsilon_0$ | Reference strain rate | $5\times10^{-13}\ \mathrm{s^{-1}}$ |
| $p_{t,0},\ p_{f,0}$ | Initial total and far-field fluid pressure | $70,\ 10\ \mathrm{MPa}$ |
| $p_\mathrm{eff}$ | Effective pressure at the drained boundaries | $60\ \mathrm{MPa}$ |
| $\psi$ | Dilation angle at 60 and 1.4 MPa | $0.003^\circ,\ 0.047^\circ$ |
| $S$ | Storage coefficient, $\alpha\beta_d/B$ | $4.3\times10^{-12}\ \mathrm{Pa^{-1}}$ |
| $D$ | Hydraulic diffusivity, $k/(\eta_f S)$ | $2.3\times10^{-4}\ \mathrm{m^2\,s^{-1}}$ |

For rate-and-state simulations $a=0.012$, $b=0.016$, $L=0.2$ m and $V_0=10^{-9}$ m/s (`ARSF`, `BRSF`, `LRSF`, `V0` in the code). The resolution test of Fig. 4 uses $L=20$ µm.

---

## Getting started

The Julia environment is pinned in `Manifest.toml` (Julia 1.12.7). Install it from the repository root with

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

The Python scripts need Python 3 with `numpy`, `scipy`, `matplotlib`, `cmcrameri` and `sympy`, and a LaTeX installation for the text rendering. The composed figures need `pdflatex`.

---

## Reproducing the paper

All commands run from the repository root.

**1. Dynamic simulations.** The model is configured with environment variables. Unset variables keep the reference setup.

```bash
julia --project=. src/h_mec_1D.jl                                        # rate-and-state, writes results/
HMEC_RHEOLOGY=rate_strengthening julia --project=. src/h_mec_1D.jl       # reference simulation
revision_analysis/run_case.sh RS_ref HMEC_RHEOLOGY=rate_strengthening    # same, writes runs/RS_ref/ with meta.txt
```

| Variable | Default | Meaning |
|---|---|---|
| `HMEC_RHEOLOGY` | `rate_and_state` | `rate_and_state` or `rate_strengthening` |
| `HMEC_NY`, `HMEC_BMIN` | `481`, `5e-5` | number of nodes, minimum grid spacing (m) |
| `HMEC_PERM` | `1e-18` | permeability (m²) |
| `HMEC_DILAT` | `1.5e-4` | plastic-strain argument of the dilation-angle relation (0 removes dilatancy) |
| `HMEC_DARCY_INERTIA` | `1` | factor on the fluid acceleration in Darcy's law |
| `HMEC_FREEZE_PEFF` | `0` | `1`: yield stress uses the effective pressure of its first plastic evaluation |
| `HMEC_SETUP=lsa`, `HMEC_LSA_*` | off | uniform layer for the perturbation experiments and the RSF resolution test |
| `HMEC_RSF_L`, `HMEC_RSF_OM0`, `HMEC_RSF_DTFAC` | `0.2`, `30`, `1` | RSF slip distance, initial state, time-step factor |
| `HMEC_STOP_DECAY`, `HMEC_STOP_PLATEAU`, `HMEC_MAXSTEPS` | off, `150`, `1e6` | end the simulation after the event peak or after a number of steps |
| `HMEC_RESTART` | empty | path of a `JLD2` checkpoint to restart from |
| `HMEC_RESULTS` | `results/` | output directory |

The settings of every simulation of the paper are in [`revision_analysis/RUNS.md`](revision_analysis/RUNS.md).

**2. Steady-state Couette solutions (Fig. 7).**

```bash
COUETTE_VXPOW="-1.0:-0.2:-14.0" julia --project=. analysis/1D_steady_state.jl
julia --project=. plotting/plot_couette_results.jl
```

`COUETTE_YSIZE` fixes the half-layer thickness, `COUETTE_DIL` sets $\sin\psi$ and `COUETTE_YMOM=1` retains the vertical momentum balance.

**3. Julia snapshot plots (Figs. 2b and 5).**

```bash
HMEC_RESULTS=runs/RS_ref julia --project=. plotting/plot_vslip_snapshots.jl
HMEC_RESULTS=runs/RS_ref julia --project=. plotting/plot_eps_pf_snapshots.jl
julia --project=. plotting/plot_setup.jl
```

**4. Python figures.**

```bash
HMEC_RUNS=runs HMEC_FIGS=figures_revision python3 revision_analysis/fig_rsf.py
```

and likewise for the other scripts in the table above. The numbers quoted in the text are printed by

```bash
HMEC_RUNS=runs python3 revision_analysis/paper_numbers.py
```

**5. Composed figures.**

```bash
pdflatex -output-directory figures_revision revision_analysis/fig1.tex
pdflatex -output-directory figures_revision -jobname figure5 \
  "\def\topfile{runs/RS_ref/vslip_snapshots.pdf}\def\botfile{runs/RS_ref/EIIp_pressure_profiles.pdf}\input{revision_analysis/compose.tex}"
pdflatex -output-directory figures_revision -jobname figure7 \
  "\def\topfile{results/couette_profiles_normalized.pdf}\def\botfile{results/couette_tau_width_vs_V.pdf}\input{revision_analysis/c6.tex}"
```

---

## Citation

```bibtex
@article{DalZilioGerya2026,
  author = {Dal Zilio, Luca and Gerya, Taras},
  title  = {Fluid-driven strain localization controls fault thickness and earthquake rupture dynamics},
  year   = {2026}
}
```

The H-MEC framework was introduced by Dal Zilio et al. (2022), *Tectonophysics*. The constitutive ingredients build on Dieterich (1979), Ruina (1983), Lapusta et al. (2000), Yi et al. (2018), Zhao & Cai (2010), McKenzie (1984) and Connolly & Podladchikov (1998), and the stability analysis on Bai (1982), Rice et al. (2014) and Barras & Brantut (2025).

## Authors and license

- **Luca Dal Zilio**, Earth Observatory of Singapore and Asian School of the Environment, Nanyang Technological University.
- **Taras Gerya**, Institute of Geophysics, Department of Earth Sciences, ETH Zürich.

Released under the [MIT License](LICENSE).
