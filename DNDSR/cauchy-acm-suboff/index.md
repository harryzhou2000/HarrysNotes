---
title: "Artificial compressibility in Cauchy and the DARPA SUBOFF AFF8 benchmark"
slug: cauchy-acm-suboff
date: 2026-11-27T12:00:00+08:00
type: post
draft: false
math: true
categories: ["DNDSR"]
tags: ["Cauchy", "artificial compressibility", "SUBOFF", "SST", "CUDA"]
description: "Vortex refinement, SUBOFF surface pressure and friction, and matched A100 performance and memory measurements."
image: https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/longitudinal-section.png
---

**Archive synthesis · 27 November 2026.** Cauchy reproduced the translating-vortex space–time refinement trend and sustained multi-thousand-update SST continuations on the fully appended SUBOFF geometry. On the finer AFF8-02 mesh the successful P2/Q3 continuation used a Barth-limited P1 overlay for the two turbulence variables. Its upper-hull pressure follows the measured aft suction and pressure recovery. The friction estimate is systematically low. The published A100 kernel changes reduced a matched P2 nonlinear update from 1.100 to 0.774 seconds.

The steady surface comparison uses fields from sustained P1 and P2 runs. A saved iterate can be compared with the experiment even when its residual exceeds the convergence threshold. This report excludes runs lasting only one or two steady corrections or at most one transient step. The historical record reviewed here contains no successful P3 steady field meeting that inclusion rule.

## A. Equations and the two time scales

In the solver's nondimensional state, density is identically one. The four flow unknowns are the three Cartesian velocity components followed by relative mechanical pressure. SA adds one transported scalar and SST adds two. On a stationary mesh, the inviscid normal flux for the four flow channels is \((u_n\mathbf u+p\mathbf n,\ u_n)\), where \(u_n=\mathbf u\cdot\mathbf n\). The last divergence enforces continuity. Newtonian and turbulent stresses enter momentum, and the SST equations add their own diffusion, production and destruction. The present SUBOFF configuration uses constant molecular kinematic viscosity, the strain-limited SST-2003m implementation, and Roe ACM flux. There is no density or energy positivity calculation on flow4. Turbulence scalar safeguards still matter. [Kirabo ACM reference implementation](https://github.com/Kirabo167/DNDSR-Kirabo/tree/13ccfe58f85c53b9840269b8e52412b7b6fbd885) · [Flux and pseudo-time matrix implementation](https://github.com/harryzhou2000/DNDSR/blob/35913f4fa0d824ff4893c2601190b07d686bac76/src/Cauchy/Physics/ACMFlux.hpp) 

Let \(R\) be the volume-normalized spatial RHS and \(Q=(u,v,w,p,k,\omega)^T\). The physical equations are \(M\partial_t Q=R(Q)\), with \(M=\mathrm{diag}(1,1,1,0,1,1)\). The pressure participates in fluxes, updates and reconstruction. Its physical mass is zero. Artificial compressibility supplies an invertible **pseudo-time** block to compute the correction. In the four flow channels it is

$$
\Gamma=\begin{bmatrix} I_3 &(1+\alpha)\mathbf u/\beta^2\\0&1/\beta^2\end{bmatrix}.
$$

The scalar channels have unit diagonal. SUBOFF uses \(\alpha=0\), \(\beta^2=4\). Even at constant density the velocity–pressure column generally survives. For a method-normalized single-stage equation one can write \(r=r_{other}+aR(Q)-(m/\Delta t)MQ\). With integrated spatial Jacobian \(J\), one approximate correction solves \([V\Gamma/\Delta\tau+(m/\Delta t)VM-aJ]\delta Q=Vr\). The method supplies \(a,m\) and history. The local CFL supplies \(\Delta\tau\). This explains the full diagonal **block** requirement and why the pseudo-time term disappears from the converged residual and from the FAS defect.

Steady BDF1 takes the infinite physical-step limit. BDF and implicit Runge–Kutta retain physical accumulation on velocity and transported scalars; history/stage **state** arithmetic applies \(M\), while **rate** arithmetic retains the continuity RHS. DITR has two coupled stage equations and the same distinction applies to each. SSPRK on its own cannot advance the algebraic pressure channel. An explicit first ESDIRK stage needs a discretely consistent initial continuity residual. A closed periodic system also needs a pressure datum; vortex comparisons remove the arbitrary constant from pressure. The SUBOFF outer pressure reference fixes the gauge used below.  

## B. Evidence for accuracy before the hull case

The periodic translating vortex separates cleanly from the turbulence and wall-boundary questions. On the fixed 20² mesh all eight qualified method profiles completed one translation at three timesteps. Three-dt **self-orders** for velocity were 1.861 for BDF2, 1.987 for trapezoidal, 1.970/2.900/3.923 for ESDIRK2/3/4 and 2.962/3.234 for the qualified DITR U2R1/U2R2 choices. BDF1 yielded only 0.177 on its particular coarse sequence. U2R1 used stage fraction 1/3. Those details matter when quoting an order. Projecting the initial analytic cell averages reduced discrete continuity RMS from 4.19e−6 to 3.76e−12 with an RMS velocity change of 3.33e−6. In a separate 100-step BDF1 CPU/CUDA comparison, maximum endpoint differences were below 1e−14.  

The joint refinement below uses P3 VR and ESDIRK4 to **t=1**. Every implicit stage passed. Errors compare cell averages with the analytical field.

| Cells | Physical dt | Accepted stages | Velocity L2 | Gauge-aligned pressure L2 |
|---|---:|---:|---:|---:|
| 20² | 0.25 | 20 | 2.1244e−5 | 4.8520e−6 |
| 40² | 0.125 | 40 | 1.8011e−7 | 1.5494e−7 |
| 80² | 0.0625 | 80 | 3.2492e−9 | 1.0399e−8 |

![Vortex space-time refinement](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/vortex-space-time.png)

The last pressure slope is 3.90. The much steeper velocity slopes on this smooth Fourier field mix spatial, temporal and projection errors. The turbulent flat plate supplies a separate test of wall physics: the coarse direct-P1 SST snapshot gave \(C_f=0.002659\) at \(x/L=0.960137\), 1.34% below the CFL3D reference despite a nonlinear target ratio of 1,148. A credible wall observable and nonlinear convergence are separate tests. [Vortex source data](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/vortex-space-time.csv) · [SA/SST plate profiles](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/sa-sst-cfl3d.svg) · [CFL3D SST reference](https://tmbwg.github.io/turbmodels/flatplate_sst.html)

## C. Steady SUBOFF SST fields and experimental comparison

AFF8 contains the hull, sail and cruciform stern appendages. The meshes represent the same zero-incidence configuration with 3,648,473 cells (01) and 4,823,991 cells (02). Reference scales are \(L=4.356\) m, \(U=2.75482\) m/s and \(\rho=1000\) kg/m³, giving \(Re_L=12\) million and dynamic pressure about 3.795 kPa. The imposed nondimensional freestream has \(k=3.025\times10^{-10}\) and \(\omega=0.726\). Reported surface pressures use the configured zero far-field pressure. [Startup config](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/configs/acm_suboff_aff8_02_p1.json) · [Continuation config](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/configs/acm_suboff_aff8_02_p2q3.json)

**What sustained the continuation.** Direct P1 Green–Gauss and mean RANS face transport supplied the starting fields. For P2 the flow components retain modal VR. The overlay inserts the limited physical P1 gradient into the RANS linear coefficients and clears their higher modes. The 150200 and 164500 continuations use reconstructed RANS face values. The latter uses face-evaluated eddy viscosity, the half-max nodal wall-distance rule in the first layer, one VR Jacobi sweep and three AmgX V-cycles per nonlinear update. On AFF8-02, fully modal unlimited RANS failed within 320 updates. An unlimited P1 overlay failed around update 116. Adding Barth sustained over 5,000 updates; the later continuation also produced update 4,000 after restoring face viscosity and quadrature-distance evaluation. The saved velocity target ratio at that latest snapshot was 3,593 (acceptance ≤1). This is evidence for the stabilizing role of the limited overlay on these restarts. [Run inventory](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/local-runs.csv)

![AFF8-02 P2/Q3 longitudinal section at steady update 4000](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/longitudinal-section.png)

An earlier AFF8-01 P2 continuation localized the initial omega excursion to the sail tip: update 32 reached a cell mean of 4.892e11 in code units about 0.133 mm from the sail. Omega residual growth preceded the velocity spike. The AFF8-01 P3/Q3 continuation failed around update 198. Its 197 timed corrections give a timing sample and show the velocity residual growing sharply near the end of the run. [P3 residual history](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/p3-steady-history.pdf) [Sail-tip onset](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/sail-tip-onset.png) · [P3 terminal history](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/p3-terminal-history.csv)

**Why the P3 residual spikes.** This AFF8-01 continuation used unlimited P3 reconstruction, mean RANS face values, one VR sweep and three AMG cycles. The stopping criterion observes velocity only. In stdout, the \(\omega\) residual jumped from \(1.80\times10^8\) to \(2.08\times10^9\) at correction 189 while the velocity criterion was still improving. By correction 195 the \(\omega\) residual had reached \(1.48\times10^{10}\). At 196 the raw transverse velocity residual rose from 0.0127 to 27.7. At 198 it reached \(1.26\times10^7\) and the run aborted. The timing CSV labels these last four corrections 194–197 for console corrections 195–198 (one-index offset over this interval). The common signal in the raw residuals and the normalized criterion establishes genuine divergence. This log gives the ordering of the instability. It does not identify a triggering cell or isolate the flux, source, or linear correction in this P3 run. [Terminal records with both indices](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/p3-terminal-history.csv)

![Velocity convergence criterion of the failed P3 continuation](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/p3-steady-history.png)

### Measured pressure and wall friction along the upper meridian

The comparison uses the **fully appended AFF8** upper-hull measurements of Huang et al., 19th Symposium on Naval Hydrodynamics, Figs. 9 and 13, as digitized in the linked reproduction dataset. The reference specifies wind-tunnel \(Re_L=1.2\times10^7\), uncorrected measured pressure, pressure uncertainty ±0.015 and friction uncertainty ±0.0002. No additive pressure alignment or friction fit was applied. The repository retains the two small source tables with their provenance headers. [Published digitization and checksums](https://zenodo.org/records/22692726) · [Pressure stations](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/reference/cp_hull_aff8_primary_fig9.csv) · [Friction stations](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/reference/cf_hull_aff8_primary_fig13.csv)

On each mesh we select hull faces within 5° of the upper meridian and ±0.005 in x/L of a station, then take their unweighted median. Hull zone 3 excludes the appendages. Shaded x intervals mark sail and vertical-fin roots; taps there are omitted from the paired statistics because the upper meridian intersects an appendage. Abscissae are saved code coordinates with length scaled by L. The figure joins discrete samples for readability. The archived station table gives sample counts as well as the paired values. [Extraction](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/analyze.py) · [Station comparisons](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/meridian.csv)

![Experimental AFF8 upper-meridian stations compared with Cauchy](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/meridian.png)

* **Pressure.** \(C_p=2p_{code}\) uses adjacent-cell gauge pressure. For P2/Q3, the station mean absolute difference is 0.0185; P1 on the same mesh gives 0.0221. At \(x/L=0.781\) the aft suction is −0.222 versus −0.226 measured, and at 0.927 recovery reaches +0.191 in both. The largest forebody discrepancy is at 0.035 (−0.174 versus −0.109). Recovery is early or too strong near 0.857 (+0.081 versus +0.033). These differences cover finite-volume sampling, experimental reference, incomplete relaxation and discretization.
* **Friction.** On the internal P1 and P2 outputs, facial flux was absent. The plotted estimate is \(C_f=2\nu_{code}|u_t|/d_c\), using adjacent-cell tangential speed and solver-exported cell-center wall distance. For P2 all 11 eligible stations fall below the experiment, with mean deficit 0.000885. At 0.506 it gives 0.00177 versus 0.00274; it captures the depression at 0.849 (0.000978 versus 0.000991) but misses the subsequent recovery. The independent P1 AFF8-01 update-6000 recovery used the solver's actual numerical tangential wall flux; it also falls low, by 0.000820 on average. This makes a postprocessing-only explanation less persuasive, although the flux and proxy curves here come from different snapshots. Wall resolution, low freestream turbulence/transition history and nonlinear convergence are plausible contributors; this archive does not isolate them.
* **Traction.** Pressure loads the surface normally, while wall shear acts tangentially. The P2 visualization estimates total magnitude as \(\sqrt{p_g^2+|\tau_w|^2}\). Across wall faces the unweighted median is 0.635 kPa and the 95th percentile 1.54 kPa; the corresponding shear estimates are 2.60 and 19.9 Pa. Pressure dominates the total magnitude, so a smooth total-traction plot can conceal a friction discrepancy. The P1 flux recovery has area-weighted median shear of 6.40 Pa on the hull, 10.63 Pa on the sail and 8.82–9.02 Pa on the fins. The fraction of area with \(y^+\le1\) is 95.1% on the hull and 33.4% on the sail. Different estimators and weightings prevent a direct comparison of those medians. [P2 wall map](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/wall-traction.png) · [P1 numerical traction and y+](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/update-6000-wall-fields.png) · [Zone statistics](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/p1-wall-statistics.json)

![P2/Q3 surface traction and wall shear estimates at correction 4000](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/wall-traction.png)

## D. Where the CUDA time went

A matched AFF8-02 restart makes this progression interpretable. The solvers cold-started P2/Q3 coefficients from identical P1 update-4000 means. Each used six components, one VR sweep and three AmgX cycles. Caliper and Nsight Systems recorded eight forced updates on one A100 80 GB PCIe with 16 host threads. Times are means over four warmed start-to-start intervals. Profiled wall time includes launch and scheduling costs. The original direct-P1 path measured 610 ms/update; its linear solve alone accounted for about 397 ms of GPU work. Moving to modal quadrature made face flux a second major expense.

![Matched CUDA optimization sequence](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/figures/cuda.png)

| AFF8-02 P2/Q3 route | Face flux, ms | Flux Jacobian, ms | AMG block products, ms | Whole update, ms |
|---|---:|---:|---:|---:|
| One thread/face, full row Jacobian, vendor products | 320.6 | 148.8 | 313.0 | 1100.2 |
| CTA-segmented face quadrature, 128 threads | 197.7 | 150.5 | 312.6 | 979.6 |
| Also reuse transport speed in interior SST columns | 198.0 | 119.1 | 312.6 | 947.7 |
| Also use warp-per-block-row sparse products | 197.2 | 119.2 | 172.9 | 807.5 |
| Published operator and per-level routing | 197.7 | 119.1 | 143.5 | 773.8 |

The final path uses shared face packages to distribute quadrature work, retains the full boundary Jacobian treatment, and selects native sparse/diagonal products for the six-component hierarchy. Across seven levels it issues 114 sparse and 210 diagonal products per turn. A generic cuSPARSE API swap alone had little effect. The end-to-end reduction is **29.7%**, with field-scaled maximum difference 4.37e−10 after eight updates. Source integration remained about 91 ms/update.  [Trial timings](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/timings.csv) · [Per-level comparisons](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/by-level.csv)

The VR study used the AFF8-01 graph and full FP64 raw matrices in a fixed-input microbenchmark. At 3/9/19 modes, original versus best sweep times were 20.11→7.54, 45.71→20.72 and 134.04→54.42 ms. Three modes used eight SIMT lanes per cell. Nine and nineteen modes used a warp per cell, FP64 MMA and prefetching. These are full-domain kernel times. In the integrated AFF8-02 P2 case, with different storage and a faster starting sweep, the corresponding before/after was 57.0→52.1 ms per nonlinear update. Adding the two speedups would overstate the gain. [Full-domain microbenchmark samples](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/vr-full-domain.csv)

## E. Time per nonlinear correction

A turn includes spatial evaluation, reconstruction if configured, assembled linear work and the correction. The tables distinguish long steady-mode histories and matched profiling intervals. Setup, output, terminal observations and the cost of reaching a physical solution are different measures. The [local run inventory](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/local-runs.csv) contains **40** local histories with timing samples, including diagnostically useful histories from failed continuations, with mean, median, number of rows, resolved numerical settings and terminal status. Direct gradient runs retain inactive CFV config fields in JSON; they perform zero modal sweeps.

| Steady-mode field or timing series | Hardware | Spatial setup · VR sweeps / AMG cycles | Measured median s/update |
|---|---|---|---:|
| AFF8-01 P1 startup | A100 | Direct GG P1 midpoint · 0 / 3 | 0.495 |
| AFF8-02 P1 startup | A100 | Direct GG P1 midpoint · 0 / 3 | 0.624 |
| AFF8-02 130920 / 150200 / 164500 | A100 | P2/Q3 · 1 / 3 | 1.064 / 1.062 / 1.063 |
| AFF8-01 P3 continuation, 197 timed corrections before failure | A100 | P3/Q3 · 1 / 3 | 1.049 |
| AFF8-02 steady timing, 50 turns | A100 / Spark GB10 | P2/Q3 · 1 / 3 | 1.048 / 4.550 |
| AFF8-02 steady timing, 50 turns | cs CPU 64 / 128 ranks | P2/Q3 · 1 / 3 native AMG | 5.323 / 2.715 |

The longer production runs predate the published 774-ms A100 route. The GB10 steady run used FP32 B with a full FP64 inverse. CPU uses native FP64 VR and native aggregate AMG; GPU uses AmgX. These are measured solver implementations. Hardware-only speedup would require the same algorithm and precision across devices.

[50-update timing records](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/evidence/completed-timings.csv)

## F. GPU memory, ownership and what changed

A Runtime snapshot counts registered live Array allocations at one observation. The AmgX allocator reports its own requested and reserved storage. A board sample also includes the CUDA context, allocations outside Runtime, and reservation effects, and can miss short peaks. Use the board reading when estimating card capacity and the allocation breakdown when deciding what can be reduced.

| Mesh, configuration and observation | Runtime CUDA, GiB | Sampled board peak, GiB |
|---|---:|---:|
| AFF8-01 direct GG P1, archived startup | 17.64 | — |
| AFF8-02 P2/Q3 matched steady update, before → published routing | 38.65 → 39.19 | — |

1. **Face coupling storage.** One raw B block per face serves both orientations; the reverse incidence uses its transpose. Each cell retains its local inverse. Raw B and the full inverse have independent storage precision. FP32 storage halves the payload of each selected matrix relative to FP64. Coefficients and sweep arithmetic can remain FP64.

2. **Provider accounting.** On the published P2 steady run AmgX requested 4.70 GiB live, with a 4.91 GiB requested peak. Its finest matrix borrows 7.46 GiB from Runtime; counting it a second time would inflate any memory budget. Coarse levels, smoother inverses and work vectors still cost memory. CUDA CTA face segments and packages added 583 MB to the published Runtime device total while accelerating the flux.
3. **Capacity planning.** The measured Runtime device totals correspond to 4.84 GiB per million volume cells for direct P1 on AFF8-01 and 8.12 for the published P2/Q3 case on AFF8-02. The P2 observation was taken after the first correction of the eight-update run. Runtime excludes the provider-private storage above. Neither case has an archived board peak in this selection.

Choose a snapshot and memory placement, then select a rectangle to inspect its allocations. Both snapshots were taken after the first completed correction.

<iframe id="acm-allocation-tree" title="Interactive SUBOFF GPU allocation comparison" sandbox="allow-scripts" style="display:block;width:100%;height:min(78vh,850px);min-height:440px;border:1px solid #999;border-radius:6px" srcdoc="<p>Loading the allocation explorer…</p>"></iframe>
<script>
(async () => {
  const frame = document.getElementById("acm-allocation-tree");
  try {
    const response = await fetch("https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/snapshots/allocation.html", {credentials: "omit", referrerPolicy: "no-referrer"});
    if (!response.ok) throw new Error(String(response.status));
    frame.srcdoc = await response.text();
  } catch {
    frame.srcdoc = "<p>The explorer could not be loaded. Download the standalone HTML using the link below.</p>";
  }
})();
</script>

[Download standalone allocation explorer](https://raw.githubusercontent.com/harryzhou2000/resources-0/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/snapshots/allocation.html) · [Direct P1 snapshot](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/snapshots/aff8-01-direct-p1-S0.txt) · [AmgX accounting by level](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/snapshots/after-memory-626.json)

## Resources and interpretation

The [resources directory](https://github.com/harryzhou2000/resources-0/tree/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff) contains ordinary JSON configurations and snapshot text, comparison CSVs, plots, renders, short histories and scripts. [File checksums](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/SHA256SUMS) identify the archived bytes. The timing summaries use the full available histories. For the digitized experimental series, the copied files match the provider's MD5 values, 6cedc3015431a4b05f8cd7eb8e1e7270 for pressure and 14336d0e4fa8b4c25418b598b33288b4 for friction.

The strongest physical evidence is the measured axial pressure distribution, which resolves specific regions of agreement and discrepancy. The strongest performance evidence is the controlled before/after A100 replay. For turbulence, the longer bounded P2 continuation and the systematically low wall friction answer different questions: the overlay made a useful high-order field obtainable, while the data still leave the wall-shear prediction and final steady convergence open.

## References and the evidence drawn from each

1. **SUBOFF wind-tunnel measurements.** T. T. Huang, H.-L. Liu, N. C. Groves, T. J. Forlini, J. N. Blanton and S. Gowing (1994), “Measurements of Flows over an Axisymmetric Body with Various Appendages in a Wind Tunnel: The DARPA SUBOFF Experimental Program,” in *Nineteenth Symposium on Naval Hydrodynamics*, Seoul, August 1992, National Academy Press, Washington, DC, pp. 321–346. The pressure comparison in Section C uses the fully appended upper-meridian series in **Fig. 9, p. 333**, with tap positions from Table 1. The friction comparison uses the corresponding series in **Fig. 13, p. 334**. The pressure figure uses the measured pressure convention. The station table also discusses tunnel corrections, so a comparison using its corrected pressure column would answer a different question. [Proceedings bibliographic record](https://trid.trb.org/view/449663)
2. **Numerical transcription of the experiment.** simvia (2026), *DARPA SUBOFF AFF-8 Submarine: RANS Resistance and Actuator-Disk Self-Propulsion Simulations with code_saturne 9.1*, version 1.0, Zenodo, 10 September 2026, DOI 10.5281/zenodo.22692726. The experimental symbols in Section C come from this deposit’s transcription of Huang et al. Its pressure file documents symbol detection on a 600-dpi scan and a visual check against the figure. Its friction file documents manual point selection. The stated experimental uncertainties, ±0.015 in pressure coefficient and ±0.0002 in skin-friction coefficient, describe the measurements. Digitization and Cauchy’s finite face-sampling window introduce additional differences for which the archive gives no independent uncertainty estimate. [Dataset](https://zenodo.org/records/22692726) · [Archived pressure table](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/reference/cp_hull_aff8_primary_fig9.csv) · [Archived friction table](https://github.com/harryzhou2000/resources-0/blob/e2c7fc354e816acf342181e20dc803f9f486a915/2026/acm-suboff/reference/cf_hull_aff8_primary_fig13.csv)
3. **Artificial compressibility.** A. J. Chorin (1967), “A Numerical Method for Solving Incompressible Viscous Flow Problems,” *Journal of Computational Physics* **2**(1), 12–26, DOI 10.1016/0021-9991(67)90037-X. Chorin introduces an artificial pressure evolution to approach a divergence-free steady velocity field. Section A follows that distinction between pseudo-time marching and the physical continuity constraint. The particular velocity–pressure block, equation ordering and BDF/Runge–Kutta implementation described here come from the Kirabo GPUACM implementation and the Cauchy integration record. The vortex errors were measured with Cauchy. [Original article](https://doi.org/10.1016/0021-9991(67)90037-X) · [Kirabo reference source at the reviewed revision](https://github.com/Kirabo167/DNDSR-Kirabo/tree/13ccfe58f85c53b9840269b8e52412b7b6fbd885) 
4. **SST closure and variant nomenclature.** F. R. Menter, M. Kuntz and R. Langtry (2003), “Ten Years of Industrial Experience with the SST Turbulence Model,” in K. Hanjalić, Y. Nagano and M. Tummers, eds., *Turbulence, Heat and Mass Transfer 4*, Begell House, pp. 625–632. This is the reference for the 2003 SST formulation. The Turbulence Modeling Resource documents how strain or vorticity enters the eddy-viscosity limiter and how the momentum stress is treated in the named variants. Those distinctions matter here: the SUBOFF runs use Cauchy’s SST-2003m implementation, while the published plate comparison curve is labeled SST-Vm. [TMR model equations and variant definitions](https://tmbwg.github.io/turbmodels/sst.html) 
5. **SA closure.** P. R. Spalart and S. R. Allmaras (1992), “A One-Equation Turbulence Model for Aerodynamic Flows,” *30th Aerospace Sciences Meeting and Exhibit*, AIAA Paper 92-0439, DOI 10.2514/6.1992-439. This paper defines the model family used for the companion SA flat-plate comparison in Section B. The plotted reference profile itself comes from the CFL3D solution listed next. [Original conference paper](https://doi.org/10.2514/6.1992-439)
6. **Flat-plate numerical reference.** Turbulence Modeling Resource, *2DZP: 2D Zero Pressure Gradient Flat Plate Verification Case*, SA and SST-Vm expected-results datasets. The prescribed problem uses Mach 0.2 and Reynolds number five million per unit reference length. The archived comparison uses the finest 545 × 385 CFL3D curves for wall friction and streamwise velocity. The CFL3D velocity station is at \(x/L=0.97008\) and the nearest saved Cauchy station is at \(x/L=0.960137\). This is a code-to-code check with a small station offset. The SUBOFF comparison in Section C instead uses wind-tunnel observations. [Case definition](https://tmbwg.github.io/turbmodels/flatplate.html) · [SA curves](https://tmbwg.github.io/turbmodels/flatplate_sa.html) · [SST-Vm curves](https://tmbwg.github.io/turbmodels/flatplate_sst.html)
