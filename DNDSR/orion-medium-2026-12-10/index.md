---
title: "Orion forebody heating and Cauchy performance on the Medium mesh"
slug: orion-medium-2026-12-10
date: 2026-12-11T00:00:00+08:00
type: post
draft: false
description: "Forebody heating and solver performance on the Medium Orion mesh, with forty cases compared against the CUBRC Run 2 measurements."
categories: ["DNDSR"]
tags: ["Orion", "CFD", "Cauchy", "LVR", "WMLES"]
math: true
image: "https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/mf1-oil.webp"
---

**Overview** · [Performance](../orion-medium-2026-12-10-performance/) · [Transient cases](../orion-medium-2026-12-10-transient/) · [Steady cases](../orion-medium-2026-12-10-steady/) · [Evidence and data](../orion-medium-2026-12-10-evidence/)

**26 November–10 December 2026 · Redraw4-F2 · CUBRC Run 2**

On 11 December the atlas was extended with M7 and M8 at physical step 2,000 and M-ST3-HLL at steady correction 10,000. The transient frames share the same physical time. The HLL steady frame reached its iteration cap. [Transient comparison](../orion-medium-2026-12-10-transient/#m7-and-m8-at-matched-step-2000) · [Steady HLL comparison](../orion-medium-2026-12-10-steady/#m-st3-hll-at-the-10000-correction-cap)

The most informative forebody result is a matched comparison at \(t=50\). M5 with standard SA-IDDES and M5-WMLES with the wall-modeled branch predict almost the same heat flux at the four interior gauges. Their mean absolute errors are **25.5 and 25.6 kW/m²**. Changing the main flux to Roe M9 in M5-WMLES-RM9 raises that error to **32.4 kW/m²**. M5 nevertheless has a corrugated bow-shock pressure profile. Agreement at four wall gauges and smoothness of the captured shock measure different aspects of the solution.

The two largest timed GPU changes occurred in different parts of a nonlinear update. Earlier staging and positivity work saved **7.6% of P1 and 21.8% of P2/Q3 update time** on the small Orion benchmark. The later face-residual, Jacobian and multigrid changes saved **18.5% and 12.5%** against their own newer baseline. A controlled 64-core CPU test gave **0.5% and 1.2%** less time per update from staged matrix-free limiting. The direct Medium-mesh GPU scale check measured **8.25% less time per P1 update** with identical accepted means.

| Read next | Contents |
|---|---|
| [Kernel performance](../orion-medium-2026-12-10-performance/) | GPU and CPU paired timings, accepted-field differences, full-update timelines and measured production rates |
| [Transient case atlas](../orion-medium-2026-12-10-transient/) | One selected frame per named M transient and the full-domain MF1 control. Each entry includes a symmetry cut, two \(Q^*=10\) views, a forebody map and a meridian line against experiment |
| [Steady and wall-model atlas](../orion-medium-2026-12-10-steady/) | Precursor states, half/full startup controls, M-ST and KO runs, and the wall-column comparisons at 2,000 corrections |
| [Case and figure provenance](../orion-medium-2026-12-10-evidence/data/cases.csv) | Frame, restart family, field source, configuration fingerprint where available and figure directory. [Gauge values](../orion-medium-2026-12-10-evidence/data/gauges.csv) · [Figure checksums](../orion-medium-2026-12-10-evidence/data/assets.csv) |

## Which comparisons answer which question?

| Question | Comparison | Observation |
|---|---|---|
| Does stronger main-flux dissipation restore P2 heating? | M2 and M4, same seed and \(t=100\) | Full upwinding raises all four gauge values. Mean error falls from 165.5 to 146.8 kW/m². Both still underpredict all four. |
| Can a half-domain model explain the meridian strip? | M1-SYMLIM, M2-SYMLIM and MF1 | The strip survives both a mirrored limiter stencil and removing the symmetry boundary. The full-domain oil flow resolves a split attachment at \(t=20\). |
| Does a different transported turbulence model recover the forebody heating? | SST-IDDES, SST-RANS, increased freestream turbulence and molecular NS, 2,000 corrections | The first three give forebody area means of 144.62–144.63 kW/m². Molecular NS gives 142.49. SA-IDDES gives 273.40, or 270.55 with Catris–Aupoix. These are developing steady iterates. |
| Does moving the wall model from P1 to P2 improve the load? | M7-NS-FU and M8-NS-FU, same five-equation start and \(t=5\) | The four-gauge mean error falls from 114.5 to 82.8 kW/m². Both predict only about 85 at the 251 kW/m² windward gauge. The P2 surface develops a larger peak and localized cold regions. |

## Geometry, scales and numerical choices

The Medium mesh has **7,028,611 cells and 4,842,025 nodes** on the simulated half of the rod-free capsule. The full-domain control MF welds this mesh across the former symmetry plane to give **14,057,222 cells**. In MF there is a fluid cell on each side of each of the 91,652 former symmetry faces. In M the plane is a slip boundary. The source experiment had a support sting.

Freestream conditions are Mach 6.41, \(28^\circ\) incidence and \(Re_D\simeq1.077\times10^7\). The capsule diameter is 0.254 m, or 10 in solver coordinates. The wall is isothermal at 295.56 K. The perfect gas has \(\gamma=1.4\), Sutherland viscosity and molecular and turbulent Prandtl numbers of 0.72 and 0.90. The two SA hybrid branches use the Spalart–Allmaras working variable, DES scale 0.65, rotation correction, QCR and disabled \(f_{t2}\). The NS wall-column runs transport only the five compressible mean-flow variables. [Run 2 experiment](https://doi.org/10.2514/6.2010-1250)

**P1** uses directly reconstructed Green–Gauss gradients with characteristic WBAP, Barth limiting and positivity protection. **P2/Q3** uses degree-two variational reconstruction with order-three quadrature, two Jacobi sweeps, and an LVR penalty that attracts the polynomial to the limited P1 target where its shock or contact detector activates. The reference v3 shock and contact caps are both 1, with expansion detection. The SA component uses the shared P1 gradient overlay, cell-centered turbulent viscosity and mean SA convection. The usual derivative weights are HQM_OPT with geometric bias 1 and power 0.5. W1 changes the P2 derivative weights to \((1,1/2,1/12)\).

The transients normally use ESDIRK3, \(\Delta t=0.01\) in solver units, a maximum of 30 corrections per implicit stage, a density tolerance of \(10^{-3}\) against the running step maximum, and two rank-local AMG V-cycles. All times in the atlas are **solver time**. The original M1 pseudo-CFL schedule started at 2 and rose toward 5, and was subsequently steered. Individual snapshots are instantaneous. A steady correction number counts artificial-time updates and carries no physical duration.

**The starting fields matter.** M1 through M5 and their half-domain variants share the same five flow means and monotonically suppressed SA field from steady WMLES correction 3,209. Suppression leaves \(\tilde\nu\le10\) intact, preserves the ordering above 10, and reduces the peak from 548.606 to 137.151. The median remains 1.83732. MF1 reflects that same seed into the full domain. The full-LLF startup pair begins from uniform freestream, independently of the mirrored checkpoint. M7 and M8 both start from molecular NS correction 2,000 of ST3-LAM. [Per-case restarts and configurations](../orion-medium-2026-12-10-evidence/data/cases.csv)

The main numerical flux, its dissipation strength and the shock-local flux are independent choices. For face pressure ratio \(r=p_{\max}/p_{\min}\) across the union of neighboring cell pressure stencils, let \(s=\mathrm{clip}[(r-1.05)/0.95,0,1]\) and \(w=s^2(3-2s)\). The flow flux becomes \((1-w)F_{\rm main}+wF_{\rm shock}\). LLF is local Lax–Friedrichs (Rusanov), and HLLE is the Einfeldt wave-speed variant. Full upwind uses the main solver’s full dissipation. DES scaling reduces the main flux’s dissipative departure from its centered value toward 0.1 in detached regions, with the shielding returning it toward one in attached flow. Revisions with pressure recovery also return that coefficient toward one as \(w\) rises. The independent shock blend is applied afterwards. These controls act on the five flow components.

## What changed at the symmetry meridian?

**The boundary treatment changed the P2 heating locally.** At eleven matched M2 frames from \(t=5\) through 55, using only the value term in reconstruction equations on physical boundaries reduced the average four-gauge error from 156.03 to 78.52 kW/m². The area-mean heating rose by 46.18 kW/m² in \(|z|/D\lt{}0.01\) while the whole forebody changed by −0.09 kW/m². The executable also included newer WBAP and AMG arithmetic. At \(t=55\), the value-only M2 averages near gauge 2 were 95, 142 and 175 kW/m² in successive bands extending to \(0.01D\), \(0.025D\) and \(0.05D\) from the plane. The corresponding pressures were 211.8, 212.1 and 212.4 kPa. A sharp thermal change can coexist with a smooth pressure field.

![Original, value-only and W1 M2 heat flux on identical scales at step 5500](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/value-only.webp)

Mirroring the WBAP donor gradient at the slip boundary also leaves a substantial deficit. At \(t=50\), M2-SYMLIM has 199.2 kW/m² averaged in the central strip and 241.4 kW/m² in the adjacent band. The mesh-plane audit found a maximum nodal offset of \(1.59\times10^{-16}D\) and a maximum face-normal error of \(7.21\times10^{-12}\) degrees. The three audited M2 variants had at most \(2.38\times10^{-11}\) kW/m² absolute energy flux through the symmetry patch. The heat map samples the physical forebody wall.

**Removing the symmetry boundary leaves a cold band near gauge 2.** At \(t=20\) the full-domain MF1 predicts 131.2 kW/m² in its central band versus 145.3 kW/m² alongside it. The first-cell temperature excess above the wall is 3.26 versus 3.60 K. Surface shear and first-cell tangential velocity independently place two attachment sources near \((y/D,z/D)=(-0.371,\pm0.030)\), with a saddle near the center. The mirrored seed already had a source pair. The full-domain run establishes persistence with an interior meridian. The roles of initial flow and face layout in creating the pair remain open.

![MF1 at step 2000, surface oil flow and resolved source pair](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/mf1-oil.webp)

**Uniform startup and a common restart distinguish flux effects from closure effects.** At full-LLF startup correction 6,000 the full-domain oil field has one attachment almost exactly on the meridian, and the half-domain estimate also lies on its edge. Neither exhibits a resolved source–saddle pair there. The central meridian is hotter than its flank on the positive-\(y\) forebody in both cases, but the near-stagnation contrast is −17.3% on M and +15.2% on MF. Oil lines follow the projected wall traction. A source or saddle is a zero of that interpolated two-dimensional vector field.

![Full-LLF half- and full-domain meridian flux and oil flow at correction 6000](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/llf-oil.webp)

From the same half-domain LLF correction-8,000 checkpoint, ST1 and ST3 isolate the flux choice under regular SA-IDDES. ST2 and ST3 isolate full SA versus IDDES under Roe M9 plus the pressure-triggered LLF switch. After 6,000 further corrections the near-stagnation meridian-to-flank contrasts are **−8.72%, +4.01% and +3.58%** for ST1, ST2 and ST3. Only the two Roe cases show the distinct off-edge source near \(z/D=0.041\) and neighboring saddle. A separate direct-P1 test changing the boundary Jacobian moved the source from \(z/D=0.03584\) to 0.03561. These results give the flux a larger influence than either tested closure or the Jacobian choice for this seed and observation window.

![ST1, ST2 and ST3 meridian lines and attachment topology at equal correction](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/stagnation-flux.webp)

A colored stripe and a meridian deficit can refer to different face rows. Here **meridian contrast** means \(100(q_{\rm meridian}/q_{\rm flank}-1)\), with the immediate flank at \(0.01\le|z|/D\lt{}0.025\). At \(y/D=0.2\) the first meridian face in ST3-1 is hotter than this immediate flank. The visible trough lies at \(0.0144\lt{}z/D\lt{}0.0182\), where it is **26.5% cooler** than the more distant \(z/D=0.06\) reference at correction 8,000. The same cross-cut on its IDDES seed gives a 13.1% trough. A four-gauge average can hide either structure.

![ST3-1 transverse heat-flux cut through the off-meridian trough](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/lateral-cut.webp)

## Shock shape and the M5 heat result

On the lower M5 cut at \(y/D=-0.25\), three successive cells at step 5,000 have \(p/p_\infty=10.59,5.32,46.36\). Every face of all three cells has \(w=1\). At step 1,500 the same cut gave 11.24, 5.84, 46.63. A reconstruction of the switch from the saved means found 231,698 fully switched faces out of 18,486,649, and 1,527,788 above 0.1. The reversal lies within the fully HLLE-treated shock layer. It persists across these two times. Establishing temporal growth would require a time history that follows the local shock surface. Value-only M2 with local LLF has a broader and less nonmonotone transition at this location. The cases also differ in SA shielding.

![M5 at step 5000, reconstructed pressure-switch distribution on the symmetry plane](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/shock.webp)

## What a wall-local model changes

The second line of inquiry uses compressible Navier–Stokes in the volume and supplies wall shear and wall heat flux from a short wall-normal column. The steady molecular control ST3-LAM provides the five-field restart. In the semi-local equilibrium model, the wall-normal distance \(n\) enters the damping through \(y^*=n\sqrt{\rho|\tau_w|}/\mu\). The column solves the momentum and total-energy balances, including viscous work, to match a sampled outer state. Orion’s implementation searches a region-bounded ray. Fixed-zero Fu selects the lowest physical station in the preferred \(30\le y^*\le120\) band, or the closest out-of-band station if necessary. Sparse-5 samples up to five stations in each regional ray. The matching rule is specific to this study. [Fu, Bose and Moin, equilibrium formulation](https://arxiv.org/html/2009.02411#S2.SS2)

The mixed closure blends equilibrium wall flux, a forced non-equilibrium column, and a molecular first-cell estimate. The instantaneous weight \(\eta\) responds to momentum or energy forcing and the turn of the tangential velocity. Confidence in a forced solution falls when two source profiles disagree. The remaining weight returns to the molecular solution. The laminar weight \(\lambda\) was zero in the steady comparisons. With both \(\eta=\lambda=0\) the production path attempts only the preferred equilibrium station and uses first-cell molecular flux if it cannot find a physical match. The mixed and fixed-zero production paths have no cumulative pressure screen. The pressure sensor for the inviscid shock flux is independent.

On the frozen seed, one- and eight-rank donor reductions agree on all 61,732 wall faces. In the fixed-zero replay, 58,456 faces select a station and 3,276 use the fallback, including only four forebody faces. In the live 2,000-correction comparison the dense and Sparse-5 mixed forebody area means are 418.37 and 418.31 kW/m². The windward gauge changes from 211.70 to 225.06 kW/m². Fixed-zero Sparse-5 gives 87.78 kW/m² there. The other three gauges of both mixed runs are high. Dense and sparse mixed reach the cap with density residuals of 18.97 and 17.86, respectively. Their close agreement measures sampling sensitivity at this iterate.

![Mixed dense and sparse meridian profiles against experiment](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/mixed.webp)

**M8’s low-heating bands are associated with slower, cooler gas at the matching station.** At step 500 M7 and M8 have mean forebody heating of 385.84 and 372.37 kW/m², but peaks of 605.15 and 957.44 kW/m². In the downstream forebody window, 1,703 faces with \(q_{M8}\lt{}0.7q_{M7}\) occupy 33.2% of the sampled area. Every one selects the same donor in M7 and M8. Median M8 first-cell speed and skin friction fall about 37%, donor speed falls 27%, and donor temperature falls 57 K. Donor pressure falls only 0.34%. No sampled surface-flow reversal occurs in this subset. The thinning and patchiness are visible in the near-wall fields.

![M7 and M8 downstream forebody flow and wall-model matching samples](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/downstream.webp)

Replaying the fixed-zero closure reproduces both saved wall-heat fields to within \(7\times10^{-13}\) kW/m². In the cold subset, individually substituting M7 donor speed, temperature or pressure into the M8 solve raises the median predicted heat by 114, 55 or 0.53 kW/m², respectively. These substitutions identify the immediate dependence of the flux on its inputs. They leave open how the P2 near-wall flow first evolved into this state. Both calculations give about 85 kW/m² at the windward gauge versus 251 measured.

![Wall-normal transect through the M8 downstream forebody at the matched step](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/findings/wall-normal.webp)

## Reading the case figures

Each atlas entry uses a single frame across its panels. Coordinates on the symmetry cut are \(x/D,y/D\) in a common crop. Mach, pressure and temperature use cell-centered values. The MF cut samples just inside one side of the internal plane. For transients, \(Q^*=QD^2/U_\infty^2\), where \(Q=(\|\Omega\|^2-\|S\|^2)/2\) and \(\Omega,S\) are the antisymmetric and symmetric parts of the velocity gradient. Q is evaluated from cell velocity on the three-dimensional mesh. Q alone is averaged to points for contour extraction. Color is parent-cell speed. Both the oblique and top views show the physical domain as simulated.

The front heat map uses upstream projection and positive flux into the wall, usually with a common 0–1,000 kW/m² scale. The underlying data are signed and the gauge lines retain their full range. The numerical line takes the saved face flux on each real forebody wall face incident on a meridian edge. Experimental markers are CUBRC Run 2. Four fall within the sampled forebody patch. The two outer gauges are marked separately and left unpaired. MF has two real wall-face traces, plotted separately. Only the historical seed WMLES checkpoint requires a first-cell gradient estimate, labeled in its entry. Flow and heat fields are instantaneous, so cross-case rankings require a matched time, restart and physical observable.

The archived experiment gives the six gauge coordinates in meters and heat flux in W/m². The plots convert heat to kW/m². The measurement package supplies no uncertainty bars, so the quoted errors are descriptive absolute discrepancies. [Experimental readings](../orion-medium-2026-12-10-evidence/data/Heat_Forebody.dat) · [Verification and provenance](../orion-medium-2026-12-10-evidence/)
