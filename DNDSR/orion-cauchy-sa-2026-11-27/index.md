---
title: "Orion with Cauchy: SA wake structure, surface heating and the cost of high-order reconstruction"
slug: orion-cauchy-sa-2026-11-27
date: 2026-11-27T00:00:00+08:00
type: post
draft: false
description: "Nine Cauchy SA transient setups on two Orion meshes, with Run 2 surface gauges, per-update timings, credit estimates and interactive memory breakdowns."
categories: ["DNDSR"]
tags: ["CFD", "Orion", "Cauchy", "Spalart–Allmaras", "IDDES", "WMLES", "LVR"]
image: "https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/cover.png"
math: true
---

The practical question for this campaign was whether Cauchy could sustain high-order, Spalart–Allmaras-based flow over the Orion capsule, resolve a useful wake and recover the measured wall heating at an affordable cost. Two big-mesh CPU pilots reached their 500-step cap. Four small-mesh GPU runs produced comparable wake and surface views. Alongside them, three small-mesh CPU controls supplied timing data and accepted-step histories. The measurements below are the November 27 snapshot of the campaign.

Surface sampling changed what we could conclude. On the small mesh, a narrow band of wall-face centers missed a windward heat gauge altogether. Following the physical forebody edges recovered that gauge in all four cases. For one P2/Q3 snapshot its first-cell heating estimate was 1,164 kW/m² at a site where the tunnel measured 251 kW/m². Meanwhile, the two big-mesh cases agreed to within 0.05 kW in integrated forebody heat flow, even though their measured cost per 1,000 nonlinear updates differed by a factor of 2.7. The distinction between an exported wall flux and a flux estimated from a checkpoint matters throughout.

This follows the [November 13 Orion transient study](../orion-transient-results-2026-11-13/). Here **SA** denotes the Spalart–Allmaras turbulence model, **IDDES** its improved delayed detached-eddy simulation treatment, and **WMLES** the wall-modelled LES branch used in the small-mesh cases. The small and big meshes are both physical half-domains. All surface heat-flow totals below cover that simulated half.

## Common setup

Redraw5-M1 has 3,350,561 volume cells and Redraw4-F-add has 16,597,994. Both are physical half-domains for the capsule without a support sting. The freestream is Mach 6.41 at 28° angle of attack, with \(Re_D\simeq1.077\times10^7\). The forebody and afterbody are isothermal at 295.56 K. The calorically perfect gas has \(\gamma=1.4\), Sutherland viscosity, and molecular and turbulent Prandtl numbers 0.72 and 0.90. The coordinate scale is 0.001 and the capsule diameter is \(D=10\) in solver coordinates.

The Cauchy transients use corrected SA-R (version 0), QCR and rotation correction, \(f_{t2}\) off, and hybrid scale \(C_{\mathrm{DES}}=0.65\). They use the isothermal inviscid mirror and cell-centered turbulent viscosity. Variational cases use HQM_OPT derivative weights, geometric weight power 0.5 and bias 1, the physical boundary trace, LVR v3 with shock and contact caps of 1 and expansion detection, and an SA P1 overlay with cell-mean SA face values. LVR and the overlay share their P1 limiter.

The small-mesh WMLES baseline uses AUSMPW+, DES-adaptive dissipation with lower coefficient 0.1, followed by pressure-stencil LLF blending over pressure ratios 1.05–2. The table gives each run's rotation, dissipation and SA branch, including the full-upwind Roe big-mesh pilots and the constant-dissipation CS control.

In the case names, P1 uses a direct Green–Gauss gradient. P2 and P3 refer to the degree of the variational reconstruction polynomial, and Q3 and Q5 identify its quadrature order. LVR is limited variational reconstruction. On detected cells it penalizes departure from a limited P1 reference during the reconstruction solve. Where the gate reaches one, the penalized reconstruction approaches that limited P1 target. The P1 overlay applies the shared gradient limiter to the SA transport variable.

## Starting checkpoints

### Small mesh

| Leg | Starting state | Setup and output |
|---|---|---|
| Cauchy P1 SA-RANS startup | Uniform freestream | BDF1 steady, Green–Gauss P1 with Barth, non-rotated Roe M2 and two AmgX V-cycles. Pseudo-CFL holds at 0.1 through correction 100 and rises to 2 by correction 5,000. The cap produced the accepted six-mean M2 checkpoint. |
| Cauchy P1 SA-RANS continuation | Accepted M2 checkpoint after 5,000 corrections | WBAP–Barth, velocity-jump rotated Roe M9/M2, full upwinding with pressure LLF blending, and two AmgX V-cycles. Pseudo-CFL starts at 0.1 and ramps toward 2 after correction 101. Relative density target \(10^{-5}\), cap 10,000. The run stopped after correction 4,014 and retained the trial means at correction 4,000. |
| Steady Cauchy P1 SA-WMLES | RANS correction-4,000 means promoted to step zero | Same P1 and rotated Roe M9/M2 flux, full upwinding and LLF blend. BDF1, two AmgX cycles, pseudo-CFL ramp from 0.1 toward 2. A graceful stop saved correction 2,527. |
| Steady Cauchy P1 SA-WMLES resume | Exact correction-2,527 state | Constant pseudo-CFL 2 and the same flux, limiter and linear solver. It reached correction 5,000 and wrote an accepted checkpoint at the cap. Its relative density residual was 0.878 against a target of \(10^{-3}\). |
| Cauchy P2/Q3 WMLES transient seed | RANS correction-4,000 means with WMLES metadata | Rotated AUSMPW+/Roe M2, DES-adaptive coefficient 0.1, LLF blend, two VR sweeps, two AmgX V-cycles and ESDIRK3 at \(\Delta t=0.01\). It produced the shared transient step-500 checkpoint at \(t=5\). |

The accepted steady WMLES correction-5,000 field produced two step-zero transient inputs. The direct import carries all six cell averages into the transient solve. The suppressed import carries over the five flow averages everywhere and preserves the SA field inside \(0.05D\). The fraction removed from the SA departure from freestream \(\tilde{\nu}_\infty=1.3\) rises linearly from zero at \(0.05D\) to one-half at \(0.15D\), then stays at one-half.

### Big mesh

| Leg | Starting state | Setup and output |
|---|---|---|
| Euler O2 SA-RANS startup, 5384100 | Uniform freestream | Green–Gauss O2 with WBAP everywhere, order-one VR and integration controls, non-rotated Roe M2, steady BDF2 and SGS2/ILU(2). Pseudo-CFL holds at 0.1 through correction 100 and rises to 2 near 5,000. The density L1 target is \(10^{-5}\) and both minimum and cap are 10,000 corrections. |
| Euler O2 SA-RANS continuation, 5385390 | First leg's final accepted steady checkpoint | Non-rotated AUSMPW+ with the same steady discretization and a restarted CFL ramp. The final accepted RANS checkpoint follows another 10,000 corrections. |
| Euler O2 SA-IDDES precursor, 5388148 | Second leg's final steady RANS checkpoint | Non-rotated AUSMPW+, O2 WBAP, regular SA-IDDES at scale 0.65, ESDIRK3 at \(\Delta t=0.01\), pseudo-CFL 0.5–5 over 25 inner updates, 500 inner corrections maximum and relative density target \(10^{-3}\). It supplied the accepted step-10,000 checkpoint at \(t=100\). |

Both completed big-mesh Cauchy pilots started at Cauchy step zero by importing the **Euler IDDES step-10,000 means**. The conversion preserved all six fields by original cell ID.

## Transient case differences

Case IDs beginning with S use the small mesh (Redraw5-M1). IDs beginning with B use the big mesh (Redraw4-F-add). The [saved fields](#saved-fields-at-q10) identify the case and accepted step shown in each figure.

All rows use ESDIRK3 and relative density L1 tolerance \(10^{-3}\). The residual scope is where Cauchy resets the running maximum in the relative residual denominator. The linear solver count gives the fixed V-cycles per nonlinear correction. The big CPU pilots cap at 40 inner corrections with pseudo-CFL 0.5–5 over 25 increments. The small-mesh transients cap at 30 with pseudo-CFL 2–5 over ten corrections.

| Run and configuration | Starting checkpoint | Reconstruction and P1 limiter | Flux, dissipation and LLF | SA branch | \(\Delta t\) / residual scope / linear solver | Hardware | s/update · credits/1,000 updates |
|---|---|---|---|---|---|---|---:|
| <a id="case-s1"></a>**S1** · Local P1 | Direct steady WMLES correction 5,000, step zero | GG P1/Q1, WBAP–Barth | Non-rotated AUSMPW+, DES 0.1, LLF on | WMLES | 0.01 / step / 2 AmgX | 1 A100 | **0.493** · 1.34 |
| <a id="case-s2"></a>**S2** · Local P2/Q3 | Shared P2/Q3 transient step 500 at \(t=5\) | P2/Q3, 3 VR sweeps, WBAP–Barth | Rotated AUSMPW+/Roe M2, DES 0.1, LLF on | WMLES | 0.005 / stage / 4 AmgX | 1 A100 | **1.367** · 3.72 |
| <a id="case-s3"></a>**S3** · N32 1709106 | Same P2/Q3 transient step 500 at \(t=5\) | P3/Q5, 2 VR sweeps, WBAP–Barth | Rotated AUSMPW+/Roe M2, DES 0.1, LLF on | WMLES | 0.005 / stage / 4 AmgX | 4 A100 | **0.728** · 5.50 |
| <a id="case-s4"></a>**S4** · N32 1712041 | Suppressed steady WMLES correction 5,000, step zero | P2/Q3, 2 VR sweeps, WBAP–Barth | Non-rotated AUSMPW+, DES 0.1, LLF on | WMLES | 0.01 / step / 2 AmgX | 4 A100 | **0.322** · 2.43 |
| <a id="case-s5"></a>**S5** · CS constant control | Same suppressed step-zero import as N32 1712041 | P2/Q3, 2 VR sweeps, WBAP–Barth | Non-rotated AUSMPW+, **constant 0.1**, LLF on | WMLES | 0.01 / step / 2 CPU AMG | 128 CPU ranks | **1.749** · 2.80 |
| <a id="case-s6"></a>**S6** · A8-BL 5780376 | Shared P2/Q3 transient step 500 at \(t=5\) (also S2 and S3) | P3/Q5, 2 VR sweeps, WBAP–Barth | Rotated AUSMPW+/Roe M2, DES 0.1, LLF on | **Regular IDDES** | 0.005 / **step** / 4 CPU AMG | 256 CPU ranks | **3.044** · 9.74 |
| <a id="case-s7"></a>**S7** · BSSCA 12547174 | Same suppressed step-zero import as S4 and S5 | P2/Q3, 2 VR sweeps, WBAP–Barth | Non-rotated AUSMPW+, **full upwind**, LLF on | WMLES | 0.01 / step / 2 CPU AMG | 256 CPU ranks | **1.902** · 5.41 |
| <a id="case-b1"></a>**B1** · A8-BL 5736746 | Big-mesh Euler IDDES step 10,000 imported as Cauchy step zero | P3/Q3, 2 VR sweeps, Barth | Rotated Roe M9/M2, full upwind, LLF off | Regular IDDES | 0.01 / stage / 2 CPU AMG | 1,024 CPU ranks | **2.156** · 27.60 |
| <a id="case-b2"></a>**B2** · BSSCA 12536264 | Same big-mesh Euler IDDES import | P3/Q5, 2 VR sweeps, Barth | Rotated Roe M9/M2, full upwind, LLF off | Regular IDDES | 0.01 / stage / 2 CPU AMG | 1,024 CPU ranks | **6.500** · 73.96 |

**S6 was the running regular-IDDES case at the November 27 inventory.** On November 27, Slurm reported job 5780376 running on one 256-rank `amd_9755-a8` node. The history used here covers 40 accepted steps after restart, 501–540 (\(t=5.20\)), and 1,013 measured updates. S3 shares its starting means, mesh, P3/Q5 reconstruction and flux. Its WMLES branch, stage-scoped tolerance and four-GPU AmgX solve also differ from S6. [Representative accepted states at steps 500, 501, 520 and 540](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S6-accepted-sample.csv)

**Timing method.** Each sample is the Cauchy Domain 0 CSV `iteration_wall` in seconds for a nonlinear correction. We use the accepted attempt of each completed physical step and omit each implicit stage’s terminal residual check, which performs no additional linear solve. On the local workstation the table gives the fastest complete step’s median, from step 652 for S1 (21 updates) and step 757 for S2 (34 updates). As a sustained-speed check, the fastest ten consecutive steps had medians of their step medians of 0.4935 s for S1 (645–654) and 1.3680 s for S2 (752–761). For the remote runs, including CS, the table uses the pooled median across all measured corrections in the recorded interval. Each case’s timing summary records the sample digest and accepted interval. [Sample sizes, intervals and medians](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/timing.json)

**Cost estimate.** Credits per 1,000 nonlinear updates equal the unrounded seconds per update × 1,000 × allocated cores or GPUs × credits per unit-hour / 3,600. Rates are 0.040 per CPU-core-hour on BSSCA, 0.045 on A8-BL and CS, 9.8 per local A100-hour and 6.8 per N32 A100 40 GB-hour. The estimate covers time inside nonlinear updates. Setup, output and work between updates add to the allocation charge.

**B3** · The N46 configuration for job 366198 retargets the same big-mesh Euler IDDES import to WMLES. It uses P3/Q3, two VR sweeps, four AmgX cycles, non-rotated AUSMPW+, DES 0.1, LLF blending, \(\Delta t=0.01\) and step scope. The job was pending at the timing check.

### Timing samples and estimated cost

The table below separates the two quantities combined in the case matrix. A nonlinear update is one inner correction in an implicit stage. Converting a rate here into the cost or runtime of a physical step also requires the number of corrections used by that step.

| Case | Accepted steps sampled | Nonlinear updates timed | Seconds/update | Billed resources | Credits per unit-hour | Credits/1,000 updates |
|---|---:|---:|---:|---|---:|---:|
| S1 | 1–2,679 | 63,568 | 0.493 | 1 GPU | 9.800 | 1.34 |
| S2 | 501–1,500 | 38,383 | 1.367 | 1 GPU | 9.800 | 3.72 |
| S3 | 501–2,392 | 93,581 | 0.728 | 4 GPUs | 6.800 | 5.50 |
| S4 | 1–2,054 | 93,436 | 0.322 | 4 GPUs | 6.800 | 2.43 |
| S5 | 1–404 | 14,961 | 1.749 | 128 CPU cores | 0.045 | 2.80 |
| S6 | 501–540 | 1,013 | 3.044 | 256 CPU cores | 0.045 | 9.74 |
| S7 | 1–328 | 10,926 | 1.902 | 256 CPU cores | 0.040 | 5.41 |
| B1 | 1–500 | 21,544 | 2.156 | 1,024 CPU cores | 0.045 | 27.60 |
| B2 | 1–500 | 21,600 | 6.500 | 1,024 CPU cores | 0.040 | 73.96 |

S4 was the fastest measured correction, at 0.322 s on four A100s. S1 had the lowest estimated correction cost, at 1.34 credits per 1,000 on one A100, using the simpler P1 reconstruction. For the big mesh, B1 and B2 used the same mean-state restart and the same rank count. They differed in quadrature, CPU platform and billing rate, so their cost difference cannot be assigned to quadrature alone.

## Cauchy flux modifications

### Dissipation control

Let \(F_n(U)\) be the physical normal convective flux of the five-component flow state. Let \(F_{\mathrm{up}}\) be the selected unmodified Riemann flux. With admissible reconstructed face states \(U_L,U_R\),

$$
\bar F=\tfrac12\left[F_n(U_L)+F_n(U_R)\right],\qquad
F_\alpha=\bar F+\alpha_f(F_{\mathrm{up}}-\bar F).
$$

AUSMPW+ and HLLC use this central-flux blend directly. For flux-difference solvers such as Roe it scales the dissipation term. Full upwinding uses \(\alpha_f=1\) and constant mode uses \(\alpha_f=\alpha_0\). The DES-adaptive mode uses

$$
\alpha_f=\alpha_0+(1-\alpha_0)\overline{s}_f,\qquad
\overline{s}_f=\begin{cases}(s_L+s_R)/2,&\text{interior face},\\s_L,&\text{physical boundary}.\end{cases}
$$

Here the subscript \(i\) indexes a cell. The cell-mean shield in the WMLES branch is \(s_i=f_B=\min\{1,2\exp[-9(0.25-d_i/h_i)^2]\}\), where \(d_i\) is wall distance and \(h_i\) is the cell length supplied to the model. Regular SA-IDDES uses \(s_i=\max\{f_B,\tanh[(8r_{dt})^3]\}\), where

$$
r_{dt}=\frac{\nu_{t,i}}{(0.41d_i)^2\max(\|\nabla\mathbf u_i\|_F,\epsilon)} .
$$

Here \(\nu_{t,i}\) is the cell eddy viscosity, \(\|\nabla\mathbf u_i\|_F\) is the Frobenius norm of the mean-velocity gradient and \(\epsilon\) keeps the denominator finite at zero velocity gradient. The WMLES branch uses the geometry term alone. The dissipation scale approaches 1 as the shield approaches 1 and \(\alpha_0\) as it approaches zero. Rotated fluxes use this coefficient in their directional flux calls before recombination.

### Pressure-stencil LLF blend

Each cell reduces the pressure minimum and maximum over its own mean and its face neighbors' means. The face uses the union of the two cell stencils, with the owner stencil at a physical boundary. With \(R_f=p_{\max,f}/p_{\min,f}\), the weight is

$$
x_f=\mathrm{clip}\!\left(\frac{R_f-1.05}{2-1.05},0,1\right),\qquad
w_f=x_f^2(3-2x_f).
$$

The weight is zero through 1.05, reaches one at 2, and has zero slope at both endpoints. After any rotated-flux recombination the final flow flux is

$$
F_f=(1-w_f)F_\alpha+w_fF_{\mathrm{LLF}},\qquad
F_{\mathrm{LLF}}=\bar F-\tfrac12\lambda_{\max}(U_R-U_L).
$$

Here \(U_L\) and \(U_R\) are the reconstructed conservative states, and \(\mathbf u_L\) and \(\mathbf u_R\) are their velocities. LLF uses the original normal \(\mathbf n\) and the same face states. With the stationary mesh, \(\lambda_{\max}=\max(|\mathbf u_L\cdot\mathbf n|+a_L,|\mathbf u_R\cdot\mathbf n|+a_R)\) and \(a\) is sound speed. The LLF blend is independent of the internal AUSMPW+ pressure-stencil minimum. Dissipation control and LLF blending apply to the five compressible flow equations. SA and species keep their original upwind scalar convection, and positivity fallback uses its separate flux.

<a id="saved-fields-at-q10"></a>

## Saved fields at \(Q^*=10\)

Each case has two symmetry-plane figures, two views of the vortex isosurface, a comparison at surface measurement sites and two views of wall heating, all at the indicated accepted step. The oblique and top views use the physical half-domain, with the top camera looking from \(+y\) toward \(-y\).

The velocity gradient uses saved cell averages. Vertex averaging supplies \(Q^*=QD^2/U_\infty^2\) for the plane and isosurface extraction, and the isosurface color uses parent-cell speed. The speed scale is \([0,1.05]U_\infty\), and the plane \(Q^*\) scale is \([-40,40]\).

The second symmetry-plane figure shows temperature \(T\) and the Spalart–Allmaras working variable \(\tilde{\nu}\) on the same crop. Each polygon takes the conservative means of its adjacent volume cell. With density \(\rho\), momentum \(\mathbf m\), total energy density \(\rho E\), heat-capacity ratio \(\gamma\) and specific gas constant \(R\), the temperature is \(T=(\gamma-1)(\rho E-|\mathbf m|^2/(2\rho))/(\rho R)\). Dividing the transported SA variable \(\rho\tilde{\nu}\) by \(\rho\) gives \(\tilde{\nu}\). All six figures use a linear 0–700 K temperature scale and a logarithmic 0.01–1,000 scale for \(\tilde{\nu}\) in solver units. Values beyond either scale take the endpoint color.

| Case and settings | Run | Saved step | Time | Figures |
|---|---|---:|---:|---|
| [S1](#case-s1) | Local P1 | 2,500 | 25.0 | [View figures](#fig-s1) |
| [S2](#case-s2) | Local P2/Q3 | 1,500 | 10.0 | [View figures](#fig-s2) |
| [S3](#case-s3) | N32 P3/Q5 · job 1709106 | 2,000 | 12.5 | [View figures](#fig-s3) |
| [S4](#case-s4) | N32 P2/Q3, suppressed start · job 1712041 | 2,000 | 20.0 | [View figures](#fig-s4) |
| [B1](#case-b1) | A8-BL P3/Q3 · job 5736746 | 500 | 5.0 | [View figures](#fig-b1) |
| [B2](#case-b2) | BSSCA P3/Q5 · job 12536264 | 500 | 5.0 | [View figures](#fig-b2) |

The November 27 refresh uses the latest accepted **field checkpoint** on each run host at the 11:20 CST inventory. S3 and S4 both saved step 2,000 but reached different physical times (\(t=12.5\) and \(t=20\)). All four small-mesh isosurface pairs share the same oblique and top-view framing.

| Case awaiting a field | Last accepted step visible in history at inventory | First scheduled new checkpoint |
|---|---:|---:|
| [S5 · CS, constant dissipation](#case-s5) | 422 | 500 |
| [S6 · A8-BL, regular IDDES](#case-s6) | 558 | 1,000 (continued from 500) |
| [S7 · BSSCA, full upwind](#case-s7) | 346 | 500 |

B3 (N46 job 366198) was still queued. Both completed big-mesh pilots end at the step-500 checkpoints shown below.

### Surface pressure and heat transfer against Run 2

The ten experimental heat-flux records contain six forebody and 33 afterbody heat-flux readings. For pressure, we digitized the experimental symbols in Figures 8 and 9 of Barnhardt, Candler and MacLean’s Run 2 paper. Table 2 matches the simulated Mach number, freestream temperature and density, and wall temperature. The tunnel model had a center-mounted sting. The simulations in this study use rod-free geometry, and the numerical values are instantaneous. [Original paper](https://doi.org/10.2514/6.2010-1250) · [Digitized pressure taps](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/run2-pressure.csv)

The aftbody pressure comparison pairs individual taps by axial coordinate and azimuth. Paper azimuth \(\phi\) maps to solver azimuth \(90^\circ-\phi\). Of 28 aft taps, the authors identify 8–11 as inoperable. Tap 28 also lies on the plot axis with no verified nonzero reading. We retain their positions and exclude those five experimental values from the errors. Digitization resolution in Figure 9 is approximately 0.0007 m horizontally and 0.06 kPa vertically per image pixel. For the seven forebody taps, Figure 3 gives two orthogonal rows of positions without individual gauge IDs. We sample the nearest forebody faces at the mapped locations, fold the lateral pair on each side onto the simulated half-domain, and compare the seven sorted pressures with the seven sorted readings from Figure 8. This tests the forebody pressure range and distribution. A gauge-by-gauge forebody pressure error would require a verified ID-to-position map.

On both meshes, face zones 23 and 24 are Forebody and Afterbody. The Cauchy boundary output obtains pressure from the adjacent volume-cell mean. We recover the same pressure from the accepted conservative means on checkpoint-only rows. For S1, S3 and S4 the two paths agree at every wall face. We convert solver pressure to kPa with \(\rho_\infty U_\infty^2/1000\), where \(\rho_\infty\) and \(U_\infty\) are the physical freestream density and speed.

**Forebody heating** follows the connected chain of mesh edges shared by the physical Forebody (zone 23) and Symmetry (zone 22). Zone 22 supplies only the edge connectivity. Each segment takes its heat flux exclusively from its adjacent zone-23 wall face, and each gauge takes the value on the segment containing its upward coordinate. The small mesh has 182 segments and the big mesh has 256. Both cover \(-0.126538\) to \(+0.126538\) m. Four inner gauges are paired on each mesh. The two outer gauges at \(\pm0.127660\) m are plotted as measurements only and excluded from MAE.

Afterbody samples use ±2.5° rays excluding the base cap, with face-area weights in 1 mm bins. The polylines bridge populated bins at most 6 mm apart. An isolated bin appears as a horizontal line of its native width. Each azimuth strip covers the same axial range. Both meshes support 31 of 33 afterbody heat gauges. The forebody pressure panel uses the seven sorted pressures. Open squares mark pressure measurements and open circles mark heat measurements. [Earlier Orion heat-transfer comparison](../orion-transient-results-2026-11-13/)

**Surface heat-flux source matters.** S1, S3 and S4 saved a matching boundary VTKHDF. We use its area-normalized facial energy flux with \(q_w=-F_E\rho_\infty U_\infty^3\), positive into the wall. S2 saved its step-1,500 means and last exported its boundary at step 1,000. B1 and B2 saved step-500 means only. For these three rows we estimate molecular conduction from the first cell using \(q_w\simeq k(T_w)(T_c-T_w)/d_n\), in consistent units. Here \(T_c\) is the adjacent cell temperature, \(T_w=295.56\) K, \(d_n\) is the projected distance from the cell’s vertex centroid to the wall face and \(k(T_w)\) uses the case’s Sutherland viscosity and molecular Prandtl number. In a same-run check on S2 at step 1,000, this estimate gave **270.5 versus 224.4 kW/m²** on the forebody and **17.0 versus 13.3 kW/m²** on the afterbody (area means, estimate versus exported flux). The three exported rows also give higher patch means with the estimator. Its pointwise error can be much larger, especially at the shoulder.

The maps show signed local heat flux in kW/m², with separate forebody and afterbody scales held fixed across cases. The table integrates the signed flux over the actual simulated half of each patch to obtain heat flow in kW. MAE is the mean absolute difference at supported, paired sensor locations. The forebody pressure ranks are excluded from MAE.

| Case | Heat-flux source | Forebody / afterbody heat flow [kW] | Forebody / afterbody heat-flux MAE [kW/m²] | Afterbody pressure MAE [kPa] |
|---|---|---:|---:|---:|
| [S1](#fig-s1) | Boundary VTKHDF | 7.62 / 0.82 | 55.1 / 7.2 | 0.57 |
| [S2](#fig-s2) | First-cell estimate | 6.61 / 0.77 | 299.2 / 8.2 | 0.80 |
| [S3](#fig-s3) | Boundary VTKHDF | 5.14 / 0.58 | 232.3 / 10.5 | 0.79 |
| [S4](#fig-s4) | Boundary VTKHDF | 7.87 / 0.82 | 155.0 / 4.6 | 0.63 |
| [B1](#fig-b1) | First-cell estimate | 6.87 / 0.70 | 78.3 / 7.1 | 0.37 |
| [B2](#fig-b2) | First-cell estimate | 6.82 / 0.70 | 77.5 / 7.2 | 0.36 |

At the recovered windward gauge (\(y=-0.10106\) m), S2’s first-cell estimate gives 1,164 kW/m² against the measured 251 kW/m². This site accounts for 76% of S2’s four-gauge absolute error. Among the three cases with exported fluxes, S4 has the smallest afterbody heat-flux MAE and S1 has the smallest forebody MAE. Their integrated forebody rates are close despite that difference. S3 has a lower forebody heating rate at this snapshot. These runs reach different physical times and use different reconstruction or starting fields.

<a id="fig-s1"></a>

### S1 · Local P1 · step 2,500

Redraw5-M1, \(t=25.0\). [Case settings and restart](#case-s1)

The direct-gradient baseline uses 19.82 GiB of tracked GPU memory at startup. It gives the lowest forebody heating error among the three snapshots with saved facial flux, 55.1 kW/m² across four supported gauges.

![S1, step 2,500. Symmetry-plane speed and signed Q.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S1/symmetry_contours.png)

![S1, step 2,500. Symmetry-plane cell-average temperature and SA working variable.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S1/symmetry_temperature_nutilde.png)

![S1, step 2,500. Oblique and top views of the Q*=10 isosurface colored by speed.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S1/q10_isosurfaces.png)

![S1 · step 2,500. Numerical and measured surface pressure and heat flux.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S1/surface_sites.png)

![S1 · step 2,500. Forebody and afterbody heat flux, boundary vtkhdf.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S1/surface_heat.png)

[Sensor values](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S1/sites.csv) · [Vector site plot](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S1/surface_sites.pdf)

<a id="fig-s2"></a>

### S2 · Local P2/Q3 · step 1,500

Redraw5-M1, \(t=10.0\). [Case settings and restart](#case-s2)

The blue forebody curve now extends through the windward gauge. Its high value there accounts for 76% of this snapshot’s absolute error across the four gauges. The field at step 1,500 is an estimate from the first wall-adjacent cell.

![S2, step 1,500. Symmetry-plane speed and signed Q.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S2/symmetry_contours.png)

![S2, step 1,500. Symmetry-plane cell-average temperature and SA working variable.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S2/symmetry_temperature_nutilde.png)

![S2, step 1,500. Oblique and top views of the Q*=10 isosurface colored by speed.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S2/q10_isosurfaces.png)

![S2 · step 1,500. Numerical and measured surface pressure and heat flux.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S2/surface_sites.png)

![S2 · step 1,500. Forebody and afterbody heat flux, first-cell estimate.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S2/surface_heat.png)

[Sensor values](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S2/sites.csv) · [Vector site plot](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S2/surface_sites.pdf)

<a id="fig-s3"></a>

### S3 · N32 P3/Q5 · job 1709106 · step 2,000

Redraw5-M1, \(t=12.5\). [Case settings and restart](#case-s3)

S3 and S2 share their initial transient means. At this later physical time S3 has the lowest integrated forebody heating of the three exported-flux cases, 5.14 kW. The P3/Q5 run entered its continuation with 77.99 GiB of tracked live GPU allocations across four ranks.

![S3, step 2,000. Symmetry-plane speed and signed Q.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S3/symmetry_contours.png)

![S3, step 2,000. Symmetry-plane cell-average temperature and SA working variable.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S3/symmetry_temperature_nutilde.png)

![S3, step 2,000. Oblique and top views of the Q*=10 isosurface colored by speed.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S3/q10_isosurfaces.png)

![S3 · step 2,000. Numerical and measured surface pressure and heat flux.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S3/surface_sites.png)

![S3 · step 2,000. Forebody and afterbody heat flux, boundary vtkhdf.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S3/surface_heat.png)

[Sensor values](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S3/sites.csv) · [Vector site plot](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S3/surface_sites.pdf)

<a id="fig-s4"></a>

### S4 · N32 P2/Q3, suppressed start · job 1712041 · step 2,000

Redraw5-M1, \(t=20.0\). [Case settings and restart](#case-s4)

This case begins with the outer part of the steady SA field suppressed. At this snapshot its aftbody heat-flux error is 4.6 kW/m², the smallest among the three with exported fluxes. Its integrated forebody heating is close to S1, although its distribution gives a larger gauge error.

![S4, step 2,000. Symmetry-plane speed and signed Q.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S4/symmetry_contours.png)

![S4, step 2,000. Symmetry-plane cell-average temperature and SA working variable.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S4/symmetry_temperature_nutilde.png)

![S4, step 2,000. Oblique and top views of the Q*=10 isosurface colored by speed.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S4/q10_isosurfaces.png)

![S4 · step 2,000. Numerical and measured surface pressure and heat flux.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S4/surface_sites.png)

![S4 · step 2,000. Forebody and afterbody heat flux, boundary vtkhdf.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S4/surface_heat.png)

[Sensor values](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S4/sites.csv) · [Vector site plot](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S4/surface_sites.pdf)

<a id="fig-b1"></a>

### B1 · A8-BL P3/Q3 · job 5736746 · step 500

Redraw4-F-add, \(t=5.0\). [Case settings and restart](#case-b1)

This CPU pilot uses the lower quadrature order of the two big-mesh cases. Its estimated total heat flow is 6.87 kW into the forebody and 0.70 kW into the afterbody of the simulated half.

![B1, step 500. Symmetry-plane speed and signed Q.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B1/symmetry_contours.png)

![B1, step 500. Symmetry-plane cell-average temperature and SA working variable.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B1/symmetry_temperature_nutilde.png)

![B1, step 500. Oblique and top views of the Q*=10 isosurface colored by speed.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B1/q10_isosurfaces.png)

![B1 · step 500. Numerical and measured surface pressure and heat flux.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B1/surface_sites.png)

![B1 · step 500. Forebody and afterbody heat flux, first-cell estimate.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B1/surface_heat.png)

[Sensor values](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B1/sites.csv) · [Vector site plot](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B1/surface_sites.pdf)

<a id="fig-b2"></a>

### B2 · BSSCA P3/Q5 · job 12536264 · step 500

Redraw4-F-add, \(t=5.0\). [Case settings and restart](#case-b2)

With Q5 on the same mesh at the same step, the integrated heat estimates and pressure-gauge error remain close to B1. The measured runtime allocation is larger, particularly on the host where all 1,024 ranks reside.

![B2, step 500. Symmetry-plane speed and signed Q.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B2/symmetry_contours.png)

![B2, step 500. Symmetry-plane cell-average temperature and SA working variable.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B2/symmetry_temperature_nutilde.png)

![B2, step 500. Oblique and top views of the Q*=10 isosurface colored by speed.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B2/q10_isosurfaces.png)

![B2 · step 500. Numerical and measured surface pressure and heat flux.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B2/surface_sites.png)

![B2 · step 500. Forebody and afterbody heat flux, first-cell estimate.](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B2/surface_heat.png)

[Sensor values](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B2/sites.csv) · [Vector site plot](https://raw.githubusercontent.com/harryzhou2000/resources-0/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/B2/surface_sites.pdf)

## Memory allocation by setup

The [allocation summary](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/allocation-summary.csv) combines all ranks at each saved snapshot. It covers all nine timed cases and earlier local runs, with 4,768 rank reports reduced to 33 run/snapshot rows. The explorers below group live bytes under the first recorded allocation owner. They retain an explicit category for unnamed buffers. Host and CUDA totals are Runtime-tracked allocations. Provider-internal AmgX and NCCL allocations are outside these totals. The peak column gives the largest peak observed on any individual rank.

| Case | Snapshot | Ranks | Host live, GiB | CUDA live, GiB | Largest single-rank peak, GiB |
|---|---|---:|---:|---:|---:|
| S1 | Step 0 | 1 | 3.39 | 19.82 | 24.31 |
| S2 | Step 500 | 1 | 3.39 | 37.94 | 47.89 |
| S3 | Step 500 | 4 | 3.56 | 77.99 | 37.92 |
| S4 | Step 0 | 4 | 3.56 | 43.64 | 13.66 |
| S5 | Step 0 | 128 | 54.18 | 0.00 | 0.53 |
| S6 | Step 500 | 256 | 92.19 | 0.00 | 0.54 |
| S7 | Step 0 | 256 | 55.46 | 0.00 | 0.27 |
| B1 | Step 1 | 1,024 | 425.46 | 0.00 | 0.65 |
| B1 | Final | 1,024 | 425.46 | 0.00 | 0.65 |
| B2 | Step 1 | 1,024 | 453.34 | 0.00 | 0.67 |
| B2 | Final | 1,024 | 453.34 | 0.00 | 0.67 |

The study keeps timing summaries for every timed case, four representative accepted states for S6, and the [first ten accepted-step wall times for S7](https://github.com/harryzhou2000/resources-0/blob/8de1fcfdc45c4ddfbc608ae5a97fc1cc374581f4/2026/orion-cauchy-sa-2026-11-27/S7-first-ten-accepted.csv).

### Explore the measured memory owners

Each treemap opens with the total live bytes across all ranks at one saved instant. Select a tile to descend the owner hierarchy, or **Up** to return. Use **Memory** to isolate host memory or a CUDA device. The leaf details give the placement, provider and number of contributing buffers and ranks. A leaf represents buffers grouped by owner, placement and provider. For B1 and B2, use **Setup** to switch between step 1 and the final snapshot. In the explorer’s provenance, *peak* sums the ranks’ individual high-water marks, which can occur at different times. The table reports the largest individual rank peak.

On four A100s, S4 held 43.64 GiB of tracked live GPU memory at step zero, while S3 held 77.99 GiB at the step-500 restart. The big CPU pilots held 425.46 GiB and 453.34 GiB across 1,024 ranks. Runtime accounting excludes provider-internal pools, so these values answer a different question from scheduler RSS or total occupied GPU memory.

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S1.html" open>
<summary><strong>S1</strong> · Small mesh · P1 · one A100</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S1.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="S1 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S2.html">
<summary><strong>S2</strong> · Small mesh · P2/Q3 · one A100</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S2.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="S2 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S3.html">
<summary><strong>S3</strong> · Small mesh · P3/Q5 · four A100s</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S3.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="S3 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S4.html">
<summary><strong>S4</strong> · Small mesh · P2/Q3 · four A100s</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S4.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="S4 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S5.html">
<summary><strong>S5</strong> · Small mesh · P2/Q3 · 128 CPU ranks, constant dissipation</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S5.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="S5 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S6.html">
<summary><strong>S6</strong> · Small mesh · P3/Q5 · 256 CPU ranks, regular IDDES</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S6.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="S6 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S7.html">
<summary><strong>S7</strong> · Small mesh · P2/Q3 · 256 CPU ranks, full upwinding</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/S7.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="S7 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/B1.html">
<summary><strong>B1</strong> · Big mesh · P3/Q3 · 1,024 CPU ranks</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/B1.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="B1 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<details class="orion-memory" data-source="https://raw.githubusercontent.com/harryzhou2000/resources-0/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/B2.html">
<summary><strong>B2</strong> · Big mesh · P3/Q5 · 1,024 CPU ranks</summary>
<p><a href="https://github.com/harryzhou2000/resources-0/blob/423d23828519269c16e2d43a28abf13707593352/2026/orion-cauchy-sa-2026-11-27/allocation/B2.html">HTML source on GitHub</a> · <a class="orion-download" hidden>Download interactive treemap</a></p>
<iframe title="B2 memory allocation explorer" sandbox="allow-scripts" style="width:100%;height:clamp(36rem,75vh,54rem);border:1px solid #929a9c;border-radius:6px"></iframe>
</details>

<script>
(() => {
  for (const panel of document.querySelectorAll("details.orion-memory")) {
    async function loadExplorer() {
      if (!panel.open || panel.dataset.loaded) return;
      panel.dataset.loaded = "loading";
      try {
        const response = await fetch(panel.dataset.source, {credentials:"omit"});
        if (!response.ok) throw new Error(response.status);
        const html = await response.text();
        panel.querySelector("iframe").srcdoc = html;
        const download = panel.querySelector(".orion-download");
        download.href = URL.createObjectURL(new Blob([html], {type:"text/html"}));
        download.download = panel.dataset.source.split("/").pop();
        download.hidden = false;
        panel.dataset.loaded = "ready";
      } catch {
        delete panel.dataset.loaded;
        panel.querySelector("iframe").srcdoc = "<p>The explorer could not be loaded. Reopen this section to retry, or download the standalone HTML from GitHub.</p>";
      }
    }
    panel.addEventListener("toggle",loadExplorer);
    loadExplorer();
  }
})();
</script>
