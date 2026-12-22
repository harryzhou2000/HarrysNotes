---
title: "Moving-cylinder simulations with overset and immersed boundaries in DNDSR"
slug: tree-overset-in-motion
date: 2026-12-20T13:15:00+08:00
type: post
draft: false
math: false
categories: ["DNDSR"]
tags: ["Tree Overset", "Cauchy", "CFD", "Moving mesh", "Immersed boundary"]
description: "Body-fitted overset and Cartesian immersed boundary calculations of two passing cylinders and three orbiting cylinders, followed by a compressible calculation of the same orbit at Mach 3."
image: passes.png
---

The cover compares spanwise vorticity at the first and sixth encounters of two cylinders. The centers and the white orientation markers coincide in both frames. At step 376, cylinder A translates to the right. At step 4,200, it returns to the left. The direction of motion has reversed, and the vorticity shed from the gap extends farther into the wake.

The [geometric construction of Tree Overset]({{< relref "/post/HarrysNotes/DNDSR/tree-overset" >}}) separates moving wall-fitted grids on a common adaptive Cartesian background. Three two-dimensional flow experiments were conducted to examine the numerical behavior of this assembly. Two viscous cases were also computed on a standalone Cartesian tree using an immersed boundary method (IBM). The three-cylinder orbit was then repeated in [Mach 3 flow](#mach-3-flow-at-32-step-intervals) with body-fitted grids.

| Prescribed motion | Flow model | Physical steps | Final time |
|---|---|---:|---:|
| Two cylinders, six passes | Incompressible, viscous | 4,576 | 35.7500 |
| Three cylinders, three orbits | Incompressible, viscous | 4,874 | 38.0781 |
| Three cylinders, three orbits | Mach 3, inviscid | 9,747 | 38.0742 |

All five runs reached the prescribed final time on 64 MPI ranks. **Every body-fitted incompressible step was accepted at the nonlinear iteration limit.** This limits quantitative interpretation of the pressure fields and surface loads. The IBM and compressible runs used different convergence criteria, detailed below.

<link rel="stylesheet" href="motion.css">
<script defer src="motion-player.js"></script>

## Two passing cylinders

The cylinders execute three round trips through initially stationary fluid. Each cylinder rotates about its own center during translation. The minimum wall separation is 0.502 times the diameter. The two wall treatments are shown at identical physical times, with the same field of view, color limits and velocity scale. Switching between them preserves the selected frame.

<figure class="motion-film" data-fps="30" data-stride="4" data-end="4576" data-poster="4200" data-marks="376 First pass|4200 Sixth pass|4576 Final stop">
  <video controls muted playsinline preload="none" width="976" height="872" style="display:block;width:100%;height:auto" data-label="Fitted overset" aria-label="Two passing cylinders, fitted mesh, speed, vorticity and pressure" poster="pass-overset.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/pass-overset.mp4"></video>
  <video controls muted playsinline preload="none" width="976" height="872" style="display:block;width:100%;height:auto" data-label="Cartesian IBM" aria-label="Two passing cylinders, tree resolution, speed, vorticity and pressure" poster="pass-ibm.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/pass-ibm.mp4"></video>
  <figcaption>Six passes in 4,576 steps. The two sequences contain the same 1,144 saved instants. <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/pass-overset.mp4">Fitted overset MP4</a> · <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/pass-ibm.mp4">Cartesian IBM MP4</a></figcaption>
</figure>

The main geometric difference is visible in the gap. Each **body-fitted foreground** consists of a ring of 128 × 20 quadrilateral cells. Gold denotes active foreground cells, teal the Cartesian background and purple the overlap. As the rings approach, cells are deactivated on both sides of the gap. The remaining fluid region between them is covered by the background tree. The active foreground count ranges from 4,766 to 5,120 across the saved frames.

In the **Cartesian IBM** calculation, the mesh colors indicate cell width. A full control volume is retained whenever its center lies in the fluid, including boxes intersected by the wall. At a solid neighbor, the exterior solution is extended subject to the local no-slip velocity from translation and rotation. If a center becomes fluid during an implicit stage, missing earlier values are reconstructed using the wall position and surrounding fluid at each earlier time.

At step 4,200, the peak speeds are 1.228 for fitted overset and 1.227 for IBM. Both vorticity fields show a curved shear layer extending from the gap around each cylinder. The peak speeds may occur in different cells, so their difference gives no bound on the pointwise velocity error.

## Three orbiting cylinders

The three centers remain 120° apart on a circle of radius 1.35 diameters. The orbital angular velocity increases smoothly to 0.5 radians per unit time over the first 0.75 time units. The corresponding spin rates of cylinders A, B and C are 0.30, −0.30 and 0.16 radians per unit time. Cylinder B therefore rotates against the direction of the orbit.

<figure class="motion-film" data-fps="30" data-stride="4" data-end="4874" data-poster="4874" data-marks="256 Startup|1656 One orbit|3264 Two orbits|4874 Three orbits">
  <video controls muted playsinline preload="none" width="976" height="872" style="display:block;width:100%;height:auto" data-label="Fitted overset" aria-label="Three orbiting cylinders, fitted mesh, speed, vorticity and pressure" poster="orbit-overset.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/orbit-overset.mp4"></video>
  <video controls muted playsinline preload="none" width="976" height="872" style="display:block;width:100%;height:auto" data-label="Cartesian IBM" aria-label="Three orbiting cylinders, tree resolution, speed, vorticity and pressure" poster="orbit-ibm.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/orbit-ibm.mp4"></video>
  <figcaption>The first two orbit markers correspond to the nearest saved poses. The last two frames are steps 4,872 and 4,874. <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/orbit-overset.mp4">Fitted overset MP4</a> · <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/orbit-ibm.mp4">Cartesian IBM MP4</a></figcaption>
</figure>

The minimum wall separation is 1.338 diameters. All 7,680 foreground cells remain active in the 1,219 saved frames. The Cartesian mesh continues to adapt as the group advances, and 331 redistributions of the fitted grids were recorded after initial placement. By the end of the third orbit, both solutions show circulation in the direction of orbital motion within the region enclosed by the three cylinders.

## Discretization and mesh transfer

Both viscous cases were solved with the artificial compressibility method (ACM). The cylinder diameter is 1, the kinematic viscosity is 0.01 and the physical time step is 1/128. Unlimited linear reconstruction with Green–Gauss gradients and the Rusanov flux were used on both grids. Each nonlinear round of the DITR U2R1 time integrator corrects two coupled states, one at a third of the physical step and one at the endpoint.

In the fitted calculation, tree adaptation, hole selection and transfer of the solution are performed at the last accepted time. A refined cell receives the mean of the old parent reconstruction over its volume. When previously inactive regions become active, values can be transferred from the other grid's old active cells. The old donors are retained until the transfer is complete.

The active cell indices and MPI owners are then held fixed throughout the physical step. Each stage has its own rigid pose and mapping from interface points to donor cells. Interface values are updated every nonlinear round, and the linear solve couples domains on the same rank. For IBM, the tree remains fixed within a step and the fluid centers are classified at each stage.

The velocity arrows in the movies are expressed in the laboratory frame. Vorticity is computed separately from a least-squares velocity gradient. In overlapping regions, the foreground values are displayed.

## Pressure convergence in the fitted ACM runs

For each velocity component and pressure, the residual norm was normalized by its largest value during the current step, separately in each domain. All component ratios had to fall to 0.25% or less. The physical continuity residual at each stage also had a relative threshold of 10%. Six additional successful rounds were required for confirmation within the limit of 100.

![Velocity and pressure residuals during the nonlinear iterations. The dashed green line marks the 0.25% component threshold.](rounds.png)

The curves show medians and interquartile ranges over 18 checkpoints for the pair and 20 for the trio. The reference maxima available at round 100 were used throughout each curve. At that round, velocity met its target at 17 of 18 pair checkpoints and all 20 trio checkpoints. Pressure exceeded its target at every sampled checkpoint.

Bounds derived from the recorded stage norms allow the pressure test to be classified at every physical step, including those between checkpoints.

| Fitted ACM at round 100 | Passing pair | Orbiting trio |
|---|---:|---:|
| Median pressure residual remaining | 3.54% | 0.330% |
| Steps meeting the pressure target | 0 / 4,576 | 132 / 4,874 |
| Steps meeting both continuity tests | 4,061 | 4,855 |
| Steps completing confirmation | 0 | 0 |

The largest pressure ratios for the passing pair occurred well away from the narrow gap. The median remaining pressure residual was **3.8% at the six closest approaches** and **48% at the six ends of travel**. Both the residual and its normalization can vary substantially as the cylinders decelerate.

In three one-step replays, additional donor synchronization reduced the worst independently evaluated endpoint continuity RMS by only 2.6–3.7% at round 400. The residual near the interface changed, while a broad pressure defect persisted in the surrounding fluid. Donor timing alone therefore explains little of the slow convergence in these replays.

For IBM, up to 1,800 rounds were allowed. The two in-plane velocity components were tested with a relative tolerance of 0.004 and an absolute floor of 0.000002. The continuity RMS limit was 0.00012. Pressure was monitored independently. All steps met these criteria, with median round counts of 47 for the pair and 13 for the trio. A direct comparison of computational cost would require matched stopping criteria.

## Three cylinders in a Mach 3 stream

The same prescribed orbit was imposed in a uniform stream directed from left to right. The gas was modeled as inviscid and calorically perfect, with a specific heat ratio of 1.4. The upstream density and sound speed were both set to 1. Slip conditions were applied on the moving walls. For a circular cylinder, spin is tangential to the wall and contributes no normal velocity to this boundary condition.

### Mach 3 flow at 32-step intervals

The **dense flow sequence** contains all 305 saved volume fields. The four panels show the active meshes, Mach number with velocity vectors, density and static pressure. The first 304 frames are spaced 32 steps apart. The final frame follows 19 steps later.

<figure class="motion-film" data-fps="12" data-stride="32" data-end="9747" data-poster="576" data-marks="32 Startup|576 Shock interaction|4096 Upstream A|9747 Final pose">
  <video controls muted playsinline preload="none" width="1216" height="1088" style="display:block;width:100%;height:auto" data-label="Flow" aria-label="Mach 3 orbiting trio, mesh, Mach number, density and pressure" poster="mach3-flow-0576.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/mach3-flow.mp4"></video>
  <figcaption>Mach 3 flow · 305 frames at 12 frames/s · 25.4 s. <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/mach3-flow.mp4">Full flow sequence (MP4)</a></figcaption>
</figure>

At step 576, the bow shocks ahead of cylinders A and B interact upstream of C. At step 4,096, cylinder A occupies the upstream position, with B and C downstream. The final density and temperature fields show the shock envelope around the group and the wake extending into progressively coarser Cartesian cells.

![Density and temperature at step 9,747 after three orbits in Mach 3 flow.](mach3-wake.png)

A physical step of 1/256 was used with DITR U2R1. The spatial scheme combined quadratic variational reconstruction, order-three quadrature and limited variational reconstruction (LVR) v3. Characteristic WBAP and Barth limiting were applied to the linear reference. The Roe_M9 flux was blended towards HLL as the local pressure ratio increased from 1.05 to 2.

### Limiter history at 256-step intervals

The shock and contact contributions to the limiter were stored in 39 checkpoints. The combined gate is their cellwise maximum. Its spatial distribution can be compared with the flow fields at the same saved instants.

<figure class="motion-film" data-fps="3" data-stride="256" data-end="9747" data-poster="4096" data-marks="256 Early flow|4096 Upstream A|9747 Final pose">
  <video controls muted playsinline preload="none" width="1216" height="1088" style="display:block;width:100%;height:auto" data-label="Flow and gate" aria-label="Mach 3 limiter, mesh, Mach number, density and combined LVR gate" poster="mach3-matched.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/mach3-matched.mp4"></video>
  <video controls muted playsinline preload="none" width="1216" height="1088" style="display:block;width:100%;height:auto" data-label="Gate branches" aria-label="Mach 3 limiter, mesh, shock and contact gates and their maximum" poster="mach3-gate.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/mach3-gate.mp4"></video>
  <figcaption>Limiter diagnostics · 39 frames at 3 frames/s · 13 s. <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/mach3-matched.mp4">Flow and gate MP4</a> · <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/16d43b5c88df389a87798f7b9c2ca72da3f8e41f/2026/tree-overset-in-motion/mach3-gate.mp4">Gate branches MP4</a></figcaption>
</figure>

The bright bands indicate large limiter weights. The HLL blend is controlled by a separate pressure sensor. The gate history between checkpoints cannot be recovered from the more frequent volume output.

### Density convergence

The stopping test required the density residual in each of the four domains to reach 0.25% of its running maximum for two consecutive rounds. **9,560 of 9,747 steps passed** (98.08%). Of the 187 steps accepted at the 24-round limit, 163 exceeded the target and 24 lacked confirmation.

![Relative density residual per step, iteration counts during three orbits and fraction of capped steps by orbital phase.](mach3-convergence.png)

The lowest pressure and density occurred on cylinder C's grid at steps 369 and 370, reaching 1.02 × 10⁻⁶ and 4.10 × 10⁻⁶ in solver units. Both steps met the density criterion. At the final step, the density residual met its target while both in-plane momentum residuals exceeded 0.25%. The accuracy of the strong expansions remains to be assessed by grid refinement.

### One orbit with refinement from the fitted grids

A second calculation repeated the first orbit. Each wall-fitted cell supplied a local upper bound on the size of the surrounding Cartesian boxes, superimposed on the analytical size field. The finer of the two requests determined the local target. In this run the weighted Hilbert partition was recomputed before every step. Both the size field and the partition schedule therefore changed.

<figure class="motion-film" data-fps="12" data-stride="32" data-end="3313" data-poster="2048" data-marks="32 Startup|576 Shock interaction|2048 Wake|3200 Late wake|3313 Final pose">
  <video controls muted playsinline preload="none" width="1216" height="1088" style="display:block;width:100%;height:auto" data-label="Flow" aria-label="One Mach 3 orbit with foreground sizing, mesh, Mach number, density and pressure" poster="mach3-sized-flow.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-flow.mp4"></video>
  <video controls muted playsinline preload="none" width="1216" height="1088" style="display:block;width:100%;height:auto" data-label="MPI ranks" aria-label="Ownership of the same background and fitted grids on 64 ranks" poster="mach3-sized-partitions.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-partitions.mp4"></video>
  <figcaption>Switch between <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-flow.mp4">the flow</a> and <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-partitions.mp4">the partition maps</a> at the same physical step. All 104 saved states are included at 12 frames/s. The mesh uses the placement selected at the beginning of each interval and the pose reached at the end.</figcaption>
</figure>

The number of background leaves varied from 41,200 to 41,371. Each of the three fitted grids retained 2,560 cells. In 79.2% of the size queries, every overlapping background leaf was local to the requesting rank. The cost of the additional refinement checks and redistribution was measurable. The first full orbit in the initial sizing test took about 3 h 37 min on 64 ranks, compared with 2 h 59 min in the original run. A repeat took 3 h 35 min and reproduced the final flow fields exactly. The density criterion was met on 3,259 steps. The other 54, including the final step, reached the 24-round cap.

<figure class="motion-film" data-fps="3" data-stride="256" data-end="3313" data-poster="2048" data-marks="256 Early flow|2048 Wake|3072 Late wake|3313 Final pose">
  <video controls muted playsinline preload="none" width="1216" height="1088" style="display:block;width:100%;height:auto" data-label="Flow and gate" aria-label="Mesh, Mach number, density and combined limiter at the saved restarts" poster="mach3-sized-matched.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-matched.mp4"></video>
  <video controls muted playsinline preload="none" width="1216" height="1088" style="display:block;width:100%;height:auto" data-label="Limiter" aria-label="Mesh, shock and contact history and the combined LVR gate" poster="mach3-sized-gate.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-gate.mp4"></video>
  <video controls muted playsinline preload="none" width="1216" height="1088" style="display:block;width:100%;height:auto" data-label="MPI ranks" aria-label="Cell owners stored in the thirteen restart files" poster="mach3-sized-partitions-checkpoints.webp" src="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-partitions-checkpoints.mp4"></video>
  <figcaption>Each of the 13 checkpoints contains <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-matched.mp4">the flow and combined gate</a>, <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-gate.mp4">both limiter contributions</a> and <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/3bf20cf5fb0ad814450825d4cbe6c54ebbeb4a94/2026/tree-overset-in-motion/mach3-sized-partitions-checkpoints.mp4">the recorded rank assignments</a>. Playback is at 3 frames/s. The denser rank maps above were reconstructed from the saved trees and the placement rule. Every recorded cell owner agreed at the 13 common steps.</figcaption>
</figure>

The two calculations agree more closely on the background than on cylinder C. The mean absolute difference in the mass integrated over each grid's active cells was 0.0032% on the background and 0.459% on C. Between steps 3,200 and 3,313, the two masses on C changed from 2.789 and 2.755 to 2.318 and 2.776. That final difference of 19.8% warrants a closer look at the local shock and wake. These are separate grid integrals. Summing them would count overlapping fluid twice.

## Mesh update cost relative to the nonlinear solve

In the two fitted ACM runs, about **90% of the measured cycle** was spent in the nonlinear rounds. At Mach 3 the corresponding fraction was **71%**. The cost of preparing the moving grids varied much less than the number of rounds required per step.

### Body-fitted overset

The application prepares the next overset assembly before the physical step timer starts. The interval containing this update was obtained by subtracting the recorded step duration from the elapsed time between successive accepted states. It includes tree adaptation, hole selection, redistribution and solution transfer, together with some synchronization and diagnostic work. This gives an upper bound on the time spent in pre-step reassembly.

The following means exclude the first step and steps immediately following scheduled field or checkpoint output. The nonlinear time includes both DITR corrections and the interface exchanges performed in each round. The last column compares the update interval with the accumulated time in those rounds.

| Case | Update interval | Nonlinear work | Update / nonlinear |
|---|---:|---:|---:|
| ACM pair | 0.426 s | 5.003 s | 8.5% |
| ACM trio | 0.478 s | 6.063 s | 7.9% |
| Mach 3 trio | 0.509 s | 2.315 s | 22.0% |

One update interval costs the equivalent of 8.5, 7.9 and 2.5 average nonlinear rounds, respectively. The two fitted ACM runs used all 100 rounds. The Mach 3 sample averaged 11.55 rounds. Redistribution was associated with about 0.3 s of additional time per event in all three runs.

![Wall time per step on 64 MPI ranks. The upper panels show the measured intervals for fitted overset. The lower panels show the estimated components of the IBM advance. Each point spans approximately one physical time unit.](moving-step-cost.png)

### Cartesian immersed boundaries

The IBM histories record a single duration for tree adaptation and the flow advance. To estimate their relative costs, the duration was fitted locally as a fixed term plus a cost per nonlinear round. The slope was estimated from the median of pairwise slopes within blocks of approximately 128 steps.

| Motion | Measured advance | Estimated fixed work | Estimated nonlinear work |
|---|---:|---:|---:|
| Passing pair | 1.696 s | 0.122 s | 1.547 s |
| Orbiting trio | 0.579 s | 0.121 s | 0.456 s |

The estimated fixed term includes the tree update, transfer of solution histories, preparation of wall data, solver setup and synchronization. The difference between the measured duration and the sum of the two estimates is the mean fitting residual. Increasing the block size to 512 steps changes the fixed estimate to 0.097 s for the pair and 0.124 s for the trio.

Relative to the estimated time in nonlinear rounds, the fixed term amounts to **7.9% for the pair and 26.6% for the trio**. As a fraction of the full advance, these values become 7.2% and 20.9%. The fixed cost was similar in the two runs, but the trio averaged only 16.1 nonlinear rounds per step, compared with 59.6 for the pair. Separate timers would be needed to compare the cost of tree adaptation alone across the two wall treatments.

## Accuracy check with a moving overset grid

A smooth isentropic vortex was transported at unit speed through a periodic box. A square foreground patch translated at 0.35 and rotated at 0.55 radians per unit time. Reference density was integrated over each cell at its current pose using an independent 4 × 4 Gauss rule. The volume-weighted root-mean-square (RMS) error includes both active representations in the overlap.

| Background spacing | Active cells | Density RMS error | Observed slope |
|---:|---:|---:|---:|
| 0.3125 | 1,360 | 6.929 × 10⁻⁵ | — |
| 0.15625 | 5,372 | 1.673 × 10⁻⁵ | 2.05 |
| 0.078125 | 21,340 | 4.865 × 10⁻⁶ | 1.78 |

The time step was held at 0.005 with backward Euler (BDF1). Four overset assemblies were performed by the final time of 0.04. Two successive halvings of the mesh spacing reduced the density error by a factor of 14.2. These slopes characterize spatial refinement for smooth flow at a fixed time step. Temporal order and the accuracy of the cylinder loads require separate studies.

The calculations used development revisions subsequently integrated into [DNDSR](https://github.com/CFDLAB-THU/DNDSR/pull/27). The implementation is described in the notes on [fitted overset](https://github.com/CFDLAB-THU/DNDSR/blob/a97a7d5f68987fdbb4f445f5916af19171285510/docs/architecture/TreeOverset.md), [moving immersed walls](https://github.com/CFDLAB-THU/DNDSR/blob/a97a7d5f68987fdbb4f445f5916af19171285510/docs/architecture/CartesianImmersedWall.md) and the [DITR equations](https://github.com/CFDLAB-THU/DNDSR/blob/a97a7d5f68987fdbb4f445f5916af19171285510/docs/architecture/DITR.md).
