---
title: "Medium transient case atlas"
slug: orion-medium-2026-12-10-transient
date: 2026-12-11T00:00:00+08:00
type: post
draft: false
description: "Fifteen Medium and full-domain transient cases with matched symmetry-plane fields, wake isosurfaces and forebody gauge comparisons."
categories: ["DNDSR"]
tags: ["Orion", "CFD", "Cauchy", "LVR", "WMLES"]
math: true
---

[Overview](../orion-medium-2026-12-10/) · [Performance](../orion-medium-2026-12-10-performance/) · **Transient cases** · [Steady cases](../orion-medium-2026-12-10-steady/) · [Evidence and data](../orion-medium-2026-12-10-evidence/)

[Study and interpretation](../orion-medium-2026-12-10/) · [Kernel performance](../orion-medium-2026-12-10-performance/) · [Steady controls](../orion-medium-2026-12-10-steady/)

The first four cases form a two-by-two comparison of P1 versus P2/Q3 and DES-adaptive versus full-upwind dissipation. The W1 cases change derivative weights. M5 changes the shock treatment and SA branch, the SYMLIM cases change a boundary stencil, and MF1 removes the symmetry boundary. M7 and M8 replace the transported turbulence equation with an NS wall-column closure. M6 was a proposed name superseded by M7 before launch.

All transient entries use the same frame for their symmetry cut, oblique and top \(Q^*=10\) isosurfaces, forebody surface and gauge line. Step numbers in this atlas are local physical steps. An end-of-run mean-only checkpoint can be newer than the last wall export. The selected M1 and M3 frames are their last regular outputs, and M2-W1 uses step 8,000 throughout. M7/M8 are deliberately paired at step 500.

| Case and selected frame | Calculated heat flux at gauges 2 / 3 / 4 / 5 [kW/m²] | Four-gauge MAE [kW/m²] |
|---|---:|---:|
| CUBRC Run 2 | 250.85 / 325.42 / 300.56 / 241.81 | — |
| [M1](#m1) · S4,000 | 131.4 / 228.7 / 259.6 / 224.1 | 68.7 |
| [M2](#m2) · S10,000 | 80.0 / 119.8 / 152.6 / 104.4 | 165.5 |
| [M3](#m3) · S3,000 | 145.5 / 238.8 / 276.8 / 235.3 | 55.6 |
| [M4](#m4) · S10,000 | 105.5 / 135.3 / 172.6 / 117.9 | 146.8 |
| [M2-value-only](#m2-value-only) · S6,500 | 94.2 / 194.7 / 236.6 / 208.1 | 96.3 |
| [M2-W1](#m2-w1) · S8,000 | 84.7 / 185.3 / 206.6 / 208.1 | 108.5 |
| [M4-W1](#m4-w1) · S5,000 | 89.8 / 260.4 / 326.4 / 257.9 | 67.0 |
| [M5](#m5) · S5,000 | 224.6 / 276.0 / 300.9 / 216.0 | 25.5 |
| [M5-WMLES](#m5-wmles) · S5,000 | 225.2 / 275.9 / 299.9 / 215.1 | 25.6 |
| [M5-WMLES-RM9](#m5-wmles-rm9) · S5,000 | 222.3 / 280.2 / 285.2 / 201.5 | 32.4 |
| [M1-SYMLIM](#m1-symlim) · S4,000 | 141.5 / 229.1 / 256.9 / 228.8 | 65.6 |
| [M2-SYMLIM](#m2-symlim) · S5,000 | 133.2 / 209.7 / 200.2 / 187.5 | 97.0 |
| [MF1](#mf1) · S2,000 | 134.7 / 229.3 / 274.3 / 234.0 | 61.6 |
| [M7-NS-FU](#m7-ns-fu) · S500 | 85.1 / 355.1 / 431.3 / 373.8 | 114.5 |
| [M8-NS-FU](#m8-ns-fu) · S500 | 84.6 / 359.1 / 404.3 / 269.5 | 82.8 |

S denotes an accepted physical step and I a steady correction. For the full mesh the summary averages the two sides at each gauge before taking the mean absolute error.

## Reconstruction and dissipation

M1 and M3 use direct P1. M2 and M4 use P2/Q3. Each pair has an adaptive and a full-upwind member.

### M1

**SA-WMLES · P1 · AUSMPW+ / LLF · DES 0.1**

Starts from **Suppressed WMLES 3209**. Direct P1 control. The local A100 run stopped at step 4,202. Step 4,000 retains both wall and volume fields and gives a matched comparison with M1-SYMLIM.

**Step 4,000 · t = 40**. The line and surface both use the saved forebody flux.

![M1 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M1/symmetry.webp)

![M1 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M1/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M1 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M1/forebody.webp) | ![M1 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M1/gauges.png) |

### M2

**SA-WMLES · P2/Q3 · AUSMPW+ / LLF · DES 0.1**

Starts from **Suppressed WMLES 3209**. The original HQM_OPT P2 reference uses the older reconstruction boundary weights. It completed 10,000 steps on four N32 A100s. The windward meridian is particularly cold at this endpoint.

**Step 10,000 · t = 100**. The line and surface both use the saved forebody flux.

![M2 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2/symmetry.webp)

![M2 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M2 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2/forebody.webp) | ![M2 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2/gauges.png) |

### M3

**SA-WMLES · P1 · AUSMPW+ / LLF · full upwind**

Starts from **Suppressed WMLES 3209**. Changes M1’s main-flux dissipation to full upwind. The local run stopped at 3,011. Step 3,000 is its last complete wall and volume frame.

**Step 3,000 · t = 30**. The line and surface both use the saved forebody flux.

![M3 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M3/symmetry.webp)

![M3 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M3/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M3 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M3/forebody.webp) | ![M3 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M3/gauges.png) |

### M4

**SA-WMLES · P2/Q3 · AUSMPW+ / LLF · full upwind**

Starts from **Suppressed WMLES 3209**. The P2 counterpart of M3. Steps 10,000 of M2 and M4 are directly time matched. Full upwinding raises heating at all four sampled gauges in this pair.

**Step 10,000 · t = 100**. The line and surface both use the saved forebody flux.

![M4 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M4/symmetry.webp)

![M4 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M4/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M4 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M4/forebody.webp) | ![M4 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M4/gauges.png) |

## Boundary weights, W1 and the shock-local flux

These cases vary the reconstruction equations on boundary faces, derivative weights, shock-local solver and shielding. Only rows with matching settings elsewhere isolate a single change.

### M2-value-only

**SA-WMLES · P2/Q3 · AUSMPW+ / LLF · DES 0.1**

Starts from **Suppressed WMLES 3209**. All physical reconstruction boundary faces use the value term by default. Newer WBAP and inverse arithmetic also enter this executable. N32 stopped gracefully at 6,759. The selected 6,500 checkpoint and boundary came from the same accepted step.

**Step 6,500 · t = 65**. The line and surface both use the saved forebody flux.

![M2-value-only symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-value-only/symmetry.webp)

![M2-value-only oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-value-only/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M2-value-only upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-value-only/forebody.webp) | ![M2-value-only meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-value-only/gauges.png) |

### M2-W1

**SA-WMLES · P2/Q3 W1 · AUSMPW+ / LLF · DES 0.1**

Starts from **Suppressed WMLES 3209**. Manual derivative weights (1, 1/2, 1/12), value-only boundaries, eight RTX 4090 ranks. The accepted stop at 8,097 saved means. Step 8,000 is the last common volume, wall and restart frame. The change from four to eight rank-local AMG partitions also distinguishes this case from value-only M2.

**Step 8,000 · t = 80**. The line and surface both use the saved forebody flux.

![M2-W1 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-W1/symmetry.webp)

![M2-W1 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-W1/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M2-W1 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-W1/forebody.webp) | ![M2-W1 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-W1/gauges.png) |

### M4-W1

**SA-WMLES · P2/Q3 W1 · AUSMPW+ / LLF · full upwind**

Starts from **Suppressed WMLES 3209**. Retains M2-W1’s weights, eight-rank layout and value-only boundaries. It starts independently from the steady seed. The recovered terminal summary and both visualization outputs establish completion at 5,000.

**Step 5,000 · t = 50**. The line and surface both use the saved forebody flux.

![M4-W1 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M4-W1/symmetry.webp)

![M4-W1 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M4-W1/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M4-W1 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M4-W1/forebody.webp) | ![M4-W1 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M4-W1/gauges.png) |

### M5

**SA-IDDES · P2/Q3 · AUSMPW+ / HLLE · DES 0.1**

Starts from **Suppressed WMLES 3209**. Regular SA-IDDES and the HLLE shock-local flux enter together relative to value-only M2. The windward gauge improves, while the lower bow-shock cut has a pressure reversal inside its fully switched core.

**Step 5,000 · t = 50**. The line and surface both use the saved forebody flux.

![M5 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5/symmetry.webp)

![M5 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M5 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5/forebody.webp) | ![M5 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5/gauges.png) |

### M5-WMLES

**SA-WMLES · P2/Q3 · AUSMPW+ / HLLE · DES 0.1**

Starts from **Suppressed WMLES 3209**. Changes the M5 hybrid branch to WMLES. This cloud run uses eight RTX 4090s and an earlier executable than N32 M5. The t = 50 four-gauge predictions differ from M5 by at most 1.03 kW/m² at any gauge.

**Step 5,000 · t = 50**. The line and surface both use the saved forebody flux.

![M5-WMLES symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5-WMLES/symmetry.webp)

![M5-WMLES oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5-WMLES/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M5-WMLES upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5-WMLES/forebody.webp) | ![M5-WMLES meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5-WMLES/gauges.png) |

### M5-WMLES-RM9

**SA-WMLES · P2/Q3 · Roe M9 / HLLE · DES 0.1**

Starts from **Suppressed WMLES 3209**. The cloud pair uses identical seeds and allocation. This run changes the nonrotated main flux to Roe M9. Its recovered step-5,000 result brings gauge 2 to 222 kW/m², compared with 87 at the earlier step-1,500 readout. The duration of the comparison matters.

**Step 5,000 · t = 50**. The line and surface both use the saved forebody flux.

![M5-WMLES-RM9 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5-WMLES-RM9/symmetry.webp)

![M5-WMLES-RM9 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5-WMLES-RM9/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M5-WMLES-RM9 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5-WMLES-RM9/forebody.webp) | ![M5-WMLES-RM9 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M5-WMLES-RM9/gauges.png) |

## Mirrored limiter and full-domain controls

M1-SYMLIM and M2-SYMLIM add a reflected donor to the limiter. MF1 places a fluid neighbor across the former plane.

### M1-SYMLIM

**SA-WMLES · P1 · AUSMPW+ / LLF · DES 0.1**

Starts from **Suppressed WMLES 3209**. The slip-plane WBAP limiter includes a reflected donor at zone 22. At matched step 4,000, gauge 2 rises from 131.4 in M1 to 141.5 kW/m². The near-meridian strip remains visible.

**Step 4,000 · t = 40**. The line and surface both use the saved forebody flux.

![M1-SYMLIM symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M1-SYMLIM/symmetry.webp)

![M1-SYMLIM oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M1-SYMLIM/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M1-SYMLIM upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M1-SYMLIM/forebody.webp) | ![M1-SYMLIM meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M1-SYMLIM/gauges.png) |

### M2-SYMLIM

**SA-WMLES · P2/Q3 · AUSMPW+ / LLF · DES 0.1**

Starts from **Suppressed WMLES 3209**. The value-only P2 reconstruction uses symmetry-only mirrored WBAP and the shared limited P1 target. At matched step 5,000 the area-weighted strip is 17.4% cooler than the adjacent band.

**Step 5,000 · t = 50**. The line and surface both use the saved forebody flux.

![M2-SYMLIM symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-SYMLIM/symmetry.webp)

![M2-SYMLIM oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-SYMLIM/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M2-SYMLIM upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-SYMLIM/forebody.webp) | ![M2-SYMLIM meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M2-SYMLIM/gauges.png) |

### MF1

**Full domain · SA-WMLES · P1 · AUSMPW+ / LLF · DES 0.1**

Starts from **Reflected suppressed WMLES 3209**. The successful run used eight A100s on two N32 nodes and reached step 5,000. Step 2,000 is selected to match the oil-flow, first-cell temperature and shear analysis. Both physical sides of the internal meridian have their own flux trace.

**Step 2,000 · t = 20**. The gauge table averages the two sides at each station. The profile shows both traces.

![MF1 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF1/symmetry.webp)

![MF1 oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF1/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![MF1 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF1/forebody.webp) | ![MF1 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF1/gauges.png) |

## Five-equation NS with prescribed wall flux

M7 and M8 use the same sample rule and wall-column closure. The following frames compare them at the same physical time.

### M7-NS-FU

**NS + Sparse-5 Fu · P1 · Roe M9 / LLF · full upwind**

Starts from **ST3-LAM 2000**. Five-variable Navier–Stokes with a prescribed wall-column heat flux and tangential traction. This one-A100 run uses fixed-zero Fu. Its first four accepted steps reached every stage cap. The selected step 500 is an intermediate observation.

**Step 500 · t = 5**. The line and surface both use the saved forebody flux.

![M7-NS-FU symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M7-NS-FU/symmetry.webp)

![M7-NS-FU oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M7-NS-FU/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M7-NS-FU upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M7-NS-FU/forebody.webp) | ![M7-NS-FU meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M7-NS-FU/gauges.png) |

### M8-NS-FU

**NS + Sparse-5 Fu · P2/Q3 LVR · Roe M9 / LLF · full upwind**

Starts from **ST3-LAM 2000**. Retains M7’s restart, closure, shock flux and time integration, with two P2 sweeps on four N32 A100s. Heat and tangential traction replace the integrated modal wall contributions. Step 500 matches M7 and the donor-state replay.

**Step 500 · t = 5**. The line and surface both use the saved forebody flux.

![M8-NS-FU symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/symmetry.webp)

![M8-NS-FU oblique and top Q-star 10, colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/q10.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M8-NS-FU upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/forebody.webp) | ![M8-NS-FU meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/gauges.png) |

#### Near-wall rotation over the M8 forebody at step 1,000

At \(t=10\), alternating bands of positive and negative \(Q^*=Q D^2/U_\infty^2\) cross the upper forebody. Their signed contrast weakens with distance from the wall. The lower forebody is smoother away from its rim. The three cuts sample cell-centered \(Q^*\) along the local wall normal on the simulated half-domain.

![Wall-parallel signed Q cuts at h/D of 0.00015, 0.0005 and 0.0015](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/forebody-q-slices-1000.webp)

The upstream view includes isosurfaces within \(0.03D\) of the forebody. Color gives distance to the wall. The median distance of displayed surface vertices is \(0.00024D\) for \(Q^*=10\) and \(0.00020D\) for \(Q^*=40\). Cell values were averaged to vertices for isosurface extraction.

![Upstream views of the Q*=10 and 40 surfaces above the forebody](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/forebody-q-upstream-1000.webp)

The grazing view shows corrugated sheets following the capsule curvature at both thresholds, at true wall-normal scale. This instantaneous field does not establish distinct detached vortex cores or a causal link to the wall heat-flux bands.

![Oblique and grazing views of the near-wall Q isosurfaces](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/forebody-q-angles-1000.webp)

## M7 and M8 at matched step 2,000

Both runs started from ST3-LAM and have reached \(t=20\). The four interior CUBRC gauges are listed in increasing meridian coordinate. Heat flux is the signed saved wall-face energy flux into the forebody, in kW/m². Both outer gauges remain unpaired.

| Case | Gauge 2 | Gauge 3 | Gauge 4 | Gauge 5 | Mean absolute error |
|---|---:|---:|---:|---:|---:|
| CUBRC Run 2 | 250.8 | 325.4 | 300.6 | 241.8 | — |
| M7-NS-FU | 84.6 | 310.7 | 383.2 | 406.2 | 107.0 |
| M8-NS-FU | 96.1 | 350.0 | 81.1 | 657.3 | 203.6 |

M8 gives 81.1 kW/m² at gauge 4 and 657.3 at gauge 5. Its four-gauge error has grown from 82.8 at step 500 to 203.6 at step 2,000. These are instantaneous loads.

### M7-NS-FU · step 2,000

![M7-NS-FU · Symmetry-plane Mach, pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M7-NS-FU/S2000/symmetry.webp)

![M7-NS-FU · Oblique and top Q*=10 surfaces colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M7-NS-FU/S2000/q10.webp)

![M7-NS-FU · Saved forebody wall heat flux](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M7-NS-FU/S2000/forebody.webp)

![M7-NS-FU · Meridian heat flux against CUBRC](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M7-NS-FU/S2000/gauges.png)


### M8-NS-FU · step 2,000

![M8-NS-FU · Symmetry-plane Mach, pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/S2000/symmetry.webp)

![M8-NS-FU · Oblique and top Q*=10 surfaces colored by speed](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/S2000/q10.webp)

![M8-NS-FU · Saved forebody wall heat flux](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/S2000/forebody.webp)

![M8-NS-FU · Meridian heat flux against CUBRC](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/S2000/gauges.png)

On the M8 upper forebody the near-wall bands persist. The median displayed surface-vertex distances from the forebody are \(0.00026D\) at \(Q^*=10\) and \(0.00020D\) at \(Q^*=40\). The oblique and grazing views retain the true wall-normal scale.

![M8 signed Q at three heights above the wall](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/S2000/forebody-q-slices.webp)

![M8 near-wall Q structures at step 2,000](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M8-NS-FU/S2000/forebody-q-angles.webp)
