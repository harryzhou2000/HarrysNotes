---
title: "Steady starts, flux controls and wall-column experiments"
slug: orion-medium-2026-12-10-steady
date: 2026-12-11T00:00:00+08:00
type: post
draft: false
description: "Twenty-five steady controls show how the startup, domain, flux and wall model affect stagnation and surface heating."
categories: ["DNDSR"]
tags: ["Orion", "CFD", "Cauchy", "LVR", "WMLES"]
math: true
---

[Overview](../orion-medium-2026-12-10/) · [Performance](../orion-medium-2026-12-10-performance/) · [Transient cases](../orion-medium-2026-12-10-transient/) · **Steady cases** · [Evidence and data](../orion-medium-2026-12-10-evidence/)

[Study and interpretation](../orion-medium-2026-12-10/) · [Kernel performance](../orion-medium-2026-12-10-performance/) · [Transient cases](../orion-medium-2026-12-10-transient/)

Every correction count below is measured from the listed restart. A steady correction is an implicit pseudo-time update. Reaching the cap, or writing a final state, establishes which iterate was measured. It does not establish steady convergence. Surface colors are the signed energy flux into the wall, displayed on a common clipped range. The initial WMLES seed is the one case with a first-cell estimate. The corresponding plotted data are explicitly labeled.

The groups below trace the attachment split, the sensitivity of forebody heating to turbulence closure, and the accuracy of reducing a wall-normal column to five samples. Comparing equal numbers of new corrections is most informative for cases with a common restart.

| Case and selected frame | Calculated heat flux at gauges 2 / 3 / 4 / 5 [kW/m²] | Four-gauge MAE [kW/m²] |
|---|---:|---:|
| CUBRC Run 2 | 250.85 / 325.42 / 300.56 / 241.81 | — |
| [M-seed-IDDES](#m-seed-iddes) · I8,079 | 433.2 / 429.9 / 447.4 / 370.6 | 140.6 |
| [M-seed-WMLES](#m-seed-wmles) · I3,209 | 264.9 / 283.0 / 328.3 / 283.9 | 31.6 |
| [M-LLF](#m-llf) · I6,000 | 946.5 / 874.4 / 807.2 / 632.5 | 535.5 |
| [MF-LLF](#mf-llf) · I6,000 | 1213.2 / 885.4 / 799.0 / 726.4 | 626.3 |
| [M-IDDES-scalar](#m-iddes-scalar) · I4,000 | 248.9 / 271.5 / 320.3 / 279.7 | 28.4 |
| [M-IDDES-physical](#m-iddes-physical) · I4,000 | 243.8 / 270.5 / 319.8 / 273.7 | 28.3 |
| [MF-IDDES](#mf-iddes) · I8,000 | 134.4 / 235.3 / 274.5 / 242.3 | 58.3 |
| [MF-SA](#mf-sa) · I8,000 | 132.9 / 220.3 / 269.5 / 237.8 | 64.5 |
| [M-ST1](#m-st1) · I6,000 | 444.1 / 466.8 / 487.9 / 393.1 | 168.3 |
| [M-ST2](#m-st2) · I6,000 | 168.1 / 236.4 / 286.5 / 248.8 | 48.2 |
| [M-ST3](#m-st3) · I6,000 | 166.5 / 258.8 / 291.9 / 252.9 | 42.7 |
| [M-ST3-1](#m-st3-1) · I8,000 | 165.4 / 242.2 / 272.3 / 228.1 | 52.6 |
| [M-KO-ST4](#m-ko-st4) · I8,000 | 163.5 / 129.2 / 174.4 / 149.4 | 125.5 |
| [KO-ST4-RANS](#ko-st4-rans) · I2,000 | 178.4 / 187.5 / 153.0 / 112.4 | 121.8 |
| [KO-ST4-TU01](#ko-st4-tu01) · I2,000 | 177.4 / 187.5 / 153.0 / 112.4 | 122.1 |
| [ST3-CAC](#st3-cac) · I2,000 | 181.5 / 272.1 / 310.4 / 271.3 | 40.5 |
| [ST3-LAM](#st3-lam) · I2,000 | 176.5 / 187.6 / 153.0 / 110.4 | 122.8 |
| [ST3-LAM-WM1](#st3-lam-wm1) · I2,000 | 139.8 / 361.2 / 426.9 / 368.8 | 100.0 |
| [ST3-LAM-WM1-donor](#st3-lam-wm1-donor) · I2,000 | 116.4 / 361.2 / 426.9 / 368.8 | 105.9 |
| [ST3-LAM-WM1-sparse5](#st3-lam-wm1-sparse5) · I2,000 | 164.6 / 361.2 / 426.9 / 368.8 | 93.8 |
| [ST3-LAM-WM1-sparse5-sampled](#st3-lam-wm1-sparse5-sampled) · I2,000 | 164.2 / 361.2 / 426.9 / 368.8 | 93.9 |
| [ST3-LAM-WM1-sparse5-first-valid](#st3-lam-wm1-sparse5-first-valid) · I2,000 | 161.8 / 361.2 / 426.9 / 368.8 | 94.5 |
| [WM1-mixed-dense](#wm1-mixed-dense) · I2,000 | 211.7 / 383.0 / 448.8 / 387.4 | 97.6 |
| [WM1-mixed-sparse5](#wm1-mixed-sparse5) · I2,000 | 225.1 / 383.0 / 448.8 / 387.4 | 94.3 |
| [WM1-Fu-sparse5](#wm1-fu-sparse5) · I2,000 | 87.8 / 361.1 / 426.9 / 368.8 | 113.0 |

S denotes an accepted physical step and I a steady correction. For the full mesh the summary averages the two sides at each gauge before taking the mean absolute error.

## Building the original transient seed

The half-domain precursor evolved from freestream, changed shielding, and supplied the cell means used to initialize the first Medium transients.

### M-seed-IDDES

**P1 · SA-IDDES · AUSMPW+ / LLF**

Starts from **Uniform freestream**. Initial Medium steady field, using full upwinding and pseudo-CFL 0.1 rising to 2. The run stopped at 8,091. The field at 8,079 includes a saved wall flux and the volume visualization.

**Correction 8,079**. The line and surface both use the saved forebody flux.

![M-seed-IDDES symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-seed-IDDES/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-seed-IDDES upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-seed-IDDES/forebody.webp) | ![M-seed-IDDES meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-seed-IDDES/gauges.png) |

### M-seed-WMLES

**P1 · SA-WMLES · AUSMPW+ / LLF**

Starts from **M seed IDDES 8091**. Constant pseudo-CFL 2. This unsuppressed trial at 3,209 supplied the common transient seed. The map and gauge line estimate heat from the first gas cell and wall-normal spacing. At correction 8,079 of the precursor this method gave a forebody mean 372.3 versus 377.4 kW/m² from the saved flux.

**Correction 3,209**. Heat is estimated from the first gas cell at each wall face.

![M-seed-WMLES symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-seed-WMLES/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-seed-WMLES upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-seed-WMLES/forebody.webp) | ![M-seed-WMLES meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-seed-WMLES/gauges.png) |

## Startup, domain and boundary Jacobian

The LLF pair starts independently from freestream. The following controls compare the domain and the boundary linearization.

### M-LLF

**Half domain · P1 · SA-RANS · full LLF**

Starts from **Uniform freestream**. Reference half-domain startup with a slow CFL ramp. Compare to the full-domain startup at the same correction. Its very high heat flux at 6,000 is an evolving artificial-time state. The ST experiments later restart correction 8,000.

**Correction 6,000**. The line and surface both use the saved forebody flux.

![M-LLF symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-LLF/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-LLF upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-LLF/forebody.webp) | ![M-LLF meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-LLF/gauges.png) |

### MF-LLF

**Full domain · P1 · SA-RANS · full LLF**

Starts from **Uniform freestream**. Full-domain startup has no inherited mirrored flow. The meridian is internal from initialization. Its single attachment at correction 6,000 provides an independent control for the split in MF1.

**Correction 6,000**. The gauge table averages the two sides at each station. The profile shows both traces.

![MF-LLF symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-LLF/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![MF-LLF upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-LLF/forebody.webp) | ![MF-LLF meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-LLF/gauges.png) |

### M-IDDES-scalar

**Half domain · P1 · SA-IDDES · AUSMPW+ / LLF**

Starts from **M seed IDDES 8091**. Regular IDDES continuation with the Euler-scalar boundary Jacobian at constant CFL 2. Compare with the next entry at the same 4,000 corrections from the identical field.

**Correction 4,000**. The line and surface both use the saved forebody flux.

![M-IDDES-scalar symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-IDDES-scalar/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-IDDES-scalar upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-IDDES-scalar/forebody.webp) | ![M-IDDES-scalar meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-IDDES-scalar/gauges.png) |

### M-IDDES-physical

**Half domain · P1 · SA-IDDES · AUSMPW+ / LLF**

Starts from **M seed IDDES 8091**. Uses the physical boundary Jacobian. Gauge readings stay within 6.1 kW/m² of the Euler-scalar continuation at this correction, and the off-meridian source remains.

**Correction 4,000**. The line and surface both use the saved forebody flux.

![M-IDDES-physical symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-IDDES-physical/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-IDDES-physical upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-IDDES-physical/forebody.webp) | ![M-IDDES-physical meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-IDDES-physical/gauges.png) |

### MF-IDDES

**Full domain · P1 · SA-IDDES · AUSMPW+ / LLF**

Starts from **MF-LLF 10000**. Regular IDDES with the Euler-scalar boundary Jacobian at CFL 2. At 8,000 corrections the upper forebody meridian averages 2.33% cooler than its immediate flank.

**Correction 8,000**. The gauge table averages the two sides at each station. The profile shows both traces.

![MF-IDDES symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-IDDES/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![MF-IDDES upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-IDDES/forebody.webp) | ![MF-IDDES meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-IDDES/gauges.png) |

### MF-SA

**Full domain · P1 · SA-RANS · AUSMPW+ / LLF**

Starts from **MF-LLF 10000**. Retains full SA and uses the physical boundary Jacobian at CFL 2. Its upper forebody deficit is 2.38% at 8,000. The close source pair is only 0.0088D apart and a source-to-saddle distance is below one local face spacing.

**Correction 8,000**. The gauge table averages the two sides at each station. The profile shows both traces.

![MF-SA symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-SA/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![MF-SA upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-SA/forebody.webp) | ![MF-SA meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/MF-SA/gauges.png) |

## Changing the flux or the SA branch

ST1, ST2 and ST3 all continue the same LLF correction 8,000. ST3-1 changes the shielding after 6,000 more corrections.

### M-ST1

**P1 · SA-IDDES · full LLF**

Starts from **M-LLF 8000**. Closure-only change from the half-domain LLF startup. Its near-stagnation meridian remains cooler than its flank. This run eventually stopped gracefully at correction 9,287.

**Correction 6,000**. The line and surface both use the saved forebody flux.

![M-ST1 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST1/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-ST1 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST1/forebody.webp) | ![M-ST1 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST1/gauges.png) |

### M-ST2

**P1 · SA-RANS · Roe M9 / LLF**

Starts from **M-LLF 8000**. Retains the startup’s RANS closure while changing the flux. Its off-edge attachment and saddle at 6,000 closely match ST3.

**Correction 6,000**. The line and surface both use the saved forebody flux.

![M-ST2 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST2/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-ST2 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST2/forebody.webp) | ![M-ST2 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST2/gauges.png) |

### M-ST3

**P1 · SA-IDDES · Roe M9 / LLF**

Starts from **M-LLF 8000**. Combines the ST1 closure with the ST2 flux. Its correction-6,000 state is the seed for ST3-1. The near-stagnation contrast has changed sign relative to ST1.

**Correction 6,000**. The line and surface both use the saved forebody flux.

![M-ST3 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-ST3 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3/forebody.webp) | ![M-ST3 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3/gauges.png) |

### M-ST3-1

**P1 · SA-WMLES · Roe M9 / LLF**

Starts from **M-ST3 6000**. Switches the SA hybrid branch. At 8,000 new corrections the strongest reported meridian deficit is 6.0% at \(y/D=-0.4375\). The positive-y off-meridian trough is much deeper than the meridian-to-nearest-band statistic.

**Correction 8,000**. The line and surface both use the saved forebody flux.

![M-ST3-1 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3-1/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-ST3-1 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3-1/forebody.webp) | ![M-ST3-1 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3-1/gauges.png) |

## Turbulence-model and molecular controls

These runs preserve the starting five flow means. SST adds two transported turbulence variables. The molecular control removes turbulence transport.

### M-KO-ST4

**P1 · SST-IDDES · Roe M9 / LLF**

Starts from **M-LLF 8000 flow + uniform SST**. Preserves the five flow means, then initializes specific k and omega uniformly at the analytic far-field values 2.1904×10⁻¹⁰ and 0.026212 in solver units. Heating remains well below SA-IDDES over much of the meridian.

**Correction 8,000**. The line and surface both use the saved forebody flux.

![M-KO-ST4 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-KO-ST4/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![M-KO-ST4 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-KO-ST4/forebody.webp) | ![M-KO-ST4 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/M-KO-ST4/gauges.png) |

### KO-ST4-RANS

**P1 · SST-RANS · Roe M9 / LLF**

Starts from **Same KO-ST4 seed**. Large DES scale selects the RANS destruction length. At 2,000 corrections the forebody mean is 144.61 kW/m², versus 144.63 for baseline SST-IDDES at the same correction.

**Correction 2,000**. The line and surface both use the saved forebody flux.

![KO-ST4-RANS symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/KO-ST4-RANS/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![KO-ST4-RANS upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/KO-ST4-RANS/forebody.webp) | ![KO-ST4-RANS meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/KO-ST4-RANS/gauges.png) |

### KO-ST4-TU01

**P1 · SST-IDDES · Roe M9 / LLF**

Starts from **Same KO-ST4 seed**. Prescribes inflow intensity 0.1% and eddy-to-molecular viscosity ratio 1 while retaining the original initial state. Upstream sampled intensity rises, but the forebody mean changes only from 144.63 to 144.62 kW/m² at 2,000.

**Correction 2,000**. The line and surface both use the saved forebody flux.

![KO-ST4-TU01 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/KO-ST4-TU01/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![KO-ST4-TU01 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/KO-ST4-TU01/forebody.webp) | ![KO-ST4-TU01 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/KO-ST4-TU01/gauges.png) |

### ST3-CAC

**P1 · SA-IDDES, Catris–Aupoix · Roe M9 / LLF**

Starts from **M-LLF 8000**. The density correction in conservative SA diffusion lowers the forebody mean from 273.40 to 270.55 kW/m² relative to ST3 at 2,000. Gauge MAE changes from 41.16 to 40.51 kW/m².

**Correction 2,000**. The line and surface both use the saved forebody flux.

![ST3-CAC symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-CAC/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![ST3-CAC upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-CAC/forebody.webp) | ![ST3-CAC meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-CAC/gauges.png) |

### ST3-LAM

**P1 · molecular NS · Roe M9 / LLF**

Starts from **M-LLF 8000 flow only**. Removing turbulence transport leaves a forebody mean of 142.49 kW/m² at 2,000 corrections, close to the SST controls. This five-conservative-variable state is the seed of the wall-column program, including M7 and M8.

**Correction 2,000**. The line and surface both use the saved forebody flux.

![ST3-LAM symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![ST3-LAM upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM/forebody.webp) | ![ST3-LAM meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM/gauges.png) |

## Station selection and pressure screening

Each of these experimental columns starts from the same molecular flow field.

### ST3-LAM-WM1

**P1 NS · dense equilibrium column**

Starts from **ST3-LAM 2000**. Initial dense semi-local equilibrium treatment. The archived ray table is expensive to scan and the screening leaves a sizable afterbody area on the resolved fallback.

**Correction 2,000**. The line and surface both use the saved forebody flux.

![ST3-LAM-WM1 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![ST3-LAM-WM1 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1/forebody.webp) | ![ST3-LAM-WM1 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1/gauges.png) |

### ST3-LAM-WM1-donor

**P1 NS · dense donor reduction**

Starts from **ST3-LAM 2000**. A donor summarizes intervals before exchanging results with the wall owner. The 2,000-correction dense case gives a 388.61 kW/m² forebody area mean.

**Correction 2,000**. The line and surface both use the saved forebody flux.

![ST3-LAM-WM1-donor symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-donor/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![ST3-LAM-WM1-donor upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-donor/forebody.webp) | ![ST3-LAM-WM1-donor meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-donor/gauges.png) |

### ST3-LAM-WM1-sparse5

**P1 NS · five stations, dense pressure information**

Starts from **ST3-LAM 2000**. Caps matching choices at five per ray. The pressure check can still inspect intermediate cells. The 2,000-correction forebody mean is 388.26 kW/m².

**Correction 2,000**. The line and surface both use the saved forebody flux.

![ST3-LAM-WM1-sparse5 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![ST3-LAM-WM1-sparse5 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5/forebody.webp) | ![ST3-LAM-WM1-sparse5 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5/gauges.png) |

### ST3-LAM-WM1-sparse5-sampled

**P1 NS · five stations and sampled pressure**

Starts from **ST3-LAM 2000**. Only the sparse samples enter the pressure check. The afterbody develops isolated extreme signed fluxes, with 0.040% of area below −100 kW/m² at the saved frame.

**Correction 2,000**. The line and surface both use the saved forebody flux.

![ST3-LAM-WM1-sparse5-sampled symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5-sampled/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![ST3-LAM-WM1-sparse5-sampled upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5-sampled/forebody.webp) | ![ST3-LAM-WM1-sparse5-sampled meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5-sampled/gauges.png) |

### ST3-LAM-WM1-sparse5-first-valid

**P1 NS · first converged equilibrium column**

Starts from **ST3-LAM 2000**. Removes the equilibrium-violation screen. The fraction of afterbody modeled area increases from 69.58% in sampled-pressure to 78.89%, while the most negative afterbody heat changes from −2,561 to −46 kW/m².

**Correction 2,000**. The line and surface both use the saved forebody flux.

![ST3-LAM-WM1-sparse5-first-valid symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5-first-valid/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![ST3-LAM-WM1-sparse5-first-valid upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5-first-valid/forebody.webp) | ![ST3-LAM-WM1-sparse5-first-valid meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/ST3-LAM-WM1-sparse5-first-valid/gauges.png) |

## Mixed and fixed-zero wall closures

The final group compares dense and Sparse-5 sampling and the effect of forcing equilibrium at the preferred station.

### WM1-mixed-dense

**P1 NS · dense mixed column**

Starts from **ST3-LAM 2000**. Instantaneous non-equilibrium weight, zero laminar weight, regional station range and no cumulative pressure screen. The first-cell molecular estimate supplies the remaining flux weight.

**Correction 2,000**. The line and surface both use the saved forebody flux.

![WM1-mixed-dense symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-mixed-dense/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![WM1-mixed-dense upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-mixed-dense/forebody.webp) | ![WM1-mixed-dense meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-mixed-dense/gauges.png) |

### WM1-mixed-sparse5

**P1 NS · Sparse-5 mixed column**

Starts from **ST3-LAM 2000**. Uses the same forced and equilibrium balances at a reduced set of matching stations. The three gauges away from the windward location agree with dense mixed within 0.07 kW/m².

**Correction 2,000**. The line and surface both use the saved forebody flux.

![WM1-mixed-sparse5 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-mixed-sparse5/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![WM1-mixed-sparse5 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-mixed-sparse5/forebody.webp) | ![WM1-mixed-sparse5 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-mixed-sparse5/gauges.png) |

### WM1-Fu-sparse5

**P1 NS · Sparse-5 equilibrium column**

Starts from **ST3-LAM 2000**. Fixes both blend weights to zero and chooses one preferred matching station. Windward heating falls to 87.78 kW/m². This steady control and the M7 transient use the same closure and independent starts from ST3-LAM.

**Correction 2,000**. The line and surface both use the saved forebody flux.

![WM1-Fu-sparse5 symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-Fu-sparse5/symmetry.webp)

| Forebody heat flux | Meridian and experimental gauges |
|---|---|
| ![WM1-Fu-sparse5 upstream forebody heat map](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-Fu-sparse5/forebody.webp) | ![WM1-Fu-sparse5 meridian heat profile and six experimental gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/WM1-Fu-sparse5/gauges.png) |

## M-ST3-HLL at the 10,000-correction cap

M-ST3-HLL restarted from the full-LLF correction-8,000 field on the Medium half mesh. It uses direct P1, SA-IDDES and full-upwind non-rotated Roe M9. Its pressure-ratio switch blends toward HLL between ratios 1.05 and 2. The M-ST3 reference uses LLF in that switch. The reference used one GPU and HLL used two, which also changes the rank-local AMG solves at a fixed correction count. The HLL run saved correction 10,000 with a relative density residual of 0.06925 against a target of \(10^{-5}\). Slurm recorded exit 2 after the capped solve.

At equal correction counts, the forebody area mean rises from 261.5 (LLF) to 266.8 kW/m² (HLL). The largest difference among the gauges is at gauge 2. It rises by 30.2 kW/m² and remains below the measured 250.8 kW/m².

| Case | Gauge 2 | Gauge 3 | Gauge 4 | Gauge 5 | Mean absolute error |
|---|---:|---:|---:|---:|---:|
| CUBRC Run 2 | 250.8 | 325.4 | 300.6 | 241.8 | — |
| M-ST3 · LLF | 168.5 | 246.8 | 280.3 | 238.4 | 46.1 |
| M-ST3-HLL | 198.7 | 253.1 | 284.2 | 244.7 | 35.9 |

The two maps share the 180–360 kW/m² range. The difference uses HLL minus LLF on matched physical wall faces.

![M-ST3-HLL symmetry-plane Mach, normalized pressure and temperature](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3-HLL/C10000/symmetry.webp)

![Matched forebody maps at correction 10,000](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3-HLL/C10000/forebody_180_360.webp)

![Wall-face heating difference at correction 10,000](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3-HLL/C10000/difference.webp)

![Matched meridian profiles and CUBRC gauges](https://raw.githubusercontent.com/harryzhou2000/resources-0/b3877eb8c280f1590a6a92eaa8023b057fd308d5/2026/orion-medium-synthesis-2026-12-10/figures/M-ST3-HLL/C10000/meridian.webp)
