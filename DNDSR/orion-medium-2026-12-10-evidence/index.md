---
title: "How to audit the Orion atlas"
slug: orion-medium-2026-12-10-evidence
date: 2026-12-11T00:00:00+08:00
type: post
draft: false
description: "Download the case ledger, numerical settings, paired timings, gauge values and checksums behind the Orion Medium-mesh study."
categories: ["DNDSR"]
tags: ["Orion", "CFD", "Cauchy", "LVR", "WMLES"]
math: true
---

[Overview](../orion-medium-2026-12-10/) · [Performance](../orion-medium-2026-12-10-performance/) · [Transient cases](../orion-medium-2026-12-10-transient/) · [Steady cases](../orion-medium-2026-12-10-steady/) · **Evidence and data**

[Report](../orion-medium-2026-12-10/) · [Transient atlas](../orion-medium-2026-12-10-transient/) · [Steady atlas](../orion-medium-2026-12-10-steady/) · [Performance](../orion-medium-2026-12-10-performance/)

The inventory covers 40 named cases and controls. Each entry points to one frame throughout. Four entries use the complete MF domain. The 15 transient entries include both oblique and top views of the same three-dimensional isosurface. The 25 steady entries use the saved correction stated in the title.

| Record | What it identifies |
|---|---|
| [Case ledger](data/cases.csv) | Source manifest, saved correction or step, restart, numerical setup, volume or checkpoint hash, wall flux hash and configuration hash |
| [Configuration extracts](data/settings.json) | Numerical controls from the resolved configuration when retained, or the case input indicated in the source field. Input files can inherit defaults. |
| [Gauge reductions](data/gauges.csv) | Four paired experimental locations with dimensional heat flux in kW/m² and their mean absolute error, by case and physical side |
| [Field checks](data/field_checks.json) | Cell count, cut size, forebody extrema where available, and the isosurface size and interpolation check for each transient |
| [Image inventory](data/assets.csv) | Frame, view, dimensions, encoded size, and SHA-256 of every case figure, comparison and performance illustration |
| [Exploratory figure sources](data/illustrations.csv) | Original figure path and SHA-256 for the nine exploratory comparisons and three performance illustrations |
| [Cloud recovery](data/cloud_recovery.csv) | Terminal fields, shared mesh sidecars, case and build records, and the older five objects preserved locally before Tencent cleanup |
| [MF section](data/mf_section.json) | Source volumes and exact VTK row selection for the two correction-8,000 full-domain steady sections |
| [Benchmark receipts](data/benchmarks.csv) | Paired times, hardware, order, URL at the measured plan revision and source SHA-256 |

The half mesh has 7,028,611 volume cells and the full mesh has 14,057,222. Accepted-state recovery from native checkpoints maps each row to its persistent cell ID. The field checks cover the resulting volume counts, every displayed symmetry cut and all 15 transient isosurfaces. Their largest absolute interpolation discrepancy from \(Q^*=10\) is 0.002102. This discrepancy is an interpolation check on the exported surface. It does not measure physical uncertainty.

There are 44 physical meridian traces. Two traces come from each full-domain case. Gauges 2–5 use the simulated real wall face whose symmetry edge contains the gauge coordinate. The two outer gauges fall outside the sampled intervals. The historical M-seed-WMLES field at correction 3,209 retained its cell means only, so its heat estimate uses the first gas cell and is labeled in both plots. Its wall hash in the ledger identifies that checkpoint. The other 39 entries use the saved physical wall flux.

The atlas and comparisons contain 147 checked raster files totaling 9,410,596 bytes (8.97 MiB). Scientific color fields are encoded in WebP for display. The meridian profiles retain lossless PNG, and the tabulated values retain the reduction precision. The repository contains the figures and compact reductions. Raw solver outputs remain in the simulation archive. In the ledger, `DNDSR/` refers to the DNDSR checkout and `DNDSR_recv/` refers to the received Orion archive under `~/ssd1`.

The two full-domain correction-8,000 sections use the exact same 145,986 VTK parent-cell indices. Across both continuations and the correction-6,000 LLF geometry, the decoded point coordinates, connectivity, offsets and cell types have identical SHA-256 digests. For IDDES, the remote row extraction and the local full-volume VTK slice agree exactly for Mach, pressure and temperature. [Section and geometry checks](data/mf_section.json)

## Executables in the main transient comparisons

| Comparison | Build evidence |
|---|---|
| Original M1–M4 | The steady seed supplies identical cell means. M1 and M3 used local revision `00555b1e`. M2 and M4 used the same N32 binary, SHA-256 `877d0b4523a34914c1232c6cac9744797b281f6b9a41a622a8242be58c60be7f`. |
| M2-value-only | The deployed executable was based on `c1f2ba15` with a local device-descriptor const-reference patch. Its SHA-256 was `2b5ea5d377904edacf7a4198d5ab1cc14b842be104393c5e04ab28803f7a75ba`. |
| Four recovered cloud W1/WMLES runs | The build receipt names source archive `b4475a89`, without embedded Git metadata, and executable SHA-256 `4b27e5620dff972ff6026468ead30bee0c811ef9cae7eed9f77cdd2c36608a3a`. The recovered case inputs distinguish derivative weights, dissipation, shielding and main flux. |
| M5 and M2-SYMLIM on N32 | M5 was built from `95c80b17` and M2-SYMLIM from `d9a5175d`. They use different numerical controls, even when both sample the same physical time. |
| M8-NS-FU | The P2 wall-flux extension was present in the four-rank N32 executable, SHA-256 `5a3075e0cf681213a759da68fa09e0fe5f8fa1297a522f28076b6c750dd8a5ae`. |


The [figure collection](https://github.com/harryzhou2000/resources-0/tree/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10) follows the paths in the image inventory. The timing and gauge records above are public downloads. Some original plan references require repository access.

The [11 December frame records](data/dec11_frames.json) identify the checkpoints, saved boundary fluxes, gauge readings and figure checksums for the update. The earlier inventories describe the original atlas.
