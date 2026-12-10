---
title: "Where the Orion solver got faster"
slug: orion-medium-2026-12-10-performance
date: 2026-12-11T00:00:00+08:00
type: post
draft: false
description: "Paired GPU and CPU measurements, full nonlinear-update timelines and production rates for the Orion campaign."
categories: ["DNDSR"]
tags: ["Orion", "CFD", "Cauchy", "LVR", "WMLES"]
math: true
---

[Overview](../orion-medium-2026-12-10/) · **Performance** · [Transient cases](../orion-medium-2026-12-10-transient/) · [Steady cases](../orion-medium-2026-12-10-steady/) · [Evidence and data](../orion-medium-2026-12-10-evidence/)

[Study overview](../orion-medium-2026-12-10/) · [Transient fields](../orion-medium-2026-12-10-transient/) · [Steady fields](../orion-medium-2026-12-10-steady/)

A nonlinear update reconstructs the solution, evaluates the face and cell residuals, assembles an approximate mean-flow Jacobian, and applies a rank-local multigrid solver. A physical ESDIRK step makes several of these updates in each implicit stage. Kernel time, update time and time to an accepted step therefore answer different questions.

## Controlled GPU measurements

Most optimization trials used the 3,350,561-cell **Small** Orion mesh, one A100 PCIe 80 GB, one MPI rank and a saved transient state. The principal replays prescribe 11 corrections in each of three stages and two AMG V-cycles per correction. This fixes the amount of work even when arithmetic rounding changes the residual. The active test has five flow variables plus SA. The later **Medium** pilot checks whether the gains carry to 7,028,611 cells. Each row compares its own baseline and selected version. Timings across rows use different executables or run conditions.

| Paired change | Direct P1, s/update | P2/Q3, s/update | Update time saved, P1 / P2 |
|---|---:|---:|---:|
| 62-8 · less metadata and positivity work, tuned launch sizes | 0.50733 → 0.46899 | 1.32365 → 1.03508 | 7.56% / 21.80% |
| 62-9 · fixed-width gradient accesses | 0.467970 → 0.464038 | 1.035345 → 1.029584 | 0.84% / 0.53% |
| 62-10 · staged face data and fused WBAP, Barth and gradient positivity | 0.54004 → 0.47331 | 1.10302 → 1.04054 | 12.36% / 5.66% |
| 62-10 · matrix-free characteristics evaluated inside the consumer | 0.44944 → 0.44198 | 1.02069 → 1.01209 | 1.66% / 0.84% |
| 62-11 · integrated face RHS, frozen Jacobian and AMG | 0.44271–0.44307 → 0.36082–0.36105 | 1.00909–1.00952 → 0.88178–0.88434 | ≈18.5% / ≈12.5% |
| 62-13 · original build to compact indices, mirroring off | 0.34796–0.34967 → 0.34627–0.34646 | 0.84399–0.84412 → 0.84101–0.84206 | 0.70% / 0.30% |
| 62-8 · **Medium**, steady P1 fixed-work scale check | 1.032879 → 0.947713 | — | 8.25% / — |

Each range spans measured run medians. “Time saved” divides the difference by the baseline time. Throughput gain divides baseline time by selected time. The source revision and timing receipts are recorded with each comparison. [Paired measurements](../orion-medium-2026-12-10-evidence/data/benchmarks.csv)

**What changed in the operators.** The 62-8 P2 kernel stages a smaller face descriptor and uses a 256-thread face-residual block. Modal positivity uses a 512-thread block. Direct P1 stops repeating an admissibility evaluation. The six conservative means match exactly on the accepted fixed-work comparisons, including the Medium run. The P2 accepted-step time falls from 50.95 to 40.49 s. Fixed component bounds in 62-9 help the compiler reduce gradient memory traffic. Other candidate mappings and double buffering were slower in the complete update. [62-8 measurements](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/reports/62-8-orion-cuda-paths.md) · [62-9 paired trials](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/reports/62-9-orion-sol-optimization.md)

In 62-10, eight CUDA threads cooperate on a cell, sharing face data through WBAP, Barth and the final positivity scaling. Neighbors still need one another’s raw gradients, so the raw-gradient halo exchange precedes WBAP. The dense fusion matches its reference fields and non-timing histories exactly. For a calorically perfect gas, five-, six- and seven-component matrix-free paths can apply the characteristic transformation from local scalars. Moving their preparation into the CUDA consumer saves **1.55 GiB** in the measured run. The terminal LVR gate and polynomial flux initialization also lost two launches per update, with little change in total wall time from those two deletions alone. CPU uses staged matrix-free limiting. [Fusion and routing](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/reports/62-10-cauchy-kernel-fusion.md) · [Inline characteristic measurements](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/experiments/62-10-kernel-fusion/inline-characteristics-20261201/REPORT.md)

The largest later P1 gain came from doing less work in several expensive operators. The face residual reuses reconstructed values and repeated Riemann divisors. P2 gives each warp a face for the nine-mode staging path. The frozen Jacobian reuses point data across off-diagonal block entries and stages the next neighbor. Representative profiled assembly fell from about **67 to 26 ms**. On the finest AMG level, ordered gather for \(RAP\) (restriction × matrix × prolongation) reduced one refresh from **14.865 to 6.392 ms**. The guarded diagonal inverse fell from **2.668 to 2.219 ms** in the retained capture. The isolated production face-residual gains were about **1.039× for P1** and **1.041× for P2**. The integrated 62-11 update throughput gains were **1.227× and 1.143×**. The corresponding accepted physical steps fell from 18.06–18.12 to 15.46–15.48 s, and from 39.12–39.16 to 34.85–34.91 s. [Integrated profiles and fixed-input checks](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/reports/62-11-cauchy-rhs-jacobian-amg.md)

![Final 62-11 direct P1 nonlinear update timeline](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/performance/p1-timeline.webp)

![Final 62-11 P2/Q3 nonlinear update timeline](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/performance/p2-timeline.webp)

| Time within the profiled update | P1, ms | P2/Q3, ms |
|---|---:|---:|
| Produce gradients and limit them | 56.51 | 56.82 |
| LVR preparation, variational reconstruction, face traces and polynomial positivity | 0.13 | 169.60 |
| Evaluate and gather face residuals | 76.31 | 387.57 |
| Cell residuals | 5.79 | 37.79 |
| Assemble the Jacobian | 33.48 | 33.58 |
| Rank-local AMG | 149.16 | 149.17 |
| Update, reductions, other kernels and copies | 33.64 | 45.02 |
| GPU idle | 7.87 | 12.40 |

AMG uses essentially the same time in both runs. Raising the reconstruction order makes the *face residual alone* take 311 ms longer, almost three-fifths of the additional update time. This is the main reason the P1 and P2 timelines look different. [Measured phase intervals](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/experiments/62-11-rhs-jacobian-amg/profiling/final-profile-v1/median-update-phase-times.csv)

The sampled P1 update lasts 362.89 ms and the P2 update 891.94 ms. The union of device activity leaves **7.87 ms (2.17%)** and **12.40 ms (1.39%)** idle. P2 still spends a large part of the update evaluating reconstructed face fluxes. In P1 the final AMG kernels total 149.16 ms. Block matrix–vector products account for 64.1% at a measured 1.34 TB/s of device memory bandwidth. Diagonal updates account for 20.8% at 1.69 TB/s. Ordered RAP gather and inverse account for 9.1% and 3.0%. This explains why accelerating inverse alone has a limited effect on a complete cycle.

**Numerical qualification matters near a shock.** Reusing \(1/d\) for repeated \(x/d\) changes rounding. In the 62-11 fixed-input face replay, maximum relative face-flux differences were \(1.44\times10^{-14}\) for P1 and \(1.54\times10^{-14}\) for P2 across 8.84 million faces. After 33 corrections the integrated P2 state had a maximum density difference of 0.5523 and RMS difference of 0.00126. In the separate 62-10 inline-characteristics comparison, P2 density changed from 2.8290 to 2.2264 at cell 6,344 after the fixed-work step. Global relative density \(L_2\) was \(7.0\times10^{-4}\). These observations bound the tested deviations and explain why a single accepted field or gauge line cannot establish trajectory equivalence.

## What carried over to CPU

On BSSCA the direct comparison used one dual-socket EPYC 7452 node per row, **64 MPI ranks on 64 physical cores, one OpenMP thread per rank**. A single fixed physical step performed 33 nonlinear updates and 66 native CPU AMG cycles. The entries below summarize the three stage iteration medians by their median. Application elapsed time includes setup. P1 and P2 each ran their three variants serially on a single node, in reversed order between the two orders. The small differences have one observation per variant. [CPU run receipts and accepted-field comparisons](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/experiments/62-10-kernel-fusion/matrixfree-production-20261201/bssca/benchmark-results.md)

| Case | Dense basis | Staged matrix-free | Fused matrix-free | Dense → staged application time |
|---|---:|---:|---:|---:|
| P1, s/update | 2.4668 | **2.4539** | 2.4728 | 98.654 → 93.746 s (4.98% lower) |
| P2/Q3, s/update | 7.7129 | **7.6170** | 7.7463 | 292.537 → 288.782 s (1.28% lower) |

The CPU production choice saved **0.52% at P1 and 1.24% at P2/Q3 per nonlinear update**. P1 setup alone went from 7.791 to 6.508 s. Fusing the CPU traversal cost 0.8% and 1.7% relative to staged matrix-free, while reproducing its accepted fields exactly. The GPU gains in the preceding table use different hardware and different operator changes.

A separate Medium CPU study froze the six-component mean Jacobian on **one rank and 16 physical cores**. On this matrix the default aggregate size 2 and six levels reduced the true relative residual to \(10^{-6}\) in four corrections. AMG took 28.20 s to set up and 8.11 s in iterations (36.44 s total). Block ILU(2) took three corrections but 249.47 s of setup and 22.74 s in iterations (272.39 s total). The observed total ratio is **7.48× for this one assembled system**. Coarser aggregates of 4 and 8 needed five and six corrections. These ten frozen solves measure a linear-system choice, separate from the CPU limiter speedup.

![Medium CPU frozen Jacobian, all ten residual histories](https://raw.githubusercontent.com/harryzhou2000/resources-0/d7566d4f0070f4946d4c9132ba797b2f0c213eb0/2026/orion-medium-synthesis-2026-12-10/figures/performance/cpu-convergence.webp)

## Other changes with practical consequences

- **Setup and output.** Shared face-neighbor lookup avoids repeated indirect addressing. On Medium, output preparation fell from 1.775 to 0.270 s. A fresh VTKHDF write with 128-row gzip-4 chunks took 54.43 s, versus 38.82–38.88 s with 65,536 rows and gzip-4, and 2.15 s for contiguous uncompressed data. The datasets matched. Compression, layout and the filesystem strongly affect these wall times. Later Cauchy builds can choose Zstandard or LZ4. [Output experiment](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/experiments/62-9-orion-sol-optimization/followup-20261128.md)
- **Index width and the symmetry limiter.** Compact local index storage saved about 1.06 GB on the Small P2 GPU versus wide storage. Switching symmetry mirroring on at fixed compact widths cost 1.45% for P1 and 0.41% for P2, and changes the physical limiter input. The width-only comparison gave identical printed histories. [62-13 memory, timing and parity](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/reports/62-13-wbap-boundary-and-index-results.md)
- **AMG ownership.** Native rank-local storage shares the fine matrix with Cauchy on CPU and CUDA. It avoids a second uploaded fine matrix and preserves a separate coarse hierarchy per rank. This addresses capacity, particularly on MF. MF1’s successful eight-GPU run still used the earlier upload path. The common guarded inverse was qualified on compressible systems and separately on ACM. SUBOFF timings belong to ACM and are excluded from the Orion speedup table. [Native rank-local change](https://github.com/harryzhou2000/DNDSR/commit/216c4de7) · [Guarded inverse qualification](https://github.com/harryzhou2000/dndsr-next-plan/blob/f4cf0fadd65d9ab631fb46fb0456f9f9c7f1ef6b/reports/62-12-cauchy-acm-kernel-optimization.md)
- **Wall-model cost.** On Medium, the best complete 100-update windows after startup measured 0.785 s for dense mixed, 0.683 s for Sparse-5 mixed and 0.650 s for fixed-zero Sparse-5. The first pair is about 13% less time with sparse samples, with close forebody means at 2,000 corrections. The fixed-zero model changes the closure and ran on a different local GPU. The consolidated Fu code reduced the seven-double preferred-station payload to 85,344 bytes from the mixed path’s 463,296 bytes per RHS on the tested eight-way layout. On the single GPU the old repeat/new warmed Fu medians were 0.647/0.643 s.

## Rates observed during the original Medium transients

These production medians include differences in mesh partition, GPU count, numerical settings and the corrections actually required. A capped step has at least one stage reach 30 updates. All four terminal fields contained finite conservative means and positive density, pressure and temperature throughout the 7,028,611 cells.

| Case | Hardware | Terminal step | Median s/update | Median s/accepted step | Steps with a capped stage |
|---|---|---:|---:|---:|---:|
| M1 | 1 local A100 | 4,202, graceful stop | 1.0941 | 35.94 | 38 / 4,202 |
| M2 | 4 N32 A100s | 10,000, target reached | 0.6454 | 19.27 | 82 / 10,000 |
| M3 | 1 local A100 | 3,011, graceful stop | 1.0933 | 32.64 | 0 / 3,011 |
| M4 | 4 N32 A100s | 10,000, target reached | 0.6254 | 17.35 | 5 / 10,000 |

These rates serve as planning numbers for these cases. For example, M4 takes fewer seconds per accepted step than M2 and has fewer capped steps. Their different dissipation policies allow different nonlinear histories even on the same mesh and allocation.
