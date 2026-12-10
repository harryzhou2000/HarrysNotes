---
title: "How a Cartesian tree connects moving overset meshes in DNDSR"
slug: tree-overset
date: 2026-12-10T16:00:00+08:00
type: post
draft: false
math: true
categories: ["DNDSR"]
tags: ["Tree Overset", "Cauchy", "CFD", "MPI", "Lean"]
description: "How a shared background grid separates moving foreground meshes, how the geometry is proved safe, and how Cauchy solves flow on a stationary assembly."
image: "https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/wake-poster.webp"
---

When two wall-fitted meshes approach each other, which cells should keep solving the flow in the narrowing gap? In DNDSR the two foregrounds (FGs) give up competing cells and an adaptive Cartesian background (BG) carries the fluid between them. Each foreground communicates only with the background. The same tree that routes geometric searches also supplies the background control volumes.

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/gap.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/gap.png" alt="Two fitted collars withdraw from the gap while active Cartesian cells span it" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

*The blue grid overlaps the remaining collars on either side of the gap. An active BG cell can overlap a foreground. Two active foregrounds must stay apart.*

The geometric construction supports prescribed motion over a bounded interval. Cauchy currently advances flow on **stationary** overset grids on CPU. A single Cartesian domain also runs on CUDA. The moving meshes test geometry and donor search. The shedding wake tests time integration on a fixed mesh.

## Constructing an overset assembly

**Repaired B** is the default foreground policy. On finite parts of the BG distance field it can distinguish two parts of the same leaf. At a wall or a missing sample it switches to a single shared categorical decision. **Staircase A** is a separate fallback policy that assigns whole-leaf permissions and erodes them near a competitor. Both use the same BG hole certificate. The code names the default `SharedQ1Boundary`, where Q1 means multilinear interpolation.

### Reference geometry and the target

A quadtree or octree tiles a closed root \(R\subset\mathbb R^d\), \(d=2\) or \(3\), by leaves \(\mathcal B\). Each body \(i\) has a solid \(S_i\) bounded by its represented FG wall faces, a material cell set \(\mathcal C_i\), and a rigid pose map \(T_i(t)\) from a reference pose. Write \(C\) for a cell's closed support as well as its material identity. On one interval choose FG active IDs \(I_i\) and BG hole keys \(H\). Define

$$
A_i=\bigcup_{C\in I_i} C,\qquad
A_0=\bigcup_{B\in\mathcal B\setminus H}B,
$$

$$
\begin{aligned}
A_i(t)&=T_i(t)A_i,\\
S_i(t)&=T_i(t)S_i,\\
\Omega_f(t)&=R\setminus\bigcup_i S_i(t).
\end{aligned}
$$

We want every fluid point covered, even when the collars separate from one another. For distinct bodies \(i,j\), every \(x\in A_i(t)\) and \(y\in A_j(t)\) must satisfy

$$
\begin{aligned}
\Omega_f(t)&\subseteq A_0\cup\bigcup_i A_i(t),\\
A_i(t)\cap S_j(t)&=\varnothing,\\
\|x-y\|&>\tau.
\end{aligned}
$$

Here \(\tau\ge0\) is the prescribed inter-FG clearance. Geometric queries include contacts along closed faces, edges and corners. Each MPI owner can still use a unique half-open key range.

### Motion and the two margins

Write \(P_r(X)=\{x:\operatorname{dist}(x,X)\le r\}\). Before selecting cells, declare displacement budgets \(\mu_i\) for the **whole** path. Require \(\|T_i(t)x-x\|\le\mu_i\) on the reference cells and solid. The coverage proof also needs \(\|T_i(t)^{-1}x-x\|\le\mu_i\) on \(S_i\cup A_i\). For a rigid map the two displacements have equal norm at the same point. This keeps the assumption local to the bounded geometry.

| Test | Region to check | Reason |
|---|---|---|
| Admit FG cell \(C\) | \(G_i(C)=P_{\mu_i+\tau/2}(C)\) | Each of two competing cells pays its own motion plus half the gap. |
| Remove BG leaf \(B\) | \(P_{s+\mu_i}(B)\) | One covering body pays its full motion in addition to the requested overlap \(s\ge0\). |

For example, translation of at most \(a\) and rotation through at most \(\theta\le\pi\) about a reference pivot at radius at most \(\rho\) admit \(\mu=a+2\rho\sin(\theta/2)\). This follows by adding the translation to the longest rotation chord. A proposed step must fit the preselected budget. The proof uses the maximum excursion, including intermediate poses.

### Shared scores and interpolation error

Transfer each existing wall-distance field to actual BG corners. Keep solid, exterior and unresolved samples as tags. A hanging corner retains its shared sample. At a synthetic knot on a transition, restrict the common coarse trace. Each leaf has four bilinear pieces in 2D or eight trilinear pieces in 3D. The layout uses face balance in 2D and at least face-and-edge 2:1 balance in 3D. Finite traces must agree on shared interfaces.

Let \(\phi_i\) be the intended distance, \(v_{ik}\) the transferred score at knot \(z_k\), and \(|v_{ik}-\phi_i(z_k)|\le e_{ik}\). Include FG data error, reconstruction, transfer and any trace construction in \(e_{ik}\). On a finite piece the represented field is a convex combination,

$$
\begin{gathered}
\psi_i(c)=\sum_k w_k(c)v_{ik},\\
w_k(c)\ge0,\qquad \sum_k w_k(c)=1.
\end{gathered}
$$

Suppose the evaluation center \(c\) is within \(r\) of the requested point \(x\), evaluation adds at most \(\delta\), and \(\phi_i\) is \(L_i\)-Lipschitz on the support. Add and subtract the exact knot values, apply the triangle inequality and use the nonnegative weights. This yields

$$
\begin{gathered}
|\widehat\psi_i(c)-\phi_i(x)|\le E_i,\\
E_i=\delta+L_i r+\sum_k w_k(c)b_{ik},\\
b_{ik}=e_{ik}+L_i\|z_k-c\|.
\end{gathered}
$$

A computed gap exceeding \(E_i+E_j\) certifies the **true** ordering. Geometric exclusion needs a weaker fact. Both candidates must compare the same represented fields with sound outward bounds. Even a biased common ordering cannot give two bodies opposite strict preferences at one point. Bias can move the interface and reduce the useful collar. For a true gap growing at least \(\gamma\) per unit normal distance from its zero set, the error alone contributes at most \((E_i+E_j)/\gamma\) to that location uncertainty. This statement requires \(\gamma>0\) and finite data.

### A finite test for a whole FG cell

For every guard, enumerate all touched leaves, including boundary contacts. Conservative bounding boxes may add hits. On each leaf \(B\), the eligible set \(D_B\) includes every body with a touching guard. Reserve \(B\) for every body \(j\) whose padded solid \(P_{\mu_j}(S_j)\) meets it. The search must cover the guards inside the root and supply all these incidences.

1. Reject the cell if any hit reserves a foreign solid. Multiple wall claims therefore block every foreground there.
2. On a reserved or incompletely sampled leaf, require its single shared owner to be \(i\). A sole wall claim has priority. Otherwise finite corner votes choose the nearest candidate by plurality, with deterministic tie resolution. An all-abstaining competition uses the common reduction of supplied FG nominations.
3. On a finite leaf, compare against **every** \(j\in D_B\setminus\{i\}\). Clip a conservative guard box to each touched multilinear piece \(Q\). For each resulting box \(U\), compute an outward lower bound

$$
\ell_{ij}(U)\le
\min_{v\in\operatorname{corners}(U)}
\big(\psi_j(v)-\psi_i(v)\big).
$$

Require \(\ell_{ij}(U)>0\) on every such box. The restricted gap is multilinear and hence a convex combination of its corner values. The finite test proves strict preference throughout the guard intersection, including shared boundaries. A whole-piece bound can settle an easy comparison before clipping. Keep \(C\) only if all its hits pass. This is the repaired B decision.

### Proof of clearance and wall exclusion

**Lemma 1. Selected guards of distinct bodies are disjoint.** If a point belonged to both guards, root coverage and complete search would place both candidates on the same leaf. A categorical leaf would need two different owners. A finite leaf would require both \(\psi_i\lt \psi_j\) and \(\psi_j\lt \psi_i\) there. Either case contradicts the admission test.

**Lemma 2. Clearance holds at every admitted time.** Suppose \(x=T_i(t)p\) and \(y=T_j(t)q\) are moved points of selected cells with \(\|x-y\|\le\tau\). For their midpoint \(m=(x+y)/2\),

$$
\begin{aligned}
\|m-p\|&\le\|m-x\|+\|x-p\|\\
        &\le\tau/2+\mu_i,\\
\|m-q\|&\le\|m-y\|+\|y-q\|\\
        &\le\tau/2+\mu_j.
\end{aligned}
$$

Thus \(m\) belongs to both reference guards, contradicting Lemma 1. This explains the half-clearance in the FG test.

**Lemma 3. A selected cell avoids every foreign solid.** A contact \(x=T_i(t)p=T_j(t)q\) with \(q\in S_j\) puts \(x\) in the guard of the first cell and in \(P_{\mu_j}(S_j)\). Any leaf containing \(x\) must reserve body \(j\). The first cell would have failed the foreign-solid test.

### Proof of overlap and fluid coverage

Determine BG holes **after** FG selection. A candidate hole needs one witness body over its whole enlarged box,

$$
\mathcal H_*=\{B\in\mathcal B:
\exists i,\ P_{s+\mu_i}(B)\subseteq S_i\cup A_i\}.
$$

Publish any \(H\subseteq\mathcal H_*\) retaining the witness for each hole. A failed containment test keeps the leaf active. The union lets a box cross its witness body's wall, provided the selected collar covers the fluid portion.

**Lemma 4. Every published hole has fluid overlap of width \(s\).** Fix its witness \(i\) and take \(x\in P_s(B)\cap\Omega_f(t)\). The certificate first places \(x\) in the bounded reference support. The inverse bound therefore applies to \(z=T_i(t)^{-1}x\),

$$
\begin{aligned}
\operatorname{dist}(z,B)
&\le \|z-x\|+\operatorname{dist}(x,B)\\
&\le\mu_i+s.
\end{aligned}
$$

The same certificate gives \(z\in S_i\cup A_i\). If \(z\in S_i\), then \(x\in S_i(t)\), contrary to fluid membership. Hence \(x\in A_i(t)\). The witness is valid for the entire interval.

**Theorem.** The root tiling puts each fluid point in a BG leaf. An active leaf covers it directly, and a hole covers it through Lemma 4. Lemmas 2 and 3 give clearance and wall exclusion for those same masks. Every decision used reference data and a path bound, so one choice of \(I_i\) and \(H\) works for all admitted times. Only a stationary update can change these indices. This is a geometric statement. Conservative transfer, donor quality and time-integration stability require their own checks.

### What the formal check covers

The central theorem, `RepairedEpoch.epoch_safety`, combines all four conclusions for the same selected cells and the published background mask. Its hypotheses include root containment, complete search and reservation, coverage of every clipped piece, valid bounds on its coefficients, motion admission, and sound support containment. The Lean 4.24.0 campaign checked 222 declarations across 20 modules.

This distinction matters in a code review. The formal argument checks the implication from the finite records to geometric safety. The native tests exercise the routines that produce the records, including routing, floating-point enclosures and motion sampling. A geometry certificate alone says little about the accuracy of a donor stencil.

For readers with access to the private research repository, the proof starts with [the assumptions and the combined theorem](https://github.com/harryzhou2000/tree-overset-plan/blob/2091c002948a1e200a34f7b4b432e909fb1127a2/proofs/RepairedEpoch.lean#L126), [multilinear lower bounds](https://github.com/harryzhou2000/tree-overset-plan/blob/2091c002948a1e200a34f7b4b432e909fb1127a2/proofs/SharedQ1Guard.lean#L317) and [the lifetime rule](https://github.com/harryzhou2000/tree-overset-plan/blob/2091c002948a1e200a34f7b4b432e909fb1127a2/proofs/BackgroundLifetime.lean#L33).

## Moving geometry and BG deactivation

A moving foreground crosses a discrete BG grid. An overlap certificate can briefly return just after a leaf has become active. Immediately making that leaf a hole again can produce repeated activations. **Minimum active BG lifetime** delays this deactivation.

With \(K=4\), a leaf that loses its certificate at update \(n\) becomes active immediately. It stays active through \(n+3\) even if overlap becomes available. Update \(n+4\) can accept an overlap hole with a current certificate. Solid-only cover bypasses the delay. Age follows a surviving key across migration. A split or merge creates fresh keys. The default \(K=0\) applies the geometric decision directly.

The history rule preserves \(H\subseteq\mathcal H_*\), so Lemma 4 still applies. We count a repeat when a surviving geometric key enters the active set after a previous active period.

In the rotation, the BG tree stays fixed and ownership can migrate. Look at the collar edges in the right panel. As one foreground rotates, a thin band of BG cells remains active between the two bodies.

<figure style="margin: 1.8em auto;">
  <video controls playsinline preload="metadata" poster="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/rotation-k4-poster.webp" aria-label="Morton rotation through 43.6° · 64 intervals, 192 poses" style="display:block;width:100%;height:auto">
    <source src="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/rotation-k4.mp4" type="video/mp4">
  </video>
  <figcaption>Morton rotation through 43.6° · 64 intervals, 192 poses · <a href="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/rotation-k4.mp4">Open MP4</a></figcaption>
</figure>

During the approach, the tree follows the collars. The left panel shows where BG refinement and coarsening occur, the middle panel colors the cells by owning MPI rank, and the right panel closes in on the gap. The last interval holds the two walls at contact.

<figure style="margin: 1.8em auto;">
  <video controls playsinline preload="metadata" poster="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/approach-k4-poster.webp" aria-label="Hilbert approach to contact · 29 intervals, 87 poses" style="display:block;width:100%;height:auto">
    <source src="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/approach-k4.mp4" type="video/mp4">
  </video>
  <figcaption>Hilbert approach to contact · 29 intervals, 87 poses · <a href="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/approach-k4.mp4">Open MP4</a></figcaption>
</figure>

| Motion | Repeats, \(K=0\) | \(K=2\) | \(K=4\) | Extra active BG leaves at \(K=4\), mean / peak |
|---|---:|---:|---:|---:|
| Rotation | 236 | 124 | 88 | 2.78 / 6 |
| Approach | 106 | 74 | 54 | 8.21 / 28 |

On eight CPU ranks, a four-interval hold removed 148 repeat activations in rotation at the cost of fewer than three extra active BG leaves on average. Both videos retain the recorded start, midpoint and end of every interval. The independent geometry audit recorded zero uncovered overlap area and zero foreign-solid contacts at all 279 poses.

### Geometry performance

In the first eight-rank rotation benchmark, repaired B first assembly fell from **9.881 s to 2.210 s**, and the mean of 62 nonmigration updates fell from **5.851 s to 1.003 s**. Batching overlay queries, pruning exact clipping, and reusing local support reduced the moderator and BG cover costs. These timings exclude the offline audit.

On a later rotation benchmark with 20,480 FG quads, 10,288 BG leaves and three facial plans per interval, compact-path median native updates took **2.586 / 0.520 / 0.322 s** at 1 / 8 / 16 ranks. At 16 ranks, compact trace routing sent 112.36 MB of logical remote trace payload over updates 1–63, versus 175.59 MB on the eager path. Update medians were close at fixed rank count. Moderation remained the largest measured ordinary-update phase. Weighted nearest-prefix Morton or Hilbert cuts group FG work with its BG anchors. Received search and support work still needs its own load bound. The conditional complexity model requires local size and aspect bands, bounded forward and reverse incidence, and charged balance and migration.

## From a tree to a multidomain Cauchy step

### What each layer owns

The same `Simulation` coordinates time, output, rejection and restart for either mesh. Each participating rank constructs a `Domain` for each local mesh. The domain keeps its physical state, reconstruction and halo layout. The simulation owns the exchanges and the optional correction spanning those domains.

<figure style="margin: 1.6em auto; max-width: 890px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/domain-owners.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/domain-owners.png" alt="Simulation, domain-local finite-volume state and the shared donor graph" loading="lazy" style="width:100%;height:auto;display:block"></a>
  <figcaption>Simulation, domain-local finite-volume state and the shared donor graph</figcaption>
</figure>

Blue boxes show the domain and its owners. Green boxes coordinate domains. Dotted arrows carry donor rows or linear rows. A pressure outlet must reach all islands of a referenced ACM component. A closed component must be strongly connected and receives one common pressure shift, preserving interdomain pressure differences. Cross-domain data dependencies are directed. A receiver's donor need not sample it back.

For a Cartesian cell of side \(h\), center \(x_C\) and orthonormal root axes \(Q\), the reference coordinate is \(\xi=2Q^T(x-x_C)/h\). The physical gradient is \((2/h)Q\nabla_{\xi}\). Aligned roots bypass the rotation. A coarse side has up to two numerical face patches in 2D or four in 3D. CFV evaluates the metric of the actual patch, shares basis and quadrature tables, and reuses reconstruction matrices by face signature and level. Per-cell data still include connectivity, roles and solution values.

### Overset setup and stationary updates

Both entry points below lead to `TreeOversetManager::Prepare`. The left entry constructs a candidate from the input meshes. The right advances the previous geometry to the next stationary update. When sizing changes, the tree refines, coarsens and balances before routing the new geometry.

<figure style="margin: 1.6em auto; max-width: 480px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/overset-update.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/overset-update.png" alt="Initial assembly and the next stationary geometry update use the same preparation and publication path." loading="lazy" style="width:100%;height:auto;display:block"></a>
  <figcaption>Initial assembly and the next stationary geometry update use the same preparation and publication path.</figcaption>
</figure>

Only the final commit advances BG ages. Repartition carries surviving leaf histories with their keys. If the candidate fails validation, the previous epoch is still the source for a retry. The motion demonstration prepares donors at three poses per interval.

Cauchy calls `PrepareStaticTreeOverset` once during setup. It takes the initial path with zero displacement and builds `DistributedDonorPointRoute` objects from the final facial sample plan. Direct P1 uses the face center. Variational reconstruction adds the configured face quadrature points. The resulting `VolumeConnection` records feed `InterfaceCoupling`, which also serves ordinary surface pairs. Retained ownership permits disjoint rank groups. Joint weighted SFC cuts require identical ordered participants on the supplied communicator.

### One nonlinear round across domains

`Simulation::Advance` calls `Domain::BeginStep` and prepares successive time-stage groups. Explicit groups use `Domain::ApplyExplicitGroup`. For each ordinary implicit group, `SolveNonlinearGroup` dispatches the selected update policy once. The diagram follows `SingleStageImplicitPolicy::Solve`, used for each implicit ESDIRK stage and the steady cases.

<figure style="margin: 1.6em auto; max-width: 565px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/nonlinear-round.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/nonlinear-round.png" alt="One implicit round across local domains. Both correction paths return to the same update policy." loading="lazy" style="width:100%;height:auto;display:block"></a>
  <figcaption>One implicit round across local domains. Both correction paths return to the same update policy.</figcaption>
</figure>

Each round samples one common iterate. Independent work can overlap packet delivery. A receiver must wait before consuming a donor value, even if the cell belongs to its local MPI core. The controller observes residuals before requesting a correction. Terminal status includes both convergence and the iteration cap. Pressure projection occurs at publication, including the terminal round. After the final group the simulation can commit the physical step or reject the trial.

### What the combined correction solves

A three-domain rank may own BG cells and fragments of both collars. Order the active equation blocks by domain and material row. At linear sweep \(k\), the rank \(r\) uses its current local matrix and lagged remote increments,

$$
J_{rr}\,\Delta U_r^{(k+1)}
\simeq b_r-\sum_{q\ne r}J_{rq}\,\Delta U_q^{(k)}.
$$

A donor on the same rank contributes directly to \(J_{rr}\), even if it belongs to another domain. Each donor sample contributes to the receiver row. Multiple samples can accumulate in the same block. Interface derivatives use frozen cell means and approximate diffusion, while the nonlinear residual uses the selected reconstruction.

<figure style="margin: 1.6em auto; max-width: 340px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/rank-correction.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/rank-correction.png" alt="The rank-local correction gathers domain rows and returns increments to their original domains." loading="lazy" style="width:100%;height:auto;display:block"></a>
  <figcaption>The rank-local correction gathers domain rows and returns increments to their original domains.</figcaption>
</figure>

The combined matrix reuses its symbolic pattern while coefficients change. Off-rank increments enter through a compact halo using rank-block Jacobi. The rank-local path currently uses compatible CPU equation blocks and fixed ownership after setup.

On the eight-rank fixed-work pair, jointly weighted Hilbert placement increased local directed blocks from **6/152 to 146/152** and reduced interface packet payload from 344,960 to 13,440 bytes. Those are logical packet bytes for that recorded trial. Improved locality can help a coupled solve, while the cylinder results below show that combined correction does not guarantee fewer rounds.

## Numerical evidence

### Cartesian setup and cost per step

For a periodic 512² P3 SSPRK3 workload on dual EPYC 9754 CPUs and an RTX A5000, with the same fixed number of reconstruction sweeps, the optimized Cartesian path beat the QUAD_4 control on both backends. Each step time is the median across three launches, averaging steps 3–12 in each launch. The main implementation changes were shared fixed quadrature and basis data, specialized Cartesian operator paths, uniform sizing, and reuse of balance metadata. Mesh initialization on four CPU ranks fell from 6.721 s to 0.308 s. Full setup took 0.866 s for the analytic tree and 4.423 s for the CGNS-backed QUAD_4. Those setup paths have different input costs.

| Backend | VR sweeps | Tree s/step | QUAD_4 s/step |
|---|---:|---:|---:|
| CPU, four ranks | 6 | 2.187 | 2.844 |
| CPU, four ranks | 12 | 3.064 | 4.722 |
| CUDA, one rank | 6 | 0.253 | 0.981 |
| CUDA, one rank | 12 | 0.400 | 1.884 |

### Periodic vortex on the Cartesian tree

A full transit to \(t=10\) compared numerical cell averages against integrated analytic means. For 16², 32² and 64², density \(L_2\) errors were 0.040045, 0.015293 and 0.004494 with P1. With twelve P3 sweeps they were 0.017425, 0.003970 and 0.000110. The finest P3 density error changed 1.51% under the final time refinement. The observed slopes varied across levels, leaving asymptotic order open. A separate BDF2 ACM vortex reduced velocity error from 0.0786 on 8² to 0.00343 on 32².

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/vortex-errors.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/vortex-errors.png" alt="Cartesian-only vortex error versus cell width" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

### One cylinder on the Cartesian tree

The Hilbert mesh uses near-wall \(D/40\) spacing and a wake block with \(D/10\) or finer spacing. It has 13,002 active leaves and 196 solid holes. The wall treatment combines staircase no-slip faces and an optional stationary forcing band, enabled in both runs.

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/mesh.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/mesh.png" alt="Cartesian cylinder root, wall refinement and downstream sizing" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

At **Re20**, the steady 32-rank ACM direct P1 run reached \(10^{-8}\) in 2,547 corrections. Its symmetric recirculation, combined wall and forcing drag coefficient **1.98445**, and near-zero lift describe this wall model at one resolution.

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/re20.webp" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/re20.webp" alt="Cartesian cylinder Re20 steady streamlines, velocity, pressure and vorticity" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

At **Re200**, ESDIRK2 completed 5,000 steps at \(\Delta t=0.05\) and produced alternating shedding. Over the late window, mean drag was **1.282**, RMS lift **0.411**, and the estimated Strouhal number **0.187**. All 10,000 implicit stages reached the 50-correction cap. The flow and force values are diagnostic pending tighter inner convergence and time and wall-resolution checks.

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/re200.webp" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/re200.webp" alt="Cartesian cylinder Re200 final instantaneous fields" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/forces.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/forces.png" alt="Combined wall and band forces over the Re200 transient" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

<figure style="margin: 1.8em auto;">
  <video controls playsinline preload="metadata" poster="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/wake-poster.webp" aria-label="Cartesian cylinder at Re200 · spanwise vorticity, 501 saved fields" style="display:block;width:100%;height:auto">
    <source src="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/wake.mp4" type="video/mp4">
  </video>
  <figcaption>Cartesian cylinder at Re200 · spanwise vorticity, 501 saved fields · <a href="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/wake.mp4">Open MP4</a></figcaption>
</figure>

### A vortex crossing a stationary FG/BG interface

A strength-two isentropic vortex crosses the edge of a square foreground patch in a periodic root. With twofold spatial refinement the composite density \(L_2\) error fell from \(8.12\times10^{-4}\) to \(2.49\times10^{-4}\) (P1) and from \(4.58\times10^{-4}\) to \(5.82\times10^{-5}\) (P2). The two-level orders were 1.70 and 2.98 and the time-step-halving changes were small. This SSPRK3 study used explicit interface exchange. A separate gas ESDIRK2 pilot met the targets with both linear routes.

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/vortex.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/vortex.png" alt="Periodic vortex path across the foreground edge and overlapping cells" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

### One fitted cylinder at Re20

The 896-cell foreground collar and adaptive BG carried a symmetric recirculating wake. The per-domain and coupled runs converged in 657 and 743 nonlinear rounds, with \(C_D=2.112917\) and \(2.112911\). A fitted single-grid control gave \(C_D=2.138072\).

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/cylinder.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/cylinder.png" alt="Single-cylinder foreground collar and background mesh" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/coupled-flow.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/coupled-flow.png" alt="Single-cylinder steady flow with rank-local coupled corrections" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/steady.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/steady.png" alt="Residual and drag histories for the independent and combined corrections" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

### Two fitted cylinders in tandem at Re20

The clear gap is \(0.34D\), with a \(0.078125D\) BG spacing near the collars. The accepted four-rank case kept 5,018 BG cells and 720 FG cells per cylinder active. All 392 directed interface blocks were local after joint SFC placement. The coupled solve converged in 526 rounds. \(C_D\) was **1.96586** on the upstream cylinder and **0.30866** downstream.

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/tandem-mesh.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/tandem-mesh.png" alt="Two foreground collars and the active background in the narrow gap" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

<figure style="margin: 1.6em auto; max-width: 1050px;">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/tandem-flow.png" target="_blank" rel="noopener"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/5ba2938731211bf76c8db74aa1829fddccfbadb5/2026/tree-overset/tandem-flow.png" alt="Re20 tandem flow in the gap and wake" loading="lazy" style="width:100%;height:auto;display:block"></a>
</figure>

The downstream cylinder carried about 16% of the upstream drag.

### Two fitted cylinders in tandem at Re200

The downstream cylinder experienced **negative mean drag** in the late part of the run. Its mean drag coefficient changed from +0.309 in the steady Re20 case to −0.138 at Re200. The upstream cylinder still carried positive drag, and the pair’s mean drag coefficient was +0.938 when normalized by one diameter.

The transient started from the Re20 cell means on the same stationary three-domain mesh. With 32 CPU ranks, direct P1, rank-local ILU(2) and ESDIRK2, the solver advanced 5,000 steps of 0.05 to dimensionless time 250 in 8,446 s. The restart carried step label 1 at time zero, so the final file is labeled 5,001.

#### Full assembly and background-only views

The two movies use the same 501 saved times, color scales and playback rate of 20 frames per second. Each shows speed, pressure coefficient and spanwise vorticity. Compare the narrow gap and the shear layers leaving the pair.

**Full assembly.** The fitted foregrounds supply the near-wall flow. In overlap regions the display gives the foreground samples priority.

<figure style="margin:1.8em auto">
  <video controls playsinline preload="metadata" poster="https://raw.githubusercontent.com/harryzhou2000/resources-0/8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-Re200-poster.webp" aria-label="Tandem Re200 · full FG and BG assembly" style="display:block;width:100%;height:auto">
    <source src="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-Re200.mp4" type="video/mp4">
  </video>
  <figcaption>Tandem Re200 · full FG and BG assembly · <a href="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-Re200.mp4">Open MP4</a></figcaption>
</figure>

**Background only.** Gray marks inactive BG cells and white marks the two solid cylinders. The active Cartesian strip between the collars carries the gap flow. Both views come from the same coupled solution.

<figure style="margin:1.8em auto">
  <video controls playsinline preload="metadata" poster="https://raw.githubusercontent.com/harryzhou2000/resources-0/8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-Re200-bg-poster.webp" aria-label="Tandem Re200 · active BG only" style="display:block;width:100%;height:auto">
    <source src="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-Re200-bg.mp4" type="video/mp4">
  </video>
  <figcaption>Tandem Re200 · active BG only · <a href="https://cdn.jsdelivr.net/gh/harryzhou2000/resources-0@8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-Re200-bg.mp4">Open MP4</a></figcaption>
</figure>

<figure style="margin:1.6em auto;max-width:920px">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-re200.webp"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-re200.webp" alt="Final composite at time 250 with instantaneous streamlines, pressure coefficient and spanwise vorticity" loading="lazy" style="display:block;width:100%;height:auto"></a>
  <figcaption>Final composite at time 250 with instantaneous streamlines, pressure coefficient and spanwise vorticity</figcaption>
</figure>

#### Forces and inner convergence

The shaded window covers the last 2,000 steps, from 150.05 through 250. The lift oscillations grow during the early part of this window. The downstream lift fluctuations are about 2.7 times as large as those upstream.

<figure style="margin:1.6em auto;max-width:920px">
  <a href="https://raw.githubusercontent.com/harryzhou2000/resources-0/8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-forces.png"><img src="https://raw.githubusercontent.com/harryzhou2000/resources-0/8c30e21274cc4c5c22bce91c72864030f495af5b/2026/tree-overset/tandem-forces.png" alt="Wall-force coefficients on the two fitted cylinders. Shading marks the statistics window." loading="lazy" style="display:block;width:100%;height:auto"></a>
  <figcaption>Wall-force coefficients on the two fitted cylinders. Shading marks the statistics window.</figcaption>
</figure>

| Cylinder | Mean drag | Mean lift | RMS lift fluctuation |
|---|---:|---:|---:|
| Upstream | 1.0751 | 0.00037 | 0.0296 |
| Downstream | −0.1376 | 0.00098 | 0.0809 |

For each cylinder we used the last recorded wall momentum flux of the second implicit stage at each step, multiplied by −2 for unit density, speed and diameter. The dominant Fourier bin of both mean-subtracted lift histories gives a Strouhal number of approximately **0.15**, with bin spacing 0.01.

**3,895 of 10,000 implicit stages met the momentum target** on all three domains. The other 6,105 reached the 50-correction cap and advanced under the configured acceptance rule. The median worst-domain residual was 1.58 times the target. In the last 1,000 steps, 1,632 of 2,000 stages passed. The relative threshold was 0.005 for both velocity components, with continuity monitored separately. These force and frequency estimates describe one mesh and time step with partially converged implicit stages.

These gap and wake calculations test three stationary domains, including holes on both foregrounds. Advancing the flow through a change of active cells adds a separate question. A newly active cell needs a physically consistent state, and the transfer must account for the fluid that crossed the moving interface. The geometric proof gives the region in which to seek that data.
