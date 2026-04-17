# NM-ROM Paper Design — v2 (NeurIPS 2026 Extension of embedFEM)

**Date:** 2026-04-17
**Target venue:** NeurIPS 2026 main track (9 pages + unlimited appendix)
**Base paper:** `architecture-paper/tahmids_paper_final.tex` → `embedFEM.pdf` (11 sections, ~12 pages, Poisson-3D only)
**Status:** Design — implementation plan to follow

---

## 1. Thesis

The Jacobian regularity of the decoder — not its reconstruction accuracy — is the single property that determines whether NM-ROM succeeds. A linear skip over a CP-tensor decoder, paired with a ViT encoder and Empirical-Quadrature hyper-reduction, is the minimal architecture that (a) makes the decoder Jacobian provably bounded, (b) keeps hyper-reduction cost independent of FOM dimension, and (c) gives a single tunable accuracy-speedup Pareto front across elliptic, parabolic, and advection-dominated PDEs in 2D and 3D.

**Primary claim:** v1 introduced LinearCP for a single elliptic PDE. v2 shows LinearCP is **universal** — the same architecture, same training recipe, same knobs give a tunable Pareto on eight PDE benchmarks spanning three physics regimes and two spatial dimensions, at FOM sizes no prior NM-ROM paper has reached.

## 2. Contributions (four)

1. **Principle.** Jacobian regularity is the decisive property for latent Gauss-Newton convergence in NM-ROM. Formalized as a proposition: a linear skip connection guarantees a constant-Jacobian anchor that bounds the GN Hessian condition number independently of latent location.
2. **Recipe.** ViT + LinearCP + EQ + latent Gauss-Newton is a single architecture family that works unchanged across cold-start elliptic and warm-start time-dependent PDEs, with a principled per-channel extension for vector-valued problems.
3. **Tunable Pareto.** A single accuracy-speedup frontier controlled by six orthogonal knobs (latent dim, CP rank, N_EQ, GN tolerance, max iterations, encoder depth). The same knobs move the operating point along the frontier on every PDE in the suite.
4. **Scale and breadth.** Eight PDE benchmarks — Poisson {2D, 3D}, Heat {2D, 3D}, Burgers {2D, 3D}, Navier-Stokes {2D, 3D} — with FOM dimensions up to ~715K (Burgers-3D 64³) and the largest-N learned-decoder NM-ROM with EQ-style hyper-reduction in the literature corpus.

## 3. Relationship to v1

v2 is a **structural extension of v1**, not a replacement. v1's core technical content — the Gauss-Newton derivation (§2), partial-evaluation argument (§3), CP-tensor math (§4), deep-MLP failure analysis (§5), linear-skip fix (§6), ViT encoder justification (§7) — is preserved nearly verbatim as the **inner chapters** of v2. New sections frame v1 in an academic wrapper: NeurIPS-conventional introduction with contributions, related work, unified results across eight PDEs, architecture ablations, and takeaway.

v1 becomes the **case study that motivates the principle**. v2's argument is that the principle generalizes.

## 4. Paper structure (hourglass: new framing, v1 core, new breadth)

### Section layout with page budget (9-page NeurIPS target)

| # | Section | Pages | Source |
|---|---|---|---|
| 1 | Introduction & Contributions | 1.0 | NEW |
| 2 | The General Recipe (overview figure) | 0.75 | NEW |
| 3 | Gauss-Newton Crash Course | 1.0 | v1 §2 |
| 4 | Hyper-Reduction Needs Partial Evaluation | 0.5 | v1 §3 |
| 5 | CP-Tensor Decoders (+ multi-channel) | 0.75 | v1 §4 + extension |
| 6 | Why Deep MLPs Break Gauss-Newton | 0.5 | v1 §5 |
| 7 | The Linear Skip Fix (+ formal proposition) | 0.75 | v1 §6 + prop |
| 8 | Poisson-3D: The Original Case Study | 0.75 | v1 §§7-10 condensed |
| 9 | Extending the Recipe to 7 More PDEs | 1.0 | NEW |
| 10 | Unified Results & Pareto | 1.0 | NEW |
| 11 | Architecture Ablations (Poisson-3D) | 0.5 | v1 sweep reframed |
| 12 | Related Work | 0.5 | NEW |
| 13 | Takeaway | 0.5 | v1 §11 + universality |
| — | **Total** | **9.5** | trim to 9 via figure sizing; preferential trim targets §11 (→0.25) and §12 (→0.4) |

### Per-section content specification

**§1 Introduction & Contributions (NEW).** Three paragraphs. (a) NM-ROM is promising but fragile — decoder choice decides whether latent GN converges, and prior work treats this as a reconstruction-accuracy problem. (b) A single principle — Jacobian regularity — explains the fragility; a single recipe (ViT + LinearCP + EQ + latent GN) satisfies it across elliptic, parabolic, and advection-dominated PDEs. (c) We validate on eight benchmarks in 2D and 3D, including the largest-N fully-3D NM-ROM with hyper-reduction to date. Four numbered contributions. One teaser figure: unified Pareto plot overlaying all 8 PDEs.

**§2 The General Recipe (NEW).** One-paragraph tour of the four components (ViT encoder, LinearCP decoder, EQ hyper-reduction, latent Gauss-Newton). Signals that sections 3-7 justify each component. One figure: encoder→decoder pipeline from v1's TikZ, augmented with a multi-channel variant callout.

**§3 Gauss-Newton Crash Course (v1 §2, verbatim content, third-person register).** The derivation from scratch: gradient of Φ, true Hessian, GN approximation, update equation. Ends with "the decoder is the Jacobian." Rewritten to remove "Read this slowly" / "That's the whole game" while keeping the derivation structure and the physical interpretations.

**§4 Hyper-Reduction Needs Partial Evaluation (v1 §3, verbatim).** Sample-node residual, rows of J, why most neural decoders fail this test.

**§5 CP-Tensor Decoders + Multi-Channel Extension (v1 §4 + new).** v1's two properties (O(R) per-node, O(Rk) per-node Jacobian row). New subsection: multi-channel CP for vector-valued PDEs — one CP core per velocity component, shared ViT encoder. Documented as a principled extension, not an ad-hoc variant.

**§6 Why Deep MLPs Break Gauss-Newton (v1 §5, verbatim).** The per-node Jacobian factors through ∂h/∂z; a deep MLP makes this matrix highly variable across latent space; cases 1/4 converge, 2/3 diverge in regions of ill-conditioning.

**§7 The Linear Skip Fix + Formal Proposition (v1 §6 + new proposition).** v1's argument: splitting h(z) = W_dir z + W_rank σ(W_2 σ(W_1 z)) gives ∂h/∂z = W_dir + ∂h_nl/∂z, with W_dir a constant full-rank anchor. **New:** formalize as a proposition. "Suppose W_dir has full column rank. Then the GN Hessian condition number κ(J^T K^T K J) is bounded by a constant depending only on trained weights, uniformly over the latent space." Proof sketch in main paper (half paragraph); full proof in Appendix B.

**§8 Poisson-3D: The Original Case Study (v1 §§7-10 condensed).** Headline 4-case table (k=12, 57× speedup, 5.36e-3 rel-L2). One paragraph on why Poisson-3D is the hardest case (cold-start, no warm-start safety net). Pointer to §11 ablations and Appendix D for the full 17-run sweep.

**§9 Extending the Recipe to 7 More PDEs (NEW).** Three subsections by physics regime. For each: one paragraph — *what changed, what didn't, why*.
- **9.1 Parabolic (Heat 2D, 3D).** Time-stepping, warm-start GN. Single-channel. Same architecture. Knob changes: latent dim k (warm-start tolerates larger k), rank R.
- **9.2 Advection-dominated scalar (Burgers 2D, 3D).** Multi-channel CP decoder (one CP per velocity component, shared ViT encoder). First documented multi-channel LinearCP extension.
- **9.3 Advection + incompressibility (Navier-Stokes 2D, 3D).** Velocity-pressure multi-channel split. Same architecture family.
Table summarizing hyperparameter changes across PDEs (patch size, k, R, N_EQ).

**§10 Unified Results & Pareto (NEW).** Headline 8×N results table: PDE × (FOM dim, rel-L², speedup, params, train time, GN behavior). The unified Pareto plot — one colored curve per PDE, all overlaid. Three-bullet discussion of which knobs move along the frontier on every PDE.

**§11 Architecture Ablations (v1 sweep reframed, NEW framing).** Table comparing CNN-encoder vs ViT, no-skip CP vs LinearCP, attention refinement vs baseline, Jacobian-smoothness regularizer vs LinearCP. All on Poisson-3D. One paragraph: "Ablations on Poisson-3D because cold-start GN is the hardest case — if the architecture survives here, it survives elsewhere; we confirm this in Appendix D with per-PDE ablations."

**§12 Related Work (NEW).** Differentiation table with rows for Kim-Choi 2022, Diaz-Choi 2024, Geelen-Wright-Willcox 2022, Barnett-Farhat 2022, Fresca-Manzoni 2022, FNO/DeepONet; columns for {EQ-compatible, 3D, multi-PDE, cold-start GN, formal Jacobian claim, scale}. One paragraph of prose differentiating from each method-class (NM-ROM with HR, non-intrusive DL-ROM, quadratic manifold, neural operator).

**§13 Takeaway (v1 §11 + universality).** v1's two-point takeaway (partial-evaluation structure; Jacobian regularity across latent space) + a third point: these two properties, taken together, are sufficient for NM-ROM to work across elliptic, parabolic, and advection-dominated PDEs in 2D and 3D.

### Appendices (unlimited)

- **A.** Full GN derivation — v1 §2 verbatim for readers new to Gauss-Newton ROMs.
- **B.** Proof of the linear-skip Jacobian bound proposition.
- **C.** Per-PDE experimental setup — FOM solver, training-data generation, LHS sampling, network config.
- **D.** Per-PDE sweep tables — Poisson-3D 17-run, Heat-3D-64 13-run, Poisson-3D-64 sweep, others as they finish.
- **E.** Full architecture journey — all 7 attempts from v1's development (CNN-Separable, ViT-Separable, attention pooling, Jacobian regularizer, attention refinement, joint (z,s) solver, LinearCP).
- **F.** Resolution scaling study — Poisson-2D at 64/128/256, Poisson-3D at 32/64/128, Heat-3D at 32/64.

## 5. Experiment matrix (v2 scope)

**Eight PDE benchmarks** across three physics regimes and two spatial dimensions:

| PDE | 2D | 3D | Regime | Channels | Cold/warm start |
|---|---|---|---|---|---|
| Poisson | ✓ (64, 128, 256) | ✓ (32, 64, 128) | elliptic | scalar | cold |
| Heat | ✓ (planned) | ✓ (32, 64) | parabolic | scalar | warm per timestep |
| Burgers | ✓ (64, in flight) | ✓ (32, in flight; 64 stretch) | advection-dominated scalar | 2 (u,v) / 3 (u,v,w) | warm per timestep |
| Navier-Stokes | ✓ (planned) | ✓ (planned) | advection + incompressibility | 3 (u,v,p) / 4 (u,v,w,p) | warm per timestep |

**Status (as of 2026-04-17):**
- **Landed:** Poisson-2D {64, 128, 256}, Poisson-3D {32, 64, 128}, Heat-3D {32, 64-sweep}, Poisson-3D sweep-17runs (v1's sweep).
- **In flight:** Burgers-2D res-64, Burgers-3D res-32 (current log shows first case at speedup 10.21×, rel-L2 1.02e-2 at t=1.0).
- **Planned:** Heat-2D, NS-2D, NS-3D.
- **Stretch:** Burgers-3D res-64 (would be ~715K DoF, the largest-N claim).

## 6. Architecture universality — one family, documented extensions

The **core architecture** is identical across all eight PDEs:
- **Encoder:** ViT with patchification, positional embedding, L transformer blocks, mean pool, linear projection to z ∈ R^k.
- **Decoder:** LinearCP — h(z) = W_dir z + W_rank σ(W_2 σ(W_1 z)); CP-tensor contraction ∑_r h_r W_x[r,·] ⊗ W_y[r,·] ⊗ W_z[r,·].
- **Solver:** Empirical-Quadrature hyper-reduction + latent Gauss-Newton.

**Per-regime extensions (documented, not hidden):**
- **Scalar PDEs (Poisson, Heat):** single-channel decoder exactly as v1.
- **Vector-valued PDEs (Burgers, NS):** one CP core per output channel, shared ViT encoder. For NS, the pressure channel uses its own CP core. The extension is *additive* — it reduces to v1's architecture when channel count is 1.

The paper states explicitly that this is one architectural family with a documented minimal extension, not separate architectures per PDE.

## 7. Claims verification protocol

Every quantitative, comparative, or novelty claim in v2 gets an entry in a claims registry (Appendix G or an out-of-paper spreadsheet). Each entry has:
- `claim_id` — unique tag.
- `claim_text` — the sentence in the paper.
- `source` — `results.tsv` path + git commit, or cited paper + page/figure/table.
- `verification_method` — how the claim was checked.
- `verified` — yes/no + date.

### Claim categories and verification

- **Numerical results** (speedup, rel-L², params, train time): extract from `results.tsv` at named git commit; recompute from raw FOM/ROM timings if stale; confirm units.
- **"First to do X" / "largest N"**: build an appendix table scanning every paper in `literature-site/papers.json` for N, 2D/3D, HR type, decoder class. Qualifiers must be load-bearing and exact — e.g., "largest-N **learned-decoder** NM-ROM with **EQ-style** hyper-reduction on **fully 3D** PDEs" (each adjective excludes specific competing claims).
- **Head-to-head method comparisons**: only valid when setup matches (grid, Reynolds, parameter range). Otherwise phrased as "complementary, different benchmark" or "comparable in spirit."
- **Formal propositions**: re-derive the proof; state assumptions explicitly (W_dir full column rank — confirm empirically too); scope the conclusion carefully (bounded condition number, not "GN converges from any z₀").
- **Architectural sameness claims**: diff the actual model source files across PDEs; document hyperparameter-only vs structural differences.

### High-risk claims flagged for early verification

1. "Largest-N fully-3D NM-ROM with EQ hyper-reduction." Barnett-Farhat is 17M DoF but uses ECSW (not EQ) and quadratic manifold (not learned). Cicci-Fresca is 39K 3D elastodynamics with learned HR. Xu-Duraisamy is 506K 3D ship non-intrusive (no projection). Qualifier must exclude each of these by explicit criterion.
2. "First to apply one architecture across Poisson + Heat + Burgers + NS." Bonneville-et-al-2024 survey covers many PDEs with LaSDI family (non-intrusive). Correct claim: "first to apply a single decoder architecture unchanged across this PDE suite in a projection-based NM-ROM with hyper-reduction."
3. "LinearCP guarantees bounded GN Hessian condition number." Proof must state: assumption that W_dir has full column rank (confirm empirically on trained weights across all eight PDEs); whether the bound holds everywhere or only on the training manifold; exact constants if possible.
4. "Cold-start GN works across all eight PDEs." Scope correctly: cold-start for each Poisson solve; warm-start from previous timestep for time-dependent PDEs. Thesis text distinguishes the two cases; universality claim does not conflate them.
5. "Same recipe unchanged across PDEs." Diff `poisson_vitsep_linearcp.py`, `nm_rom_heat_vitcp.py`, `nm_rom_burgers_vitcp.py`, `nm_rom_burgers_3d_vitcp.py`. Structural differences beyond hyperparameters must be documented in §9 and Appendix C, not papered over.

### Workflow per section

1. Write the section with all claims.
2. Extract claims to the registry.
3. Verify each claim (recompute, reread, re-derive).
4. Rewrite the section against verified claims.
5. Pre-submission audit of the full registry.

## 8. Writing style specification

v2 is written in the v1 voice, dialed up to a NeurIPS-academic register.

### What stays from v1

- Direct, unhedged claims. No "we believe" / "it appears" / "to the best of our knowledge."
- Derivations over formula dumps — Step 1 / Step 2 / Step 3 pattern.
- Named quantities with dimensions on every matrix; physical interpretation after every equation.
- Numbered inline justifications ("Three reasons..." / "Two properties follow...") — load-bearing structural device.
- Bold for the key noun, italics for the emphasized word.
- Contrast framing — "The CP gather is constant in z, but ∂h/∂z is the Jacobian of the MLP."
- Opinions made explicit where the literature has been unclear — *kept*, provided they're defensible.

### What is dialed up toward academic

- **Headers:** v1's questions become noun phrases that still carry the argument. "Why A Deep MLP on z Breaks GN" → "Deep MLPs Break Gauss-Newton Convergence."
- **Voice:** second person "you compute" → first person plural "we compute" or "the solver computes." Never "I."
- **Performance phrases out.** "Read this slowly", "That's the whole game", "The fix is one matrix" — the observation these deliver stays; the applause framing goes. "The fix is one matrix" → "A single matrix — a linear skip connection — suffices."
- **In-body rhetorical questions → declarative.** "Why does the ViT work but the CP fail?" → "The difference between the working ViT decoder and the failing CP decoder is the depth of the nonlinear path."
- **Em-dashes thinned** where they replace periods; kept where they replace colons or parentheticals.
- **Parenthetical asides:** kept when they deliver content (cost complexities, dimensions); cut when they're only voice ("which is obvious once you see it").

### Concrete example — v1 vs v2 register

*v1:* "You can see this happen. Cases 1 and 4, where the target z* is "near" the origin in the MLP's well-behaved region, converged fine. Cases 2 and 3 (different frequency triples) land in parts of latent space where the MLP's Jacobian is pathological, and GN never gets there."

*v2:* "This failure mode is directly observable. Cases 1 and 4, whose target z* lies near the origin in the MLP's well-conditioned region, converge without incident. Cases 2 and 3 — at different frequency triples — land in regions of latent space where the MLP Jacobian is ill-conditioned, and Gauss-Newton fails to reach them."

Same argument, same contrast framing, same em-dash aside. Register shifted; voice preserved.

### What v2 does not do

- No "it is well-known that", "it has been shown that", "to the best of our knowledge".
- No throat-clearing transitions ("Furthermore,", "Moreover,", "In conclusion,") — replaced with logical connectives.
- No abstract theorem-proof blocks that skip the reasoning. Propositions stated in v1 voice: short, specific, followed by a prose proof sketch.

## 9. Figures and assets inherited from v1

- `plots/tradeoff_pareto.png` — 6-keep Pareto plot for Poisson-3D (used in §11 ablations and Appendix D).
- TikZ encoder-decoder diagram from v1 §8 (augmented for §2 with multi-channel variant).
- 17-row sweep table `tab:sweep` from v1 (moves to Appendix D).

## 10. New figures required for v2

- **Teaser figure (§1):** unified Pareto plot — one colored curve per PDE, all eight overlaid.
- **Architecture figure (§2):** v1 TikZ + multi-channel variant callout.
- **Per-regime results figure (§9 or §10):** three panels, one per physics regime, showing rel-L² and speedup across PDEs.
- **Differentiation table (§12):** paper × property grid.
- **Resolution-scaling figure (Appendix F):** rel-L² and speedup vs FOM dimension for each PDE that has a resolution ladder.

## 11. Success criteria

The design is successful if v2:
- Reads as a v1 extension to anyone familiar with v1 — the inner chapters are recognizable.
- Lands cleanly in NeurIPS format — intro + contributions + related work + takeaway, all conventional.
- Supports every claim against the registry — nothing in the paper is unbacked.
- Is robust to partial experiment completion — if NS-3D-64 doesn't finish, the paper's argument stands with seven PDEs; if Burgers-3D-64 doesn't finish, the scale claim tightens to "largest-N at 64³ across several regimes."
- Preserves the v1 writing voice in a tuned-up register.

## 12. Open questions — tracked for implementation phase

- Exact per-channel CP architecture for NS pressure channel — sharing the encoder's CLS token vs. independent latent subspace.
- Formal proposition phrasing — scope of "bounded condition number" (uniform across latent space vs. within trained region).
- Which POD baseline to include in §10 — reported numbers from literature (safe) vs. re-run (stronger but expensive).
- Whether Heat-2D gets its own code or reuses Heat-3D at N_z=1 (data-generation shortcut).

## 13. Deliverables

1. This design doc (approved by user before implementation plan).
2. Implementation plan produced by writing-plans skill — section-by-section writing tasks, ordered by dependency.
3. Claims registry (`architecture-paper/claims_registry.md`) maintained alongside the LaTeX source.
4. New LaTeX source at `architecture-paper/neurips2026_submission.tex` with all 13 sections. v1 source at `architecture-paper/tahmids_paper_final.tex` is preserved unchanged as the frozen v1 reference.
5. Updated figures at `architecture-paper/plots/` — unified Pareto (`unified_pareto.png`), augmented architecture diagram (TikZ inline), differentiation table (TikZ or LaTeX `booktabs`), per-regime results figure, resolution-scaling figure.
6. All appendices A-F inlined in `neurips2026_submission.tex` or as separate included files `architecture-paper/appendix_{A..F}.tex`.
7. No changes to experiment source code (`Poisson-*/`, `Heat-3D/`, `Burgers-*/`, `NavierStokes-*/`) as part of this spec — those are a separate effort. This spec governs paper text and figure production only.
