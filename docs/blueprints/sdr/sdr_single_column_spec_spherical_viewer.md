# SDR Single-Column Blueprint (Phase 1, Updated)

Goal: Implement a **single-column** SDR learning stack with path integration on a 2D torus (azimuth/elevation), feature↔phase associative memory, optional feature↔feature co-occurrence, a minimal **embodied** environment that orbits a single object, and scrutable counterfactual logging. Depth, texture, color, curvature, etc. are treated as **features** (encoded → SDR) and can be **re-rendered** on a counterfactual canvas. This is the foundation for later multi-column consensus and context.

---

## File Structure (single-column subset)
```
src/tbp/monty/frameworks/sdr/
  __init__.py
  encoders.py               # HebbianSPEncoder, FeaturePrototypeBank (sprites for canvas)
  phase.py                  # PhaseGridSDR (grid modules + PI), PhaseToWorldMapper (cell→(φ,θ))
  assoc.py                  # AssocA_FP, AssocA_PF, AssocA_PP, AssocA_FF (sparse; row-wise Top-K)
  fusion.py                 # PhaseBeliefFusion (product-of-experts: prior + landmark)
  belief.py                 # BeliefPacket (expose logits/SDRs to motor/policy)
  learning_single.py        # SDRLearningModuleSingle (orchestrates this phase)
  logger_counterfactual.py  # CounterfactualCanvasLogger (text-mode + optional live)
  counters.py               # topk_block, entropy, peakiness, pruning, clip

src/tbp/monty/frameworks/motors/
  __init__.py
  motion_adapter.py         # TorusMotionAdapter (Δazimuth,Δelevation → v_t on torus)
  policies.py               # ActiveSensingPolicySingle (entropy-min; tiny action set)
  systems.py                # GridTorusMotorSystem (executes actions; exposes egomotion)

src/tbp/monty/frameworks/sensors/
  __init__.py
  feature_heads.py          # RGBEdges, DepthEdges, ColorClusters, CurvatureApprox, etc.

src/tbp/monty/frameworks/environments/
  __init__.py
  spherical_object_viewer.py# SphericalObjectViewerEnv (embodied orbiting camera)

benchmarks/configs/
  sdr_single_column_demo.py # Benchmark experiment config

docs/
  sdr_single_column_spec.md # Dev doc built from this prompt
```
---

## Embodied Environment (Spherical, “Baby-with-a-Toy”)

We orbit a camera around a centered object using **spherical** parameters with fixed radius for Phase 1. Navigation changes **pose** (azimuth/elevation), not object position.

- Object set: O = {“025_mug”, “011_banana”, …}
- View parameters: radius ρ (fixed for Phase 1), azimuth φ ∈ [0,2π), elevation θ ∈ [θ_min, θ_max]
- Actions (discrete or continuous): Δφ = {±δ_φ}, Δθ = {±δ_θ}; optional zoom Δρ for future phases
- Egomotion per step: (Δφ, Δθ) (and Δρ if enabled)
- Observations (modular): {"rgb", "depth", "mask", "albedo", "normals"} + {"view_params", "egomotion"}

**Why spherical (φ,θ) only?** It matches a biological “minimal” two-DoF orientation (eyes/head/whiskers/fingertip patches), maps cleanly to a **2D torus** for grid modules, and simplifies Phase 1. Distance (ρ) and roll can be added later (as features or via a context module).

---

## Core Representations & Notation

### Feature SDR
- Dimension D, binary, k_f ≈ 0.02D active.
- $f_{\mathrm{SDR}} \in \{0,1\}^D$ from `HebbianSPEncoder`.
- Feature channels (edges/depth/color/curvature/texture) first produce per-channel vectors → concatenated → encoded to SDR.

### Phase SDR (allocentric, torus of azimuth/elevation)
- M grid modules, each with B_m discrete cells; total P = Σ_m B_m.
- Continuous module phase $\boldsymbol\phi_m = (\phi_m,\theta_m) \in [0,1)^2$ (2D unit torus).
- Discrete bump per module (Top-K_m), concatenated: $g_{\mathrm{SDR}} \in \{0,1\}^P$, k_g ≈ 0.02P.

### Associative Arrays (sparse; row-wise Top-K pruning)
- $A_{FP} \in \mathbb{R}^{P \times D}$  (feature→phase; landmark voting)
- $A_{PF} \in \mathbb{R}^{D \times P}$  (phase→feature; completion/generation)
- $A_{PP} \in \mathbb{R}^{P \times P}$  (phase→phase; continuity/dynamics)
- $A_{FF} \in \mathbb{R}^{D \times D}$  (feature→feature; composition/co-occurrence; optional in Phase 1)

### Logits vs SDRs
- Logits: $\hat g_{\mathrm{logits}} \in \mathbb{R}^P,\ \hat f_{\mathrm{logits}} \in \mathbb{R}^D$ (dense scores)
- SDRs: $g_{\mathrm{SDR}}, f_{\mathrm{SDR}} \in \{0,1\}^{(\cdot)}$ (binarized via Top-K)

### Hebbian Learning (binary co-activity with decay)
$$
A_{ij} \leftarrow (1-\gamma)\,A_{ij} + \eta\, x_i\, y_j
\quad \text{then row-wise Top-}K\ \text{pruning.}
$$

---

## Grid-Module Kinematics (Path Integration on Torus)

**Motor→Torus velocity adapter.**  
The motor system produces egomotion $(\Delta\phi, \Delta\theta)$ per step. We map to a **torus velocity** $v_t \in \mathbb{R}^2$ via a scale $\kappa$ and time step $\Delta t$:
$$
v_t = \kappa \cdot \begin{bmatrix}\Delta\phi \\ \Delta\theta\end{bmatrix} / \Delta t
$$
For a fixed frame rate, absorb $\Delta t$ into $\kappa$.

**Per module $m$ update**
$$
\boldsymbol\phi_m \leftarrow \big(\boldsymbol\phi_m + R_m S_m\, v_t\, \Delta t \big) \bmod 1
$$
- $R_m$: 2×2 rotation (module lattice orientation; fixed)
- $S_m$: 2×2 scale/stretch (module periods; fixed)

**Discrete phase SDR**
$$
g_{\mathrm{SDR}} = \bigoplus_{m=1}^{M} \mathrm{TopK}_m\!\big(\mathrm{bump}(\boldsymbol\phi_m)\big)
$$

**Pseudocode**
for m in modules:
    phi[m] = (phi[m] + R[m]*S[m] @ v_t * dt) % 1.0
    g_m = topk_bump(phi[m], K_gm)   # binary bump per module
g_sdr = concat(g_1, ..., g_M)

---

## Inference Pipeline (single column)

1) **Encode features**
$$
f_{\mathrm{SDR}} = \mathrm{Encoder}(x_t)
$$
(Where $x_t$ is built from enabled feature channels: edges, depth, color, curvature, …)

2) **Motion prior (phase continuity)**
$$
g_{\mathrm{prior,logits}} = A_{PP}\, g_{\mathrm{SDR,prev}}
$$

3) **Landmark evidence (features→phase)**
$$
g_{\mathrm{feat,logits}} = A_{FP}\, f_{\mathrm{SDR}}
$$

4) **Belief fusion (product-of-experts via logit add)**
$$
g_{\mathrm{post,logits}} = \alpha\, g_{\mathrm{prior,logits}} + \beta\, g_{\mathrm{feat,logits}}
$$
$$
g_{\mathrm{SDR}} = \mathrm{TopK}_g\!\big(\mathrm{clip}(g_{\mathrm{post,logits}})\big)
$$

5) **Completion (phase→features)**
$$
\hat f_{\mathrm{logits}} = A_{PF}\, g_{\mathrm{SDR}}, \quad
\hat f_{\mathrm{SDR}} = \mathrm{TopK}_f\!\big(\hat f_{\mathrm{logits}}\big)
$$

6) **Optional feature blending**
$$
f_{\mathrm{blend,logits}} = \lambda f_{\mathrm{SDR}} + \mu\, \hat f_{\mathrm{SDR}},\quad
f_{\mathrm{SDR,next}} = \mathrm{TopK}_f\!\big(f_{\mathrm{blend,logits}}\big)
$$

**Pseudocode**
```
f_sdr   = encoder.encode(x_t)
g_prior = A_PP @ g_prev_sdr
g_feat  = A_FP @ f_sdr
g_post  = α*g_prior + β*g_feat
g_sdr   = topk_block_g(clip_logits(g_post))

f_hat_logits = A_PF @ g_sdr
f_hat_sdr    = topk_block_f(f_hat_logits)

# Optional Blend
f_next = topk_block_f(λ*f_sdr + μ*f_hat_sdr)
```
---

## Learning Updates (binary events)

$$
\begin{aligned}
A_{FP} &\leftarrow (1-\gamma_{fp})A_{FP} + \eta_{fp}\, f_{\mathrm{SDR}}\, g_{\mathrm{SDR}}^\top \\
A_{PF} &\leftarrow (1-\gamma_{pf})A_{PF} + \eta_{pf}\, g_{\mathrm{SDR}}\, f_{\mathrm{SDR}}^\top \\
A_{PP} &\leftarrow (1-\gamma_{pp})A_{PP} + \eta_{pp}\, g_{\mathrm{SDR,prev}}\, g_{\mathrm{SDR}}^\top \\
A_{FF} &\leftarrow (1-\gamma_{ff})A_{FF} + \eta_{ff}\, f_{\mathrm{SDR,prev}}\, f_{\mathrm{SDR}}^\top
\end{aligned}
$$

**Pseudocode**
```
hebbian(A_FP, f_sdr, g_sdr, η_fp, γ_fp); row_prune(A_FP, K_FP)
hebbian(A_PF, g_sdr, f_sdr, η_pf, γ_pf); row_prune(A_PF, K_PF)
hebbian(A_PP, g_prev_sdr, g_sdr, η_pp, γ_pp); row_prune(A_PP, K_PP)
if use_AFF:
    hebbian(A_FF, f_prev_sdr, f_sdr, η_ff, γ_ff); row_prune(A_FF, K_FF)
```
---

## Motor Policy (single-column active sensing)

We pick actions that reduce phase uncertainty and trigger loop closure.

Predict next-phase under action $a$:
$$
g_{\text{next,logits}}(a) = T_a\!\big(g_{\mathrm{post,logits}}\big)
$$

Counterfactual features:
$$
f^{(cf)}(a) = \mathrm{TopK}_f\!\big(A_{PF}\, \mathrm{TopK}_g(g_{\text{next,logits}}(a))\big)
$$

Posterior with expected evidence:
$$
g_{\text{post2,logits}}(a) = g_{\text{next,logits}}(a) + A_{FP}\, f^{(cf)}(a)
$$

Utility:
$$
U(a) = \big[H(g_{\mathrm{post,logits}}) - H(g_{\text{post2,logits}}(a))\big] + w_{\text{loop}}\,\mathrm{peak}(A_{FP} f^{(cf)}(a)) - w_{\text{cost}}\|a\|
$$

**Pseudocode**
```
best = None
for a in action_set:
    g_next  = phase.roll_logits(g_post, a)  # torus shift in (φ,θ)
    f_cf    = topk_block_f(A_PF @ topk_block_g(g_next))
    g_post2 = g_next + A_FP @ f_cf
    score   = entropy(g_post) - entropy(g_post2) + w_loop*peakiness(A_FP @ f_cf) - w_cost*norm(a)
    best    = max(best, (score, a))
a_star = best[1]
obs, info = env.step(a_star)               # info["egomotion"] = (Δφ,Δθ)
v_t = motion_adapter.to_torus_velocity(info["egomotion"], dt)
```
---

## Counterfactual Logging (scrutability)

For top-$K$ hypotheses $j$ in $g_{\mathrm{post,logits}}$:
$$
\hat f^{(j)}_{\mathrm{SDR}} = \mathrm{TopK}_f\!\big(A_{PF}\, e_j\big)
$$

We **re-render** predicted features channel-wise (edges/depth/color/curvature, etc.), placing them at the allocentric coordinates of cell $j$; alpha is proportional to belief (softmax of logits at $j$). This yields a belief-weighted **ghost** of the object before full observation; loop-closure snaps sharpen it.

**Pseudocode**
```
for j, pj in topk_items(g_post, Kp):
    f_cf = topk_block_f(A_PF @ one_hot(j), Kf_canvas)
    # Each enabled canvas head draws its modality:
    for head in canvas_heads:
        head.draw(f_cf, world_coords(cell=j), alpha=softmax(g_post)[j], canvas=canvas)
```
---

## BeliefPacket (motor-facing interface)

Expose to policy/motor:
- `g_post_logits`, `g_sdr`, `f_sdr`
- handles: `A_FP`, `A_PF`, `phase.roll_logits(a)`
- helpers: `topk_block_g`, `topk_block_f`, `entropy`, `peakiness`, `clip_logits`
- egomotion adapter handle (optional) for lookahead scoring

---

## SphericalObjectViewerEnv (embodied environment)

- Camera orbits a centered object by updating (φ, θ) per action; radius ρ fixed in Phase 1.
- Emits observations: selected feature channels (rgb/depth/…).
- Emits `info["egomotion"] = (Δφ, Δθ)` and `info["view_params"] = (ρ, φ, θ)`.

**Actions**
TURN_LEFT/RIGHT: Δφ = ±δ_φ
TILT_UP/DOWN:    Δθ = ±δ_θ
NEXT_OBJECT:     swap object (episode boundary or mid-episode for surprise tests)

---

## TorusMotionAdapter (motor→phase glue)

Maps egomotion to torus velocity:
$$
v_t = \kappa \cdot [\Delta\phi,\ \Delta\theta]^\top / \Delta t
$$
Choose $\kappa$ so that a typical action step moves ~1–2 phase cells per module (tunable).

---

## SDRLearningModuleSingle: Orchestration (Updated)

**Pseudocode**
```
class SDRLearningModuleSingle(LearningModule):
    def init(self, params):
        self.encoder = HebbianSPEncoder(params.encoder, feature_heads=params.feature_heads)
        self.phase   = PhaseGridSDR(params.phase)
        self.A_FP    = AssocA_FP(params.assoc)
        self.A_PF    = AssocA_PF(params.assoc)
        self.A_PP    = AssocA_PP(params.assoc)
        self.A_FF    = AssocA_FF(params.assoc) if params.use_aff else None
        self.fusion  = PhaseBeliefFusion(params.fusion)
        self.motion  = TorusMotionAdapter(params.motion)  # NEW
        self.motor   = GridTorusMotorSystem(params.motor,
                                            ActiveSensingPolicySingle(params.motor_pol))
        self.logger  = CounterfactualCanvasLogger(params.logger, canvas_heads=params.canvas_heads)
        self.g_prev_sdr = zeros(P); self.f_prev_sdr = zeros(D)

    def step(self, obs, info, ctx=None):
        # 0) Egomotion → torus velocity, then update continuous phase
        v_t = self.motion.to_torus_velocity(info["egomotion"], dt=self.phase.dt)
        self.phase.update_with_velocity(v_t, dt=self.phase.dt)

        # 1) Encode features (compose enabled heads → vector → SP encoder → SDR)
        x_t   = build_feature_vector(obs, heads=self.encoder.heads)
        f_sdr = self.encoder.encode(x_t)

        # 2) Priors & evidence
        g_prior = self.A_PP @ self.g_prev_sdr
        g_feat  = self.A_FP @ f_sdr

        # 3) Fusion → posterior phase SDR
        g_post = self.fusion.fuse(g_prior, g_feat, α=self.fusion.α, β=self.fusion.β)
        g_sdr  = topk_block_g(clip_logits(g_post), self.phase.K_per_module)

        # 4) Completion
        f_hat_logits = self.A_PF @ g_sdr
        f_hat_sdr    = topk_block_f(f_hat_logits)

        # 5) Learning (binary, pruned)
        hebbian(self.A_FP, f_sdr,          g_sdr,          self.A_FP.η, self.A_FP.γ); row_prune(self.A_FP, self.A_FP.K_row)
        hebbian(self.A_PF, g_sdr,          f_sdr,          self.A_PF.η, self.A_PF.γ); row_prune(self.A_PF, self.A_PF.K_row)
        hebbian(self.A_PP, self.g_prev_sdr, g_sdr,         self.A_PP.η, self.A_PP.γ); row_prune(self.A_PP, self.A_PP.K_row)
        if self.A_FF is not None:
            hebbian(self.A_FF, self.f_prev_sdr, f_sdr,     self.A_FF.η, self.A_FF.γ); row_prune(self.A_FF, self.A_FF.K_row)

        # 6) Logging (includes reconstruction/self-consistency metrics)
        self.logger.tick(f_sdr, g_sdr, g_post, {'PF': self.A_PF}, ctx, obs=obs)

        # 7) Motor loop (choose next action)
        belief = BeliefPacket(g_post_logits=g_post, g_sdr=g_sdr, f_sdr=f_sdr,
                              A_FP=self.A_FP, A_PF=self.A_PF, phase=self.phase, helpers=...)
        action = self.motor.policy.choose(belief)
        obs_next, state_next, info_next = self.motor.env.step(action)

        # 8) Advance
        self.g_prev_sdr = g_sdr
        self.f_prev_sdr = f_sdr

        return {'obs': obs_next, 'info': info_next, 'action': action, 'g_sdr': g_sdr}
```
---

## Benchmark Config (single-column demo; spherical env)

**File:** `benchmarks/configs/sdr_single_column_demo.py`

- Environment: `SphericalObjectViewerEnv` with objects (e.g., YCB mug/banana), image size 128×128, δ_φ, δ_θ steps.
- Sensor “feature heads”: enable edges + depth edges first; color can be added.
- Motor: `GridTorusMotorSystem` + `ActiveSensingPolicySingle` (lookahead 1).
- Learning module params: D=4096, K_f≈0.02D; M=4, B=512, K_g per module≈10; $η,\gamma$ and row budgets as below.

---

## Metrics to Log (per episode CSV)

- Reconstruction (counterfactual canvas vs. observed): per-step Jaccard/F1/cosine; belief-weighted Jaccard (canvas); AUC over steps.
- Self-consistency: phase entropy $H(g_{\mathrm{post}})$ (start/end/drop), overlaps $O^g,O^f$, transition score $\ell^{PP}$, closed-loop feature score $\ell^{FPF}$, peakiness.
- Health: average row degree of $A_{FP},A_{PF},A_{PP}$ vs. budgets; clip statistics.

---

## Tests & Smoke Checks

- `test_topk_block()`: per-module Top-K respects budgets; bump contiguity.
- `test_hebbian_row_prune()`: row degree ≤ K_row after updates.
- `test_phase_roll()`: torus wrap-around correctness for `roll_logits`.
- `test_fusion_entropy()`: entropy decreases when prior and landmark agree.
- `smoke_loop_closure()`: induce drift, add landmark; verify snap in $g_{\mathrm{SDR}}$ and Jaccard spike.

---

## Suggested Parameter Defaults

- Feature sparsity: $k_f \in [0.015D,\,0.03D]$.
- Phase sparsity: per-module $K_g \in [8,\,16]$ for $B_m≈512$.
- Row budgets: $K_{FP}=K_{PF}\in[16,32]$, $K_{PP}\in[8,16]$, $K_{FF}\in[8,24]$ (if enabled).
- Learning rates: $\eta_{\text{fp}}=\eta_{\text{pf}}=0.10$, $\eta_{\text{pp}}=0.05$, $\eta_{\text{ff}}=0.05$.
- Decay: $\gamma \in [5\!\times\!10^{-4},\,10^{-3}]$.
- Fusion: $\alpha=\beta=1.0$, logit clip ±12.
- Motion adapter: choose $\kappa$ so one TURN step ≈ 1–2 phase cells shift per module.

---

## What Comes Next

- **Readout evaluation**: freeze SDR, dump per-episode representations (mean of $f_{\mathrm{SDR}}$ or $\hat f_{\mathrm{logits}}$), fit a tiny readout (prototype or L1 logistic), and report accuracy/AUROC/entropy trends.
- **Phase 2 (multi-column)**: add `consensus.py`, per-column maps, product-of-experts across columns → shared $g^\*$; counterfactual canvas at the shared belief.
- **Phase 3 (context)**: add $c_{\mathrm{SDR}}$ and maps $A_{CP},A_{CF}$; inject metronome/attention/scene codes; extend behavior modeling and counterfactuals.

