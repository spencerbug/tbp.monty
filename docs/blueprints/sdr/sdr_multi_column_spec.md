# Multi-Column SDR Learning Module: Design Prompt for Copilot

This document summarizes the architecture, algorithms, and file structure for implementing a **multi-column SDR learning system** in Monty.  

---

## File Structure

```
src/tbp/monty/frameworks/sdr/
   __init__.py
   encoders.py               # HebbianSPEncoder, FeaturePrototypeBank (prototype sprites for scrutability)
   phase.py                  # PhaseGridSDR (grid modules + PI), PhaseToWorldMapper (coords)
   assoc.py                  # AssocA_FP, AssocA_PF, AssocA_PP, AssocA_FF (sparse, row-wise Top-K pruning)
   fusion.py                 # PhaseBeliefFusion (logit add = product-of-experts within a column)
   consensus.py              # ConsensusManager (multi-column product-of-experts over shared phase space)
   belief.py                 # BeliefPacket (expose logits/SDRs + helpers to motor)
   learning.py               # SDRLearningModule (multi-column orchestrator; plugs into Monty)
   logger_counterfactual.py  # CounterfactualCanvasLogger (text-mode + optional live canvas)
   counters.py               # topk_block, entropy, peakiness, pruning, sparse ops
   motors/
      __init__.py
      policies.py          # ActiveSensingPolicy
      systems.py           # GridTorusMotorSystem
src/tbp/monty/frameworks/sensors/
   __init__.py
   torus_adapter.py # TorusProjectionSensorAdapter (sensor-specific 3D→2D torus charting)
benchmarks/configs/
   sdr_multi_column_demo.py # Benchmark experiment config (wires modules + params)
docs/
   sdr_multi_column_spec.md # Developer facing doc built from this prompt
```

---

## Core Representations & Notation

### Feature SDRs
- Dimension $$D$$, binary, $$k \approx 0.02D$$ active.
- Encoder produces $$f_{\mathrm{SDR}} \in \{0,1\}^D$$.

### Phase SDRs (allocentric)
- $$M$$ grid modules, each with $$B_m$$ phase cells; total $$P=\sum_m B_m$$.
- Continuous module phase $$\boldsymbol\phi_m \in [0,1)^2$$ (2D unit torus).
- Discretized to a bump per module; concatenation yields $$g_{\mathrm{SDR}} \in \{0,1\}^P$$.

### Context SDRs (optional)
- Environment/task code $$c$$ with its own sparsity budget; used to gate learning or bind associations.

### Associative Arrays (sparse, pruned rows)
- Feature→Phase: $$A_{FP} \in \mathbb{R}^{P \times D}$$
- Phase→Feature: $$A_{PF} \in \mathbb{R}^{D \times P}$$
- Phase→Phase (continuity): $$A_{PP} \in \mathbb{R}^{P \times P}$$
- Feature→Feature (composition): $$A_{FF} \in \mathbb{R}^{D \times D}$$

### Logits vs SDRs
- Logit fields (dense scores): $$\hat g_{\mathrm{logits}} \in \mathbb{R}^P,\ \hat f_{\mathrm{logits}} \in \mathbb{R}^D$$
- SDRs (binary Top-K): $$g_{\mathrm{SDR}}, f_{\mathrm{SDR}} \in \{0,1\}^{(\cdot)}$$

### Hebbian Learning (binary co-activity with decay)
$$
A_{ij} \leftarrow (1-\gamma)A_{ij} + \eta\, x_i\, y_j
\quad\text{followed by row-wise Top-}K\text{ pruning}
$$

---

## Grid-Module Kinematics (Path Integration)

For module $$m$$:
$$
\boldsymbol\phi_m \leftarrow (\boldsymbol\phi_m + R_m S_m\, \mathbf{v}_t\, \Delta t) \bmod 1
$$
$$
g_{\mathrm{SDR}} = \bigoplus_{m=1}^{M} \mathrm{TopK}_m\!\big(\mathrm{bump}(\boldsymbol\phi_m)\big)
$$

**Pseudocode**
```
for m in modules:
   phi[m] = (phi[m] + R[m]*S[m]v_tdt) % 1.0
   g_m = topk_bump(phi[m], K_gm) # binary bump per module
   g_sdr = concat(g_1, ..., g_M) # phase SDR (binary)
```

---

## Intra-Column Inference Pipeline (single column c)

1) **Feature encoding**
$$
f^{(c)}_{\mathrm{SDR}} = \mathrm{Encoder}^{(c)}(x^{(c)}_t)
$$

2) **Motion prior**
$$
g^{(c)}_{\mathrm{prior,logits}} = A^{(c)}_{PP}\, g^{(c)}_{\mathrm{SDR,prev}}
$$

3) **Landmark evidence (features→phase)**
$$
g^{(c)}_{\mathrm{feat,logits}} = A^{(c)}_{FP}\, f^{(c)}_{\mathrm{SDR}}
$$

4) **Belief fusion (product-of-experts via logit add)**
$$
g^{(c)}_{\mathrm{post,logits}} = \alpha\, g^{(c)}_{\mathrm{prior,logits}} + \beta\, g^{(c)}_{\mathrm{feat,logits}}
$$
$$
g^{(c)}_{\mathrm{SDR}} = \mathrm{TopK}_g\!\big(g^{(c)}_{\mathrm{post,logits}}\big)
$$

5) **Completion (phase→features)**
$$
\hat f^{(c)}_{\mathrm{logits}} = A^{(c)}_{PF}\, g^{(c)}_{\mathrm{SDR}}, \quad
\hat f^{(c)}_{\mathrm{SDR}} = \mathrm{TopK}_f\!\big(\hat f^{(c)}_{\mathrm{logits}}\big)
$$

6) **Optional feature blending**
$$
f^{(c)}_{\mathrm{blend,logits}} = \lambda f^{(c)}_{\mathrm{SDR}} + \mu \hat f^{(c)}_{\mathrm{SDR}},\quad
f^{(c)}_{\mathrm{SDR,next}} = \mathrm{TopK}_f(f^{(c)}_{\mathrm{blend,logits}})
$$

**Pseudocode**
```
f_sdr[c] = encoder[c].encode(x_t[c])
g_prior[c] = A_PP[c] @ g_prev_sdr[c]
g_feat[c] = A_FP[c] @ f_sdr[c]
g_post[c] = αg_prior[c] + βg_feat[c]
g_sdr[c] = topk_block_g(g_post[c])
f_hat_logits = A_PF[c] @ g_sdr[c]
f_hat_sdr = topk_block_f(f_hat_logits)
f_sdr_next[c] = topk_block_f(λf_sdr[c] + μf_hat_sdr) # optional
```


---

## Multi-Column Voting / Shared Phase Belief (Consensus)

We align columns by **combining their phase beliefs in shared allocentric space** (state alignment; weights stay column-local).

### Local per-column beliefs (logits)
For each column $$c$$:
$$
\tilde g^{(c)} = \alpha\, A^{(c)}_{PP}\, g^{(c)}_{\mathrm{SDR,prev}} + \beta\, A^{(c)}_{FP}\, f^{(c)}_{\mathrm{SDR}}
$$

### Product-of-Experts (logit add) across columns
Let $$\Pi^{(c\to *)}$$ project column $$c$$ logits into shared phase coordinates (identity if indices already match):
$$
g^\*_{\mathrm{logits}} = \gamma\, g_{\mathrm{PI}} + \zeta\, g_{\mathrm{neigh}} + \sum_{c=1}^C w_c\, \Pi^{(c\to *)}\!\big(\tilde g^{(c)}\big)
$$
- $$g_{\mathrm{PI}}$$: optional global PI prior
- $$g_{\mathrm{neigh}}$$: optional neighborhood smoothing kernel in shared space
- $$w_c$$: confidence per column (e.g., inverse-entropy weights)
$$
g^\*_{\mathrm{SDR}} = \mathrm{TopK}_g\!\big(g^\*_{\mathrm{logits}}\big)
$$

### Feedback to columns (alignment + completion)
Project consensus back via $$\Pi^{(*\to c)}$$:
$$
g^{(c)}_{\mathrm{align,logits}} = \rho\, \Pi^{(c\to *)}\!(g^{(c)}_{\mathrm{SDR}}) + \kappa\, \Pi^{(*\to c)}\!\big(g^\*_{\mathrm{logits}}\big)
$$
$$
g^{(c)}_{\mathrm{SDR}} \leftarrow \mathrm{TopK}_g\!\big(g^{(c)}_{\mathrm{align,logits}}\big)
$$
Then complete features with aligned phase and lateral feature glue:
$$
\hat f^{(c)}_{\mathrm{logits}} = A^{(c)}_{PF}\, g^{(c)}_{\mathrm{SDR}}
$$
$$
f^{(c)}_{\mathrm{SDR}} \leftarrow \mathrm{TopK}_f\!\big(\lambda f^{(c)}_{\mathrm{SDR}} + \mu\, \hat f^{(c)}_{\mathrm{SDR}} + \nu\, A^{(c)}_{FF} f^{(c)}_{\mathrm{SDR}}\big)
$$

### Confidence weights
Entropy-based weighting:
$$
w_c \propto \exp\!\big(-\tau\, H(\tilde g^{(c)})\big),\quad
H(z)=-\sum_i \mathrm{softmax}(z)_i \log \mathrm{softmax}(z)_i
$$
Normalize $$\{w_c\}$$ each tick.

**Pseudocode (ConsensusManager.forward)**

Inputs: list of per-column logits tilde_g[c], projections Π(c->), Π(->c)
```
g_star = γg_PI + ζg_neigh
for c in columns:
g_star += w[c] * project_to_shared(tilde_g[c], c)
g_star_sdr = block_topk_shared(g_star, per_module_K)
```

Feedback:
```
for c in columns:
   align_logits = ρproject_from_col(g_sdr[c], c) + κproject_from_shared(g_star, c)
   g_sdr[c] = block_topk_col(align_logits, per_module_K_c)
   f_hat = A_PF[c] @ g_sdr[c]
   f_sdr[c] = block_topk_f(λf_sdr[c] + μf_hat + ν*(A_FF[c] @ f_sdr[c]), Kf_c)
```


---

## Learning (Binary Events; Consensus-Gated)

Only reinforce where aligned with consensus (implicit via the aligned $$g^{(c)}_{\mathrm{SDR}}$$):

$$
\begin{aligned}
A^{(c)}_{FP} &\leftarrow (1-\gamma_{fp})A^{(c)}_{FP} + \eta_{fp}\, f^{(c)}_{\mathrm{SDR}} \big(g^{(c)}_{\mathrm{SDR}}\big)^\top \\
A^{(c)}_{PF} &\leftarrow (1-\gamma_{pf})A^{(c)}_{PF} + \eta_{pf}\, g^{(c)}_{\mathrm{SDR}} \big(f^{(c)}_{\mathrm{SDR}}\big)^\top \\
A^{(c)}_{PP} &\leftarrow (1-\gamma_{pp})A^{(c)}_{PP} + \eta_{pp}\, g^{(c)}_{\mathrm{SDR,prev}} \big(g^{(c)}_{\mathrm{SDR}}\big)^\top \\
A^{(c)}_{FF} &\leftarrow (1-\gamma_{ff})A^{(c)}_{FF} + \eta_{ff}\, f^{(c)}_{\mathrm{SDR,prev}} \big(f^{(c)}_{\mathrm{SDR}}\big)^\top
\end{aligned}
$$

**Pseudocode**
```
for c in columns:
   hebbian(A_FP[c], f_sdr[c], g_sdr[c], η_fp, γ_fp); row_prune(A_FP[c], K_FP)
   hebbian(A_PF[c], g_sdr[c], f_sdr[c], η_pf, γ_pf); row_prune(A_PF[c], K_PF)
   hebbian(A_PP[c], g_prev_sdr[c], g_sdr[c], η_pp, γ_pp); row_prune(A_PP[c], K_PP)
   hebbian(A_FF[c], f_prev_sdr[c], f_sdr[c], η_ff, γ_ff); row_prune(A_FF[c], K_FF)
```


---

## Motor Policy: Active Sensing

Choose actions to reduce ambiguity and trigger loop closure.

### Counterfactual scoring for an action $$a$$
Predict next-phase under $$a$$:
$$
g_{\text{next,logits}}(a) = T_a\!\big(g^\*_{\mathrm{logits}}\big)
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
U(a)=\big[H(g^\*_{\mathrm{logits}})-H(g_{\text{post2,logits}}(a))\big] + w_{\text{loop}}\,\mathrm{peak}(A_{FP} f^{(cf)}(a)) - w_{\text{cost}}\|a\|
$$

**Pseudocode**
```
for a in action_set:
   g_next = phase.roll_logits(g_star_logits, a)
   f_cf = topk_block_f(A_PF @ topk_block_g(g_next))
   g_post2 = g_next + A_FP @ f_cf
   U[a] = entropy(g_star_logits) - entropy(g_post2) + w_looppeakiness(A_FP @ f_cf) - w_costnorm(a)
   a_star = argmax_a U[a]
   obs, v_t = env.move_and_sense(a_star)
```


---

## Counterfactual Logging (Scrutability)

We render **both** a shared (consensus) counterfactual canvas and **per-column** canvases.

### Shared canvas (from the product-of-experts field \(g^\*\))
Select top-K hypotheses in the shared belief:
$$
g^\*_{\mathrm{SDR}} = \mathrm{TopK}_g\!\big(g^\*_{\mathrm{logits}}\big)
$$

Predict a fused feature forecast by aggregating all columns’ phase→feature maps:
$$
\hat f^{\*}_{\mathrm{logits}} = \sum_{c=1}^{C} w_c \, A^{(c)}_{PF}\, g^\*_{\mathrm{SDR}}
\quad\Rightarrow\quad
\hat f^{\*}_{\mathrm{SDR}} = \mathrm{TopK}_f\!\big(\hat f^{\*}_{\mathrm{logits}}\big)
$$

For each selected shared phase cell $$\(j \in \mathrm{supp}(g^\*_{\mathrm{SDR}})\)$$, place the prototypes of $$\(\hat f^{\*}\)$$ at the allocentric coordinates of $$\(j\)$$ (alpha proportional to $$\(g^\*_{\mathrm{logits}}[j]\))$$. This draws a **single unified “ghost”** that reflects the system-wide expectation.

**Pseudocode (shared)**
```
for j, pj in topk_items(g_star_logits, Kp_shared):
  # fused counterfactual features (consensus)
  f_cf_shared_logits = 0
  for c in columns:
  f_cf_shared_logits += w[c] * (A_PF[c] @ g_star_sdr) # g_star_sdr has 1s at shared top-K cells
  f_cf_shared = topk_block_f(f_cf_shared_logits, Kf_shared)
  blit_prototypes_3d(f_cf_shared, shared_coords[j], alpha=pj) # draw once per shared cell
```


---

### Per-column canvases (for sensor-specific expectations)
Each column renders what **it** would expect at the shared hypotheses. Project the shared cell indices into each column’s lattice via $$\(\Pi^{(*\to c)}\)$$ (identity if lattices share indices).

Column-specific expectation at column \(c\):
$$
\hat f^{(c)}_{\mathrm{logits}}(j) = A^{(c)}_{PF}\, \Pi^{(*\to c)}(e_j)
\quad\Rightarrow\quad
\hat f^{(c)}_{\mathrm{SDR}}(j) = \mathrm{TopK}_f\!\big(\hat f^{(c)}_{\mathrm{logits}}(j)\big)
$$

**Pseudocode (per-column)**
```
for j, pj in topk_items(g_star_logits, Kp_shared):
  for c in columns:
    e_j_c = project_from_shared_to_col(one_hot(j), c) # Π(*→c)
    f_cf_c = topk_block_f(A_PF[c] @ e_j_c, Kf_col[c])
    blit_prototypes_3d(f_cf_c, shared_coords[j], alpha=w[c]*pj, layer=c) # overlay by column
```

### Notes
- **Confidence weights \(w_c\):** use entropy-based or learned gates so overconfident columns don’t dominate the shared canvas.
- **Blending choice:** the shared canvas uses a **sum/mixture** over columns; per-column canvases show **decomposed contributions**. Viewing both side-by-side exposes agreement vs. disagreement across sensors.
- **De-duplication:** if feature vocabularies overlap across columns, merge identical prototypes on the shared canvas (e.g., max-alpha or running alpha-composite).
- **Performance:** cache \(A^{(c)}_{PF} e_j\) for the top shared cells \(j\) each tick to keep rendering \(O(C \cdot K_p + K_f)\).

---

## BeliefPacket (Motor-Facing Interface)

Exposes:
- `g_star_logits`, `g_star_sdr` (shared belief)
- Per-column: `g_post_logits[c]`, `g_sdr[c]`, `f_sdr[c]`
- Handles to `A_FP[c]`, `A_PF[c]`, `phase.roll_logits(a)`
- Helpers: `topk_block_g`, `topk_block_f`, `entropy`, `peakiness`

---

## SDRLearningModule: Orchestration (Multi-Column)

**Pseudocode**
```
def step(self, X_t, V_t, ctx):
   # 1) Encode features
   for c in columns:
      f_sdr[c] = encoder[c].encode(X_t[c])
   # 2) Local beliefs
   tilde_g = []
   for c in columns:
       g_prior = A_PP[c] @ g_prev_sdr[c]
       g_feat  = A_FP[c] @ f_sdr[c]
       g_post  = α*g_prior + β*g_feat
       g_post_logits[c] = g_post
       tilde_g.append(g_post)

   # 3) Consensus (product-of-experts in shared space)
   g_star_logits, g_star_sdr = consensus.forward(tilde_g, weights=w, priors=(g_PI, g_neigh))

   # 4) Feedback to columns + completion + FF glue
   for c in columns:
       align_logits = ρ*project_from_col(g_sdr_prev[c], c) + κ*project_from_shared(g_star_logits, c)
       g_sdr[c]     = topk_block_g_col(align_logits)
       f_hat_logits = A_PF[c] @ g_sdr[c]
       f_sdr[c]     = topk_block_f(λ*f_sdr[c] + μ*f_hat_logits + ν*(A_FF[c] @ f_sdr[c]))

   # 5) Hebbian updates (binary, implicitly consensus-gated by g_sdr[c])
   for c in columns:
       hebbian(A_FP[c], f_sdr[c], g_sdr[c], η_fp, γ_fp); row_prune(A_FP[c], K_FP)
       hebbian(A_PF[c], g_sdr[c], f_sdr[c], η_pf, γ_pf); row_prune(A_PF[c], K_PF)
       hebbian(A_PP[c], g_prev_sdr[c], g_sdr[c], η_pp, γ_pp); row_prune(A_PP[c], K_PP)
       hebbian(A_FF[c], f_prev_sdr[c], f_sdr[c], η_ff, γ_ff); row_prune(A_FF[c], K_FF)

   # 6) Logging
   logger.tick(f_sdr, g_sdr, g_star_logits, {c: A_PF[c] for c in columns}, ctx)

   # 7) Motor
   belief = BeliefPacket(phase=self.phase, g_star_logits=g_star_logits,
                         per_col={'g_post_logits': g_post_logits, 'g_sdr': g_sdr, 'f_sdr': f_sdr},
                         A_FP=A_FP, A_PF=A_PF, helpers=...)
   obs, v_t, action = motor.step(belief)

   # 8) Advance state
   for c in columns:
       g_prev_sdr[c] = g_sdr[c]
       f_prev_sdr[c] = f_sdr[c]

   return {'obs': obs, 'v_t': v_t, 'action': action, 'g_star': g_star_sdr}

```

---

## Benchmark Config (Example)

**File:** `benchmarks/configs/sdr_multi_column_demo.py`
```
from dataclasses import dataclass, field
from typing import List, Dict, Any

class SDRMultiColumnDemoConfig(MontyConfig):
name = "sdr_multi_column_demo"


learning_module_cls = "tbp.monty.frameworks.sdr.learning.SDRLearningModule"
sensor_cls          = "tbp.monty.frameworks.sensors.TorusProjectionSensorAdapter"
motor_system_cls    = "tbp.monty.frameworks.motors.systems.GridTorusMotorSystem"
motor_policy_cls    = "tbp.monty.frameworks.motors.policies.ActiveSensingPolicy"
logger_cls_list     = ["tbp.monty.frameworks.sdr.logger_counterfactual.CounterfactualCanvasLogger"]
dataset_cls         = "tbp.monty.frameworks.data.datasets.HabitatLikeFragments"
environment_cls     = "tbp.monty.frameworks.envs.EmbodiedEnv"

# Encoder/phase/assoc/fusion/consensus/motor/logger params (dataclasses)
encoder   = EncoderParams(D=4096, k_active=82, ...)
phase     = PhaseGridParams(M=4, B_per_module=512, K_per_module=10, dt=0.05, ...)
assoc     = AssocParams(K_FP=32, K_PF=32, K_PP_neighbors=12, eta_fp=0.1, eta_pf=0.1, eta_pp=0.05, gamma_fp=1e-3, gamma_pf=1e-3, gamma_pp=5e-4, ...)
fusion    = FusionParams(alpha_prior=1.0, beta_feat=1.0, lambda_sensor=1.0, mu_completion=0.0)
consensus = ConsensusParams(gamma_PI=0.0, zeta_neigh=0.0, tau_entropy=2.0, κ=1.0, ρ=1.0)
motor_pol = MotorPolicyParams(step_set=[(+0.1,0),(-0.1,0),(0,+0.1),(0,-0.1),(+0.1,+0.1),...],
                              lookahead=1, w_info=1.0, w_loop=0.3, w_cost=0.05, w_risk=0.0)
motor     = MotorParams(max_step=0.1, jitter=0.0)
logger    = LoggerParams(realtime=False, topk_phase_for_canvas=5, topk_features_per_cell=64,
                         entropy_threshold=None, out_dir="outputs/sdr_multi/")
data      = DataParams(dataset_root="data/coffee_cup_fragments/", split="train", sequence_len=200, batch_size=1)
env       = EnvParams(scene_id="demo_room_01", seed=123)

num_steps = 2000
eval_every = 200
save_every = 500
seed = 42

def get_config()
   return SDRMultiColumnDemoConfig()

```


---

## Implementation Notes / Interfaces

- **encoders.py**
  - `HebbianSPEncoder.encode(x) -> f_sdr`
  - Optional: `FeaturePrototypeBank` with `sprite(feature_id)` for canvas

- **phase.py**
  - `PhaseGridSDR.update_with_velocity(v, dt)`
  - `PhaseGridSDR.current_sdr() -> g_sdr`
  - `PhaseGridSDR.roll_logits(g_logits, a) -> g_logits'`
  - `PhaseToWorldMapper.coords(j) -> (x,y,θ)`

- **assoc.py** (all share)
  - `predict_logits(x) -> logits`
  - `hebbian_update(pre_sdr, post_sdr, eta, gamma)`
  - `row_prune_topk(K)`

- **fusion.py**
  - `fuse(g_prior_logits, g_feat_logits, α, β) -> (g_post_logits, g_sdr)`

- **consensus.py**
  - `ConsensusManager.forward(tilde_g_list, weights, priors) -> (g_star_logits, g_star_sdr)`
  - Projections: `project_to_shared(col_logits, c)`, `project_from_shared(shared_logits, c)`

- **belief.py**
  - `BeliefPacket(...)` exposing shared/column beliefs, ops for policy scoring

- **motors/**
  - `ActiveSensingPolicy.propose(belief) -> action`
  - `GridTorusMotorSystem.step(belief) -> (obs, v_t, action)`

- **logger_counterfactual.py**
  - `tick(f_sdrs, g_sdrs, g_star_logits, A_PF_dict, ctx)`; writes text logs and optional frames

- **counters.py**
  - `topk_block_g`, `topk_block_f`, `entropy_logits`, `peakiness`, sparsity/pruning helpers

---

## Testing & Scrutability Hooks

- **Unit tests**
  - `test_topk_block()` preserves per-module/per-pool budgets
  - `test_hebbian_row_prune()` bounds out-degree
  - `test_phase_roll()` ring/torus wrap correctness
  - `test_consensus_product_of_experts()` entropy(g*) ≤ min entropy among columns (typical)

- **Scrutability**
  - Export: `g_star_logits`, per-column `g_post_logits`, contribution lists (top A_FP cols used), counterfactual canvas frames.
  - Ablations: degree-matched shuffles of A_PF/A_FP to form null baselines.

---

## Safety / Stability Defaults

- Keep $$K_g$$ per module ~2% of cells; $$K_f$$ ~2% of features.
- Apply small $$\gamma$$ decays (1e-3 to 5e-4) and row-wise Top-K pruning each update.
- Clip logits before Top-K to avoid numerical runaway after many logit adds.
- Confidence weights: temperature $$\tau$$ in [1, 3] for entropy weighting.

---

## Conceptual Summary

- Columns keep **private encoders and associative maps**.  
- Alignment is via a **shared phase belief** $$g^\*$$ computed by **product-of-experts** in allocentric space.  
- Consensus feeds back to nudge each column’s bump and **selectively reinforce** feature–phase links where columns agree.  
- **Active sensing** picks actions to reduce uncertainty and hit landmarks (loop closure).  
- **Counterfactual canvas** visualizes the model’s generative expectations—making internal memory scrutable.

With this scaffold, Copilot should generate classes, signatures, and boilerplate across files and a runnable benchmark config. The system is extensible to hierarchical composition (via $$A_{FF}$$ and future cross-object structure) and to more columns/sensors without architectural changes.
