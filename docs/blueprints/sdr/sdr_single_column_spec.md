# SDR Single-Column Blueprint (Phase 1)

Goal: Implement a **single-column** SDR learning stack with path integration, feature↔phase associative memory, optional feature↔feature co-occurrence, scrutable counterfactual logging, and a minimal motor loop. This is the foundation for later multi-column consensus and context.

---

## File Structure (single-column subset)
```
src/tbp/monty/frameworks/sdr/
  __init__.py
  encoders.py               # HebbianSPEncoder, FeaturePrototypeBank
  phase.py                  # PhaseGridSDR (grid modules + PI), PhaseToWorldMapper
  assoc.py                  # AssocA_FP, AssocA_PF, AssocA_PP, AssocA_FF (sparse, row-wise Top-K pruning)
  fusion.py                 # PhaseBeliefFusion (product-of-experts: prior + feature)
  belief.py                 # BeliefPacket (expose logits/SDRs to motor)
  learning_single.py        # SDRLearningModuleSingle (this phase)
  logger_counterfactual.py  # CounterfactualCanvasLogger (text-mode + optional live)
  counters.py               # topk_block, entropy, peakiness, pruning, clip

src/tbp/monty/frameworks/motors/
  __init__.py
  policies.py               # ActiveSensingPolicySingle (entropy-min; tiny action set)
  systems.py                # GridTorusMotorSystem (executes actions)

src/tbp/monty/frameworks/sensors/
  __init__.py
  torus_adapter.py          # TorusProjectionSensorAdapter (3D→2D per sensor)

benchmarks/configs/
  sdr_single_column_demo.py # Benchmark experiment config

docs/
  sdr_single_column_spec.md # Dev doc built from this prompt
```
---

## Core Representations & Notation

### Feature SDR
- Dimension $D$, binary, $k_f \approx 0.02D$ active.
- $f_{\mathrm{SDR}} \in \{0,1\}^D$ from `HebbianSPEncoder`.

### Phase SDR (allocentric)
- $M$ grid modules, each with $B_m$ cells; $P=\sum_m B_m$.
- Continuous module phase $\boldsymbol\phi_m \in [0,1)^2$ (2D torus).
- Discrete bump per module, concatenated: $g_{\mathrm{SDR}} \in \{0,1\}^P$ with $k_g \approx 0.02P$.

### Associative Arrays (sparse; pruned row-wise)
- $A_{FP} \in \mathbb{R}^{P \times D}$  (feature→phase)
- $A_{PF} \in \mathbb{R}^{D \times P}$  (phase→feature)
- $A_{PP} \in \mathbb{R}^{P \times P}$  (phase→phase)
- $A_{FF} \in \mathbb{R}^{D \times D}$  (feature→feature; optional but recommended)

### Logits vs SDRs
- Logit fields: $\hat g_{\mathrm{logits}} \in \mathbb{R}^P,\ \hat f_{\mathrm{logits}} \in \mathbb{R}^D$
- SDRs (binary): $g_{\mathrm{SDR}}, f_{\mathrm{SDR}}$

### Hebbian Learning (binary co-activity with decay)
$$
A_{ij} \leftarrow (1-\gamma)\,A_{ij} + \eta\, x_i\, y_j
$$
Row-wise Top-$K$ pruning after update.

---

## Grid-Module Kinematics (Path Integration)

For module $m$:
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
    g_m = topk_bump(phi[m], K_gm)
    g_sdr = concat(g_1, ..., g_M)
```


---

## Inference Pipeline (single column)

1) **Encode features**
$$
f_{\mathrm{SDR}} = \mathrm{Encoder}(x_t)
$$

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
f_sdr = encoder.encode(x_t)
g_prior = A_PP @ g_prev_sdr
g_feat = A_FP @ f_sdr
g_post = αg_prior + βg_feat
g_sdr = topk_block_g(clip_logits(g_post))

f_hat_log = A_PF @ g_sdr
f_hat_sdr = topk_block_f(f_hat_log)

# Optional Blend
f_next = topk_block_f(λf_sdr + μf_hat_sdr)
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
hebbian(A_FF, f_prev_sdr, f_sdr, η_ff, γ_ff); row_prune(A_FF, K_FF)
```

---

## Motor Policy (single-column active sensing)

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
    g_next = phase.roll_logits(g_post, a)
    f_cf = topk_block_f(A_PF @ topk_block_g(g_next))
    g_post2 = g_next + A_FP @ f_cf
    score = entropy(g_post) - entropy(g_post2) + w_looppeakiness(A_FP @ f_cf) - w_costnorm(a)
    best = max(best, (score, a))
    a_star = best[1]
    obs, v_t = env.move_and_sense(a_star)
```

---

## Counterfactual Logging (scrutability)

For top-$K$ hypotheses $j$ in $g_{\mathrm{post,logits}}$:
$$
\hat f^{(j)}_{\mathrm{SDR}} = \mathrm{TopK}_f\!\big(A_{PF}\, e_j\big)
$$
Place prototypes of $\hat f^{(j)}$ at allocentric coords of cell $j$; alpha proportional to $g_{\mathrm{post,logits}}[j]$.

**Pseudocode**
```
for j, pj in topk_items(g_post, Kp):
    f_cf = topk_block_f(A_PF @ one_hot(j), Kf_canvas)
    blit_prototypes_3d(f_cf, coords[j], alpha=pj)
```

---

## BeliefPacket (motor-facing interface)

Expose:
- `g_post_logits`, `g_sdr`, `f_sdr`
- Handles to `A_FP`, `A_PF`, `phase.roll_logits(a)`
- Helpers: `topk_block_g`, `topk_block_f`, `entropy`, `peakiness`, `clip_logits`

---

## SDRLearningModuleSingle: Orchestration

**Pseudocode**
```
class SDRLearningModuleSingle(LearningModule):
def init(self, params):
    self.encoder = HebbianSPEncoder(params.encoder)
    self.phase = PhaseGridSDR(params.phase)
    self.A_FP = AssocA_FP(params.assoc)
    self.A_PF = AssocA_PF(params.assoc)
    self.A_PP = AssocA_PP(params.assoc)
    self.A_FF = AssocA_FF(params.assoc) if params.use_aff else None
    self.fusion = PhaseBeliefFusion(params.fusion)
    self.motor = GridTorusMotorSystem(params.motor, ActiveSensingPolicySingle(params.motor_pol))
    self.logger = CounterfactualCanvasLogger(params.logger)
    self.g_prev_sdr = zeros(P); self.f_prev_sdr = zeros(D)

    def step(self, x_t, v_t, ctx=None):
        # 1) Encode features
        f_sdr   = self.encoder.encode(x_t)

        # 2) Path integration update of internal continuous phase
        self.phase.update_with_velocity(v_t, dt=self.phase.dt)

        # 3) Priors & evidence
        g_prior = self.A_PP @ self.g_prev_sdr
        g_feat  = self.A_FP @ f_sdr

        # 4) Fusion (logit add + clip)
        g_post  = self.fusion.fuse(g_prior, g_feat, α=self.fusion.α, β=self.fusion.β) 
        g_sdr   = topk_block_g(clip_logits(g_post), self.phase.K_per_module)

        # 5) Completion
        f_hat   = self.A_PF @ g_sdr
        f_hat_sdr = topk_block_f(f_hat)

        # 6) Learning
        hebbian(self.A_FP, f_sdr,          g_sdr,          self.A_FP.η, self.A_FP.γ); row_prune(self.A_FP, self.A_FP.K_row)
        hebbian(self.A_PF, g_sdr,          f_sdr,          self.A_PF.η, self.A_PF.γ); row_prune(self.A_PF, self.A_PF.K_row)
        hebbian(self.A_PP, self.g_prev_sdr, g_sdr,         self.A_PP.η, self.A_PP.γ); row_prune(self.A_PP, self.A_PP.K_row)
        if self.A_FF is not None:
            hebbian(self.A_FF, self.f_prev_sdr, f_sdr,     self.A_FF.η, self.A_FF.γ); row_prune(self.A_FF, self.A_FF.K_row)

        # 7) Logging
        self.logger.tick(f_sdr, g_sdr, g_post, {'PF': self.A_PF}, ctx)

        # 8) Motor
        belief = BeliefPacket(g_post_logits=g_post, g_sdr=g_sdr, f_sdr=f_sdr,
                              A_FP=self.A_FP, A_PF=self.A_PF, phase=self.phase, helpers=...)
        obs, v_eff, action = self.motor.step(belief)

        # 9) Advance state
        self.g_prev_sdr = g_sdr
        self.f_prev_sdr = f_sdr

        return {'obs': obs, 'v_t': v_eff, 'action': action, 'g_sdr': g_sdr}

```


---

## Benchmark Config (single-column demo)

**File:** `benchmarks/configs/sdr_single_column_demo.py`
```
from dataclasses import dataclass

class SDRSingleColumnDemoConfig(MontyConfig):
    name = "sdr_single_column_demo"
    learning_module_cls = "tbp.monty.frameworks.sdr.learning_single.SDRLearningModuleSingle"
    sensor_cls          = "tbp.monty.frameworks.sensors.TorusProjectionSensorAdapter"
    motor_system_cls    = "tbp.monty.frameworks.motors.systems.GridTorusMotorSystem"
    motor_policy_cls    = "tbp.monty.frameworks.motors.policies.ActiveSensingPolicySingle"
    logger_cls_list     = ["tbp.monty.frameworks.sdr.logger_counterfactual.CounterfactualCanvasLogger"]
    dataset_cls         = "tbp.monty.frameworks.data.datasets.HabitatLikeFragments"
    environment_cls     = "tbp.monty.frameworks.envs.EmbodiedEnv"

    # Encoder/phase/assoc/fusion/motor/logger params (dataclasses)
    encoder   = EncoderParams(D=4096, k_active=82, boost=True, seed=7)
    phase     = PhaseGridParams(M=4, B_per_module=512, K_per_module=10, dt=0.05,
                                orientations=[0, 17, 33, 49], scales=[1.0, 1.3, 1.7, 2.2])
    assoc     = AssocParams(K_FP=32, K_PF=32, K_PP_neighbors=12, K_FF=16,
                            eta_fp=0.10, eta_pf=0.10, eta_pp=0.05, eta_ff=0.05,
                            gamma_fp=1e-3, gamma_pf=1e-3, gamma_pp=5e-4, gamma_ff=1e-3)
    fusion    = FusionParams(alpha_prior=1.0, beta_feat=1.0, logit_clip=12.0)
    motor_pol = MotorPolicyParams(action_set=[(+0.1,0),(-0.1,0),(0,+0.1),(0,-0.1)],
                                  lookahead=1, w_info=1.0, w_loop=0.3, w_cost=0.05)
    motor     = MotorParams(max_step=0.1, jitter=0.0)
    logger    = LoggerParams(realtime=False, topk_phase_for_canvas=5, topk_features_per_cell=64,
                             out_dir="outputs/sdr_single/")
    data      = DataParams(dataset_root="data/coffee_cup_fragments/", split="train",
                           sequence_len=200, batch_size=1)
    env       = EnvParams(scene_id="demo_room_01", seed=123)

    num_steps  = 2000
    eval_every = 200
    save_every = 500
    seed       = 42

```


---

## Minimal Class Sketches

**encoders.py**
```
class HebbianSPEncoder:
    def init(self, p): ...
    def encode(self, x): # -> f_sdr (binary)
        # compute overlaps, kWTA, permanence update (Hebbian + decay + boosting)
        return f_sdr
```


**phase.py**
```
class PhaseGridSDR:
    def init(self, p): ...
    def update_with_velocity(self, v, dt): ...
    def current_sdr(self): ... # -> g_sdr from current φ
    def roll_logits(self, g_logits, a): # apply torus shift
        return g_logits_shifted

class PhaseToWorldMapper:
    def coords(self, cell_idx): ... # (x,y,θ) for logging canvas
```

**assoc.py**
```
class SparseAssocBase:
    def predict_logits(self, x_bin): ... # sparse matvec
    def hebbian_update(self, pre_bin, post_bin, η, γ): ...
    def row_prune_topk(self, K_row): ...

class AssocA_FP(SparseAssocBase): ...
class AssocA_PF(SparseAssocBase): ...
class AssocA_PP(SparseAssocBase): ...
class AssocA_FF(SparseAssocBase): ...
```

**fusion.py**
```
class PhaseBeliefFusion:
    def init(self, p): ...
    def fuse(self, g_prior, g_feat, α, β):
        z = αg_prior + βg_feat
        return z
```

**logger_counterfactual.py**
```
class CounterfactualCanvasLogger:
    def init(self, p): ...
    def tick(self, f_sdr, g_sdr, g_logits, maps, ctx):
        # render top-K phase cells, project A_PF · e_j to feature sprites, blit at coords
        pass
```

**motors/policies.py**
```
class ActiveSensingPolicySingle:
    def init(self, p): ...
    def choose(self, belief): ... # compute U(a), return argmax
```

**motors/systems.py**
```
class GridTorusMotorSystem:
    def init(self, p, policy): ...
    def step(self, belief):
        a = self.policy.choose(belief)
        obs, v_t = self.env.move_and_sense(a)
        return obs, v_t, a
```


---

## Tests & Smoke Checks

- `test_topk_block()`: per-module Top-K respects budgets and contiguity of bumps.
- `test_hebbian_row_prune()`: row degree ≤ K_row after updates.
- `test_phase_roll()`: torus wrap-around correctness for `roll_logits`.
- `test_fusion_entropy()`: $\mathrm{entropy}(\alpha g_{\text{prior}}+\beta g_{\text{feat}})$ decreases when signals agree.
- `smoke_pose_from_features()`: with fixed $A_{FP}$/$A_{PF}$ seeds on a toy object, posterior peaks at true pose.
- `smoke_loop_closure()`: induce drift, then add landmark features; verify snap magnitude in $g_{\mathrm{SDR}}$.

---

## Metrics to Log

- Entropy of $g_{\mathrm{post,logits}}$ per step.
- Peakiness of $A_{PF} f^{(cf)}$ during policy scoring.
- Loop-closure snap $\Delta$ (pre vs. post landmark).
- Memory health: average row degree of $A_{FP},A_{PF},A_{PP},A_{FF}$ vs. budgets.
- Canvas verification rate: % of counterfactual parts later observed at predicted pose.

---

## Suggested Parameter Defaults

- $k_f \in [0.015D,\,0.03D]$, $k_g$ per module $\in [8,\,16]$ when $B_m\approx512$.
- Row budgets: $K_{FP}=K_{PF}\in[16,32]$, $K_{PP}\in[8,16]$, $K_{FF}\in[8,24]$.
- Learning rates: $\eta_{\text{fp}}=\eta_{\text{pf}}=0.10$, $\eta_{\text{pp}}=0.05$, $\eta_{\text{ff}}=0.05$.
- Decay: $\gamma \in [5\!\times\!10^{-4},\,10^{-3}]$.
- Fusion: $\alpha=\beta=1.0$, logit clip $\pm 12$.

---

## What Comes Next

- **Phase 2 (multi-column):** add `consensus.py`, per-column maps, product-of-experts across columns → shared $g^\*$.
- **Phase 3 (context):** add $c_{\mathrm{SDR}}$ and maps $A_{CP},A_{CF}$; fold into fusion and canvas for behavior modeling.

With this single-column blueprint implemented and passing smoke tests, you’ll have a robust base to scale to multi-column consensus and then layer in context-driven behaviors.
