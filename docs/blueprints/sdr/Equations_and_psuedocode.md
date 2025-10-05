# Core Representations & Notation

- **Feature SDR**  
  $$f_{\mathrm{SDR}} \in \{0,1\}^D$$  
  Binary sparse distributed representation of features (D bits, ~2% active).

- **Phase SDR**  
  $$g_{\mathrm{SDR}} \in \{0,1\}^P$$  
  Concatenated bump codes from grid modules; represents allocentric location.

- **Phase cells (per module m)**  
  $$\boldsymbol\phi_m \in [0,1)^2$$  
  Continuous position on a 2D torus.  

- **Associative arrays**  
  - Feature→Phase: $$A_{FP} \in \mathbb{R}^{P \times D}$$  
  - Phase→Feature: $$A_{PF} \in \mathbb{R}^{D \times P}$$  
  - Phase→Phase: $$A_{PP} \in \mathbb{R}^{P \times P}$$  

- **Logits vs SDRs**  
  - $$\hat g_{\mathrm{logits}} \in \mathbb{R}^P$$ : probabilistic belief field over phase cells  
  - $$g_{\mathrm{SDR}} \in \{0,1\}^P$$ : binarized sparse bump (Top-K from logits)  
  - $$\hat f_{\mathrm{logits}} \in \mathbb{R}^D$$ : probabilistic evidence over features  
  - $$f_{\mathrm{SDR}} \in \{0,1\}^D$$ : binarized sparse feature SDR  

- **Update rules**  
  Hebbian learning on binary co-activity with decay:  
  $$A_{ij} \leftarrow (1-\gamma) A_{ij} + \eta \, x_i y_j$$  

---

# Pipeline Equations with Pseudocode

| Equation | Pseudocode |
|----------|------------|
| **Feature encoding (SP-style):**  $$\mathbf{x}_t \xrightarrow{\text{Encoder}} f_{\mathrm{SDR}} \in \{0,1\}^D$$ | `f_sdr = encoder.encode(x_t)` |
| **Path integration (per module m):**  $$\boldsymbol\phi_m \leftarrow (\boldsymbol\phi_m + R_m S_m\, \mathbf{v}_t\, \Delta t) \bmod 1$$  $$g_{\mathrm{SDR}} = \bigoplus_{m=1}^{M} \text{TopK}_m\!\big(\text{bump}(\boldsymbol\phi_m)\big)$$ | `phase.update_with_velocity(v_t, dt)`<br>`g_sdr = phase.current_sdr()` |
| **Motion Prior:**  $$g_{\mathrm{prior,logits}} = A_{PP}\, g_{\mathrm{SDR,prev}}$$ | `g_prior_logits = A_PP @ g_prev_sdr` |
| **Landmark Evidence:**  $$\hat g_{\mathrm{logits}}^{(FP)} = A_{FP}\, f_{\mathrm{SDR}}$$ | `g_feat_logits = A_FP.predict_logits(f_sdr)` |
| **Belief fusion (product-of-experts):**  $$g_{\mathrm{post,logits}} = \alpha\, g_{\mathrm{prior,logits}} + \beta\, \hat g_{\mathrm{logits}}^{(FP)}$$  $$g_{\mathrm{SDR}} = \text{TopK}_g\!\big(g_{\mathrm{post,logits}}\big)$$ | `g_post_logits = α*g_prior_logits + β*g_feat_logits`<br>`g_sdr = topk_block_g(g_post_logits)` |
| **Completion (phase→features):**  $$\hat f_{\mathrm{logits}}^{(PF)} = A_{PF}\, g_{\mathrm{SDR}}$$  $$\hat f_{\mathrm{SDR}}^{(PF)} = \text{TopK}_f\!\big(\hat f_{\mathrm{logits}}^{(PF)}\big)$$ | `f_hat_logits = A_PF.predict_logits(g_sdr)`<br>`f_hat_sdr = topk_block_f(f_hat_logits)` |
| **Optional blend:**  $$f_{\mathrm{blend,logits}} = \lambda\, f_{\mathrm{SDR}} + \mu\, \hat f_{\mathrm{SDR}}^{(PF)}$$  $$f_{\mathrm{SDR}}^{\text{next}} = \text{TopK}_f\!\big(f_{\mathrm{blend,logits}}\big)$$ | `f_blend_logits = λ*f_sdr + μ*f_hat_sdr`<br>`f_next = topk_block_f(f_blend_logits)` |
| **Hebbian learning (binary co-activity):**  $$A_{FP}[i,j] \leftarrow (1-\gamma_{fp})A_{FP}[i,j] + \eta_{fp}\, f_i\, g_j$$  $$A_{PF}[j,i] \leftarrow (1-\gamma_{pf})A_{PF}[j,i] + \eta_{pf}\, g_j\, f_i$$  $$A_{PP}[j,k] \leftarrow (1-\gamma_{pp})A_{PP}[j,k] + \eta_{pp}\, g_{t-1,j}\, g_{t,k}$$ | `A_FP.hebbian_update(f_sdr, g_sdr, η_fp, γ_fp)`<br>`A_PF.hebbian_update(g_sdr, f_sdr, η_pf, γ_pf)`<br>`A_PP.hebbian_update(g_prev_sdr, g_sdr, η_pp, γ_pp)` |
| **Predict next phase prior under action a:**  $$g_{\text{next,logits}}(a) = T_a\!\big(g_{\text{post,logits}}\big)$$ | `g_next_logits = phase.roll_logits(g_post_logits, a)` |
| **Counterfactual features at that pose:**  $$f^{(\text{cf})}_{\mathrm{SDR}}(a) = \text{TopK}_f\!\big(A_{PF}\, \text{TopK}_g(g_{\text{next,logits}}(a))\big)$$ | `f_cf = topk_block_f(A_PF @ topk_block_g(g_next_logits))` |
| **Posterior with counterfactual evidence:**  $$g_{\text{post2,logits}}(a) = g_{\text{next,logits}}(a) + A_{FP}\, f^{(\text{cf})}_{\mathrm{SDR}}(a)$$ | `g_post2 = g_next_logits + A_FP @ f_cf` |
| **Utility:**  $$U(a) = \big[ H(g_{\text{post,logits}}) - H(g_{\text{post2,logits}}(a)) \big] + w_{\text{loop}}\cdot \text{peak}\!\big(A_{FP}\, f^{(\text{cf})}(a)\big) - w_{\text{cost}}\|a\| - w_{\text{risk}}\cdot \text{risk}(a)$$ | `U = (entropy(g_post_logits) - entropy(g_post2)) + w_loop*peakiness(A_FP @ f_cf) - w_cost*norm(a) - w_risk*risk(a)` |
| **Counterfactual Canvas:**  $$\hat f^{(j)}_{\mathrm{SDR}} = \text{TopK}_f(A_{PF}\, e_j)$$ | `f_cf_j = topk_block_f(A_PF @ one_hot(j))` |
