# Strategum Technical Design Document
## Low-Compute Evolution of Ataraxos for Classic Stratego: Piece-Centric LeJEPA Belief Modeling & Swarm-Guided Monte Carlo Search

* **Target Game:** Classic Stratego (10×10 board, 92 occupiable squares, 40 pieces per side, $>10^{33}$ possible piece configurations)
* **Base Blueprint:** Ataraxos (Sokota et al., 2026; `arXiv:2511.07312v2`) via `github.com/AtaraxosAI`
* **Repository:** `PGKM16/strategum` (designed to vendor upstream untouched)
* **Compute Profile:** Local dev on RTX 3050 Ti Laptop (4 GB VRAM); experiments on Kaggle 2× Tesla T4 (~15 GB usable VRAM per GPU, `fp16` AMP, ~30 quota hours/week)

---

## 1. Executive Summary & Design Philosophy

Training Classic Stratego tabula rasa to superhuman strength requires substantial cluster compute: Ataraxos consumed 16 H100s for 1 week for reinforcement learning (163 million finished games, 208 billion environment steps) plus 4 H100s for 4 days for belief modeling—still orders of magnitude cheaper than prior work (under $8,000 at 2025 pricing), yet well beyond a laptop and free-tier T4 quota.

Rather than attempting to retrain the policy blueprint from scratch, **Strategum treats Ataraxos as a frozen equilibrium foundation** and focuses all engineering budget on the **highest-leverage upgrade layers above the policy network**. Two empirical findings in the paper motivate this strategy:

* **Substantial headroom above the base policy:** Direct sampling from the Classic move network achieves 2095 Elo (95% CI: 2091–2100). Adding Ataraxos's simple single-step test-time search lifts performance to 2218 Elo (2177–2266), and replacing a uniform belief model with the learned belief model accounts for a +70 Elo point-estimate swing (2148 → 2218) at the same 1,000-rollout, 40-ply budget.
* **Exact alignment with documented bottlenecks:** The authors explicitly highlight two unresolved limitations as prime targets for further improvement: (1) replacing hand-engineered history features with direct **temporal/recurrent modeling** (which already improved compute-normalized belief modeling, though not RL out of the box), and (2) moving beyond **single-step test-time search** toward multi-step or knowledge-limited subgame solving.

Our architecture addresses both bottlenecks with minimal training compute through two decoupled, composable approaches:

1. **Approach 1 — Piece-Centric Temporal LeJEPA Belief Adapter:** Freezes the pretrained belief backbone and attaches a lightweight, slot-indexed recurrent adapter plus an event-conditioned latent forward predictor regularized with `SIGReg`, trained offline on one static trajectory cache. It restores temporal order and recency discarded by Ataraxos's cumulative boolean flags and outputs a **per-particle prediction-surprise signal** at test time.
2. **Approach 2 — Swarm-Guided `Pheromone-MMD` Search with Persistent Belief Particles:** Replaces stateless, uniform-allocation turn search with a cross-turn weighted particle swarm (amortizing expensive belief-decoder calls via Effective Sample Size gating) and multi-wave, pheromone-guided Monte Carlo rollouts using Common Random Numbers (CRN)—while strictly preserving Ataraxos's reverse-KL-anchored Magnetic Mirror Descent (MMD) readout and laying a clean bridge toward multi-iteration subgame solving.

---

## 2. Baseline Reference & Hardware Constraints

### 2.1 Ataraxos Classic Baseline Specification

All experiments keep Classic Stratego's simulator, legality, and policy/setup parity fixed so gains can be attributed cleanly to belief modeling or search improvements:

| Component | Ataraxos Classic Specification |
| --- | --- |
| **Game Rules & Caps** | 100-move battleless draw rule during training; 200-move battleless draw rule during evaluation (Strategus standard, scaled as $n/100$ vs. $n/200$ in channel 42); 4,000-move safety cap |
| **Simulator** | `StrategoRolloutBuffer` (CUDA C++, ~10M state updates/sec target, circular GPU history ring buffer, independent async env resets, non-initial state pinning for search, state machines for two-square and continuous-chasing rules) |
| **Information State** | 487 channels ($10 \times 10$): 455 board/history channels + 32 recent-move planes (+1.0 dst, −1.0 src) |
| **Setup Network** | 4-layer decoder-only transformer ($d=512$, 8 heads, FFN 2,048, 12.6M params), Monte Carlo returns, Adam lr $5 \times 10^{-5}$, 5 epochs, batch 1,024/GPU, EMA 0.999 |
| **Move Network** | 8-layer encoder-only transformer ($d=384$, 8 heads, FFN 1,536, 14.7M params), key-query move logits, $\lambda$-returns (adv $\lambda=0.5$, outcome $\lambda=0.8$), advantage filtering (top 25% quantile & $\ge 0.01$ mag; ~2.5× speedup), 1 epoch, EMA 0.999, reverse KL to data policy 0.1, magnet KL $\alpha = 0.05 / t^{0.3}$ |
| **Belief Network** | 6-layer encoder / 4-layer decoder ($d=512$, 8 heads, FFN 2,048, dropout 0.2, 57.1M params), unfiltered self-play stream (1,024 envs), teacher-forced NLL, Adam lr $5 \times 10^{-5}$, `bfloat16`, EMA 0.99 |
| **Test-Time Search** | Single-step MMD: 1,000 rollouts, depth 40, magnet KL $\alpha=0.002$, move-network KL $\beta=0.02$ (~1.26 s/move on 1 H100) |

### 2.2 Key Information-State Channels & Simulator Hooks

Keeping `pyengine` unmodified gives us two critical building blocks for free:

* **Channels 43–108 (Threats, Evasions, Active Adjacencies)** and **Channels 251–354 (Protection Moves):** Cumulative boolean flags encoding historical interactions; our ablation switch toggles these off to verify whether temporal JEPA latents genuinely replace hand-crafted history.
* **Channels 355–454 (Starting Locations):** One-hot encodings of each occupying piece's starting square in row-major order. These act as **zero-overhead persistent piece IDs** for both our 40-slot temporal JEPA adapter and cross-turn pheromone edge trails—requiring zero custom CUDA tracking kernels.
* **Simulator API hooks:** `ApplyActions`, `ComputeLegalActionMask`, `ComputeInfostateTensor`, `ComputePieceTypeOnehot`, `ComputeIsUnknownPiece`, `ComputeTwoSquareRuleApplies`, `GetTerminatedSince` (to reset sidecar latents on async game termination), `GetPlayedActions`, and `GetNumMovesSinceLastAttack`.

### 2.3 Ataraxos Search Sensitivity Anchors (Extended Data Table 1)

These published benchmarks dictate our guardrails—most critically, **never dropping the reverse-KL anchor to the move network ($\beta$)**:

| Belief Model | Network KL ($\beta$) | Magnet KL ($\alpha$) | Depth | Rollouts | H100 s/move | Elo (95% CI) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| N/A (policy only) | $\infty$ | N/A | N/A | N/A | ~0.004 | 2095 (2091, 2100) |
| Learned | 0.02 | 0.002 | 40 | 1,000 | ~1.26 | 2218 (2177, 2266) |
| Learned | 0.02 | 0.002 | 10 | 1,000 | ~0.46 | 2189 (2165, 2215) |
| Learned | 0.02 | 0.002 | 40 | 200 | ~0.50 | 2189 (2164, 2216) |
| Learned | 0.02 | 0.002 | 10 | 200 | ~0.26 | 2169 (2153, 2186) |
| Learned | 0.02 | 0 | 40 | 1,000 | ~1.26 | 2174 (2138, 2215) |
| Learned | 0.05 | 0.002 | 40 | 1,000 | ~1.26 | 2160 (2124, 2201) |
| **Learned** | **0** | **0.002** | **40** | **1,000** | **~1.26** | **1733 (1701, 1761)** |
| Uniform | 0.02 | 0.002 | 40 | 1,000 | ~1.07 | 2148 (2108, 2188) |

Two takeaways drive our T4-sized design: (1) cutting depth from 40 to 10 at 1,000 rollouts costs only 29 Elo in point estimate while reducing H100 latency nearly 3× (and Barrage Ataraxos itself uses depth 10), and (2) setting $\beta = 0$ collapses Elo by 485 points (2218 → 1733) because unregularized search overfits to quirks of the move network's value head.

### 2.4 Hardware & Precision Constraints

* **VRAM footprint vs. history buffers:** In `fp32`, all three Classic models (84.4M total parameters: 12.6M + 14.7M + 57.1M) occupy only ~0.34 GB for weights (~1.35 GB with gradients and Adam states). OOMs come from materializing 487-channel history tensors in Python rather than model size, so all latent sidecars must store compact detached states and replay boards through `pyengine` on demand.
* **Turing T4 (`sm_75`) precision rule:** Unlike H100s (which train in `bfloat16`), Tesla T4 lacks native BF16 tensor cores. All training and inference on Kaggle must use **`float16` AMP with `GradScaler`**, with numerically sensitive reductions (KL divergences, log-sum-exp, characteristic functions in `SIGReg`) explicitly cast to **`float32`**.
* **Local dev role:** The RTX 3050 Ti (4 GB) handles editing, WSL2 build checks, unit tests, and tiny smoke runs (`--num_envs 16`). All real evaluations and offline adapter training execute on Kaggle 2×T4.

---

## 3. Approach 1: Piece-Centric Temporal LeJEPA Belief Adapter

### 3.1 Problem Diagnosis

Ataraxos's belief network is a strong spatial encoder-decoder (57.1M parameters), yet three structural limits cap its accuracy and test-time utility:

1. **Cumulative history collapse:** Threat, evasion, adjacency, and protection channels (43–108, 251–354) are cumulative boolean flags. They erase **sequence order, recency, and co-occurrence**—for example, whether an opponent piece retreated timidly *before* or *after* your Marshal was revealed on the opposite flank.
2. **Horizon length & draw saturation:** Self-play games average ~1,200–1,400 moves, and over half end in 100-move battleless rule draws. Naive full-game Transformer attention across raw boards is prohibitively expensive on T4s, and uniform step weighting wastes model capacity on stagnant maneuvering.
3. **Why not feed temporal layers directly into RL?** Ataraxos gets a ~2.5× iteration speedup by discarding moves below the 0.75 advantage quantile (or $< 0.01$ magnitude) during move-network updates. Interleaving temporal/recurrent layers improved their *unfiltered* belief model, but did not yield out-of-the-box compute-normalized gains in RL because sequence backprop drags skipped steps back into memory and compute.
4. **Why pure latent world-model rollouts fail in Stratego:** Replacing the exact simulator with a deterministic latent transition model $\hat{z}_{t+1} = f(z_t, a_t)$ blurs multimodal combat outcomes (beating a Scout vs. tying vs. losing to a Bomb/Marshal vs. capturing the Flag). The exact CUDA simulator should always own state transitions and rules; JEPA's job is **causal temporal belief representation and surprise scoring**.

### 3.2 Architecture Design

Rather than retraining a 57.1M-parameter temporal transformer from scratch, we **freeze the pretrained Ataraxos belief encoder/decoder** and bolt on a small (~1–2M-parameter) sidecar module indexed by the 40 opponent piece slots (keyed from starting-square channels 355–454):

1. **Input projection & persistent piece-slot memory:**
   At each ply $t$, gather the frozen belief encoder's $d_{\text{enc}} = 512$ output token for every living opponent piece and scatter it into its fixed slot $j \in \{0, \dots, 39\}$ using its starting-square ID. Project to a compact latent dimension ($d_z = 128$) with LayerNorm, GELU, and Dropout ($p = 0.2$, matching Ataraxos's OOD generalization regularizer), then update each slot via a shared `GRUCell`:
   $$z_t^{(j)} = \begin{cases} \mathrm{GRUCell}\!\big(\mathrm{Proj}(h_t^{(j)}),\, z_{t-1}^{(j)}\big) & \text{if piece } j \text{ is alive} \\ z_{t-1}^{(j)} & \text{otherwise (frozen)} \end{cases}$$
   *Note:* For full-game histories, $z_t$ is stored **detached** in a compact sidecar ring buffer and updated via truncated BPTT over short event windows (e.g., $W = 16\text{–}32$ plies), zeroing slots cleanly whenever `GetTerminatedSince` signals an async game reset.

2. **Public-event-conditioned forward predictor ($p_\phi$):**
   To eliminate combat blurring, the JEPA predictor is conditioned on the **observable public event** $e_t$ (non-combat move, Scout multi-square jump, battle win/loss/tie, Bomb interaction, etc.), action geometry $g_t = (\text{src}_r, \text{src}_c, \text{dst}_r, \text{dst}_c, \text{dist}, \text{is\_opp\_turn})$, and a **piece-rank hypothesis** $r \in \{0, \dots, 12\}$ (12 Stratego piece types + unknown token):
   $$\hat{z}_{t+1}^{(j)} = p_\phi\!\big(z_t^{(j)},\, r,\, e_t,\, g_t\big) = z_t^{(j)} + \mathrm{MLP}\!\Big(\big[z_t^{(j)} \;\|\; E_{\text{rank}}(r) \;\|\; E_{\text{event}}(e_t) \;\|\; W_g g_t\big]\Big)$$
   The residual skip connection stabilizes prediction on quiet moves while forcing the MLP to capture behavioral shifts tied to rank identity and combat revelations.

3. **Zero-initialized residual belief head:**
   A lightweight head (`LayerNorm → Linear(d_z, 12)`) predicts additive logit corrections $\Delta \ell_t^{(j)}$ added to the frozen belief decoder's output logits $\ell_t^{\text{frozen}}$. Initializing its final linear layer to **zero** guarantees that training starts at **exact parity** with the frozen Ataraxos belief model and can only deviate when temporal context reduces loss.

### 3.3 Objective Function & Collapse Prevention (LeJEPA / `SIGReg`)

Classic JEPA architectures rely on EMA teacher networks, stop-gradients, and careful momentum schedules to avoid representational collapse—expensive hyperparameters to sweep on a T4 quota. We adopt **LeJEPA's `SIGReg`** (Sketched Isotropic Gaussian Regularization), which prevents collapse in linear time and memory with a single trade-off weight $\lambda$:

* **Sketched Isotropic Gaussian Regularizer (`SIGReg`):** Sample $K$ random unit-norm projection directions $v_k \in \mathbb{S}^{d_z - 1}$ (e.g., $K = 512$), project the batch of hidden-piece embeddings $Z \in \mathbb{R}^{N \times d_z}$ to 1D slices $u_k = Z v_k$, and measure the Epps–Pulley $L^2$ discrepancy between each slice's empirical characteristic function and the standard Gaussian characteristic function $\phi(t) = e^{-t^2/2}$ over quadrature knots $t \in [-3, 3]$:
  $$\mathcal{L}_{\text{SIGReg}}(Z) = \frac{1}{K}\sum_{k=1}^{K} N \int_{-3}^{3} \Big[\big(\widehat{\mathbb{E}}[\cos(t u_k)] - \phi(t)\big)^2 + \widehat{\mathbb{E}}[\sin(t u_k)]^2\Big]\,\phi(t)\,dt$$
  Always compute $\mathcal{L}_{\text{SIGReg}}$ in **`fp32`** even under `fp16` AMP to preserve numerical stability of the empirical mean and trapezoidal integral.

* **Important domain grounding caveat:** LeJEPA was primarily validated on visual self-supervised benchmarks, not discrete hidden-information board games. Purely isotropic self-supervised latents are not automatically aligned with Stratego piece ranks. We therefore **anchor the latent trunk jointly with supervised teacher-forced belief cross-entropy** over hidden, living pieces:
  $$\mathcal{L}_{\text{belief}} = \mathrm{CE}\!\Big(\operatorname{sg}\!\big(\ell_t^{\text{frozen}}\big) + \Delta \ell_t,\; y_{\text{true}}\Big)$$
  $$\mathcal{L}_{\text{pred}} = \mathbb{E}\!\Big[\omega(e_t)\,\big\|p_\phi(z_t^{(j_{\text{act}})}, y_{\text{true}}^{(j_{\text{act}})}, e_t, g_t) - z_{t+1}^{(j_{\text{act}})}\big\|_{\text{MSE}}\Big]$$
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{belief}} + \beta_{\text{jepa}}\Big[(1 - \lambda)\,\mathcal{L}_{\text{pred}} + \lambda\,\mathcal{L}_{\text{SIGReg}}\big(Z_{\text{hidden}}\big)\Big]$$
  where $\operatorname{sg}(\cdot)$ denotes stop-gradient and $\omega(e_t)$ is the event-importance weight.

* **Transition target hygiene:** For $\mathcal{L}_{\text{pred}}$, only supervise transitions where the acting opponent piece **survives to $t+1$** (and distinguish unrevealed vs. newly revealed moves so the predictor learns behavioral dynamics rather than trivially mapping a reveal token to a revealed embedding).

### 3.4 Minimal-Compute Training Pipeline

1. **Single static offline trajectory cache:** Run the frozen Ataraxos policy in `pyengine` once on Kaggle 2×T4 to record ~5,000–20,000 Classic self-play games. Store only compact integer tuples `(setup_red[40], setup_blue[40], action_ids[])`—tens of megabytes instead of gigabytes of float tensors—and replay board states on demand during training.
2. **Event-weighted loss sampling:** Set $\omega(e_t) = 1.0$ for quiet maneuvering moves and $\omega(e_t) = 4.0$ for high-information events (threats, evasions, active adjacencies, battles/reveals, Scout jumps, and high-rank engagements) so Classic's long battleless stretches don't dominate gradients.
3. **Optional future RL extension (Phase 4):** If later co-trained with RL, keep the temporal adapter running on an **unfiltered** rolling stream while caching detached $z_t$ vectors in the rollout buffer; keep move-network policy updates strictly advantage-filtered (top 25% quantile, $\ge 0.01$ mag) reading cached $z_t$, preserving the ~2.5× iteration speedup.

### 3.5 Test-Time Role: Prediction Surprise & OOD Detection

Once trained, $p_\phi$ turns latent consistency into a real-time adversarial sensor. When the opponent moves piece $j$ (event $e_t$, geometry $g_t$) and transitions the observed latent from $z_{t-1}^{(j)}$ to $z_t^{(j),\text{obs}}$, each living hidden-world particle $s^{(i)}$—which asserts a specific rank $r^{(i)}$ for piece $j$—incurs a **prediction surprise**:
$$\delta_t^{(i)} = \Big\|p_\phi\!\big(z_{t-1}^{(j)},\, r^{(i)},\, e_t,\, g_t\big) - z_t^{(j),\text{obs}}\Big\|_2$$

This yields two test-time signals directly consumed by Approach 2:
* **Relative consistency weighting:** Particles whose hypothesized rank *predicted* the opponent's observed temporal behavior get boosted relative to particles that look surprised.
* **Absolute OOD alarm:** A spike in the **minimum surprise across all particles** ($\min_i \delta_t^{(i)} > \theta_{\text{OOD}}$) indicates that *none* of the current hypotheses explain the opponent's move (e.g., an unusual human bluff, foreign setup, or off-distribution playstyle), automatically triggering fresh belief-decoder sampling and extra search waves.

### 3.6 Risks & Mitigations (Approach 1)

| Risk | Failure Mode | Mitigation |
| --- | --- | --- |
| **Over-penalizing bluffs** | Aggressive surprise temperature kills valid particles when an opponent bluffs (e.g., advancing a low piece like a Marshal) | Use gentle $\tau_s$ (start at `0.25`); never *hard-kill* a particle solely on JEPA surprise—only exact rule violations eliminate particles |
| **Representation collapse / drift** | Latents collapse to positional averages or drift away from rank semantics | Pair `SIGReg` ($\lambda = 0.05$) with supervised `belief_nll`, zero-init residual logits, and monitor per-rank calibration & entropy |
| **Overfitting self-play priors** | Adapter memorizes Ataraxos's setup habits (e.g., ~2/3 bombed-in Flags, high Bombs, back-corner Flags) | Maintain `dropout = 0.2` and validate read-only on held-out human games (see Section 6.2) |
| **AMP instability** | `fp16` overflow/underflow in `SIGReg` characteristic functions or KL terms | Wrap `SIGReg`, `log_softmax`, and surprise norms in `float32` autocast-disabled blocks |
| **Autoregressive coherence gap** | Adding independent marginal logit residuals $\Delta \ell_t^{(j)}$ ignores piece-count coupling across slots | Apply $\Delta \ell_t^{(j)}$ inside step-by-step autoregressive sampling (or mask/re-check piece multiplicity constraints during particle refill) |

---

## 4. Approach 2: Swarm-Guided Monte Carlo Search (`Pheromone-MMD`)

### 4.1 Problem Diagnosis & Why Literal ACO Fails

Ataraxos's test-time search samples roughly $1{,}000 / |\mathcal{A}|$ opponent board configurations fresh on every turn, evaluates each legal action with fixed-policy rollouts of depth 40, averages value estimates $\hat{q}$, and executes **one** tabular MMD update. This leaves substantial compute on the table on T4 hardware: it discards all prior belief inference every turn, spends identical rollout budgets on hopeless moves and razor-thin tactical choices, runs independent noise across competing moves, and never adapts effort to move criticality.

Applying literal Ant Colony Optimization (ACO) fails in adversarial imperfect-information games for two fundamental reasons:
1. **Strategy fusion:** Sharing board-square pheromone trails across incompatible hidden-world samples leaks hidden information (e.g., reinforcing an attack lane because a Bomb wasn't present in half the samples).
2. **Exploitability & value-head corruption:** Deterministic trail-following breaks Ataraxos's calibrated bluff/sandbag mix, and injecting hand-crafted board heuristics overrides a value function distilled from 163M self-play games.

Our design borrows the **stigmergic allocation and memory** patterns of swarm hybrids (analogous to `Pheromone_MCTS` blending UCB with global desirability trails, and `PFACO` replacing blind uniform starts with informed priors) strictly for **search-budget allocation and particle survival**—while keeping Ataraxos's exact value head and KL-regularized MMD decision rule intact.

### 4.2 Mechanism A: Persistent Weighted Belief-Particle Swarm

Running a 57.1M-parameter autoregressive belief decoder from scratch on every move is a major latency bottleneck on a Tesla T4. Instead, we maintain a living pool of $M$ opponent board configurations $\{s^{(1)}, \dots, s^{(M)}\}$ with normalized log-weights $\log w_i$ across turns:

1. **Exact rule elimination (zero-cost hard filter):** Whenever the opponent acts or a battle occurs, discard any particle $s^{(i)}$ violating Stratego rules:
   * A moved piece cannot be a Bomb or Flag.
   * A multi-square move forces rank = Scout.
   * A revealed battle outcome fixes the exact rank of revealed survivors/casualties (and must satisfy piece-count conservation across all 40 opponent slots).
2. **JEPA consistency pheromone (soft reweighting):** For surviving particles, apply the log-space surprise update:
   $$\log w_i \leftarrow \log w_i - \tau_s\,\delta_t^{(i)}, \qquad \log w_i \leftarrow \log w_i - \operatorname{logsumexp}(\log w)$$
   *(Note: If Approach 1 is disabled during ablations, skip this step—the persistent filter still works standalone via exact rule elimination and ESS gating.)*
3. **ESS-gated autoregressive refill:** Compute Effective Sample Size:
   $$\mathrm{ESS} = \frac{1}{\sum_{i=1}^{M} w_i^2}$$
   Invoke the heavy belief decoder **only** when $\mathrm{ESS} < \eta_{\text{ESS}} M$ (default $\eta_{\text{ESS}} = 0.35$), when all particles are eliminated, or when minimum surprise trips the OOD threshold ($\min_i \delta_t^{(i)} > \theta_{\text{OOD}}$). On normal refills, keep the top $M/2$ surviving particles and replenish $M/2$ fresh samples seeded at the median surviving log-weight so neither pool instantly dominates; on OOD spikes, perform a full reset ($M$ fresh samples).

### 4.3 Mechanism B: Multi-Wave `Pheromone-MMD` Rollout Allocation

Instead of one flat, stateless batch of uniform rollouts, execute $W$ small "ant waves" (e.g., 5 base waves × 80 rollouts = 400 base rollouts, extendable dynamically on sharp positions):

1. **Informed wave-0 initialization (in log-pheromone space):** Optional top-$K$ branching cap ($K = 16$ by prior $\pi_\theta$, configurable to `None` to test full legality). Work in **log-pheromone space** ($\log \tau$) so negative clipped advantages never create negative bases or NaNs. Seed from the frozen move prior plus any surviving cross-turn warm-start trail keyed by `(piece_start_sq_id, dst_sq)`:
   $$\log \tau^{(0)}(a) = \log \pi_\theta(a) + \begin{cases} 0 & \text{if battle/reveal occurred last turn} \\ 0.5\,\tau_{\text{prev}}(a) & \text{otherwise} \end{cases}$$
2. **Exploration + anti-pheromone wave selection:** Within each wave, score candidates by combining pheromone trail, UCB-style visit uncertainty, and **anti-pheromones** that dampen rollouts on two-square or continuous-chasing warning moves:
   $$\mathrm{score}^{(w)}(a) = \kappa\,\log \tau^{(w)}(a) + \frac{c_{\text{ucb}}}{\sqrt{N(a) + 1}} - p_{\text{anti}}\,\mathbb{I}_{\text{chase/2sq}}(a)$$
   Prioritize unvisited candidates first (ordered by $\pi_\theta$), then sample the active action set $\mathcal{C}_w$ without replacement via $\operatorname{softmax}(\mathrm{score}^{(w)})$.
3. **Stratified Common Random Numbers (CRN):** Draw a single low-variance systematic resampling slice of $k_{\text{crn}}$ particle indices from the swarm weights $w$, and run **every action in $\mathcal{C}_w$ against the exact same particle slice**. That cancels world-draw variance when comparing candidate moves head-to-head.
4. **Exact rollouts & value estimation:** Step all $|\mathcal{C}_w| \times k_{\text{crn}}$ rollouts in parallel inside `StrategoRolloutBuffer` (pinned to non-initial state) for depth $d$ (default $d = 10$ on T4; ablate vs. $d = 40$), letting the frozen move network play both sides thereafter and reading its value head at the leaf.
5. **Regularized evaporation & clipped-advantage deposit:** Update trails using *centered, clipped advantage* rather than raw max returns (preventing runaway lock-in on lucky sampled boards):
   $$\log \tau^{(w+1)}(a) = (1 - \gamma)\,\log \tau^{(w)}(a) + \eta_{\text{dep}}\,\mathbb{I}[a \in \mathcal{C}_w]\,\operatorname{clip}\!\big(\hat{q}^{(w)}(a) - \bar{q}^{(w)},\,-c,\,c\big)$$
   where $\bar{q}^{(w)}$ is the mean wave value across $\mathcal{C}_w$.
6. **Dynamic wave budgeting:** After the base $W$ waves, inspect the top-2 estimated value gap $\Delta q = \hat{q}_{(1)} - \hat{q}_{(2)}$. Trigger $W_{\text{extra}}$ additional waves (default 3) if **any** critical condition holds: (a) a battle or reveal occurred on the previous turn, (b) OOD surprise spiked, or (c) $\Delta q < 0.05$ (razor-close tactical choice).
7. **Cross-turn trail persistence:** Save centered log-pheromones keyed by `(piece_start_sq_id, dst_sq)` for the next turn. On quiet maneuvering turns, decay by $(1 - \gamma_{\text{turn}})$; on **any battle or reveal**, set $\gamma_{\text{turn}} \to 1.0$ (hard clear) so stale tactical assumptions evaporate immediately.

### 4.4 Mechanism C: Equilibrium-Safe Readout

Never sample directly from the pheromone trail $\tau$—that sacrifices Nash stability. Feed the visit-averaged rollout estimates $\hat{q}(a)$ (assigning baseline mean $\bar{q}$ to any unvisited candidates) directly into **Ataraxos's exact reverse-KL-anchored MMD update**:
$$\pi_{\text{search}} = \arg\max_{\pi}\;\langle \hat{q}, \pi \rangle - \alpha\,\mathrm{KL}(\pi, \rho) - \beta\,\mathrm{KL}(\pi, \pi_\theta) \propto \Big[\exp(\hat{q})\,\rho^{\alpha}\,\pi_\theta^{\beta}\Big]^{\frac{1}{\alpha + \beta}}$$
keeping default $\alpha = 0.002$ and $\beta = 0.02$. Draw the played move from $\pi_{\text{search}}$.

### 4.5 Evolution Path: Beyond Single-Step Search (Phase 4)

Multi-wave `Pheromone-MMD` optimizes sample allocation and belief reuse, yet its final readout still corresponds to **one** tabular update step against fixed rollout play. Once Phases 1–3 are validated, the same architecture extends naturally into **multi-iteration, knowledge-limited subgame solving**:

1. **Shallow exact tree (depth $d_{\text{tree}} = 2\text{–}4$):** Branch top-$K$ candidate moves using `StrategoRolloutBuffer` non-initial state pinning across the shared root particle bank $\{s^{(i)}\}$. Group decision nodes strictly by each player's *own observable history*—never by full particle identity—to prevent strategy fusion.
2. **Cheap internal latent propagation:** Advance node context with a single forward pass of our JEPA predictor $p_\phi(z_t, r, e_t, g_t)$ conditioned on the simulator's exact public event $e_t$, avoiding 487-channel tensor rebuilds and 57.1M-param belief re-encoding inside the tree.
3. **$T$-iteration bilateral regularized updates:** Alternate $T$ KL-regularized MMD (or CFR+) updates for *both* players inside the subgame (keeping $\alpha, \beta$ active) so bluff/sandbag/call counterplay resolves inside the lookahead tree instead of assuming a static opponent.
4. **Tree reuse & particle safety check:** Reuse surviving subtrees across consecutive moves and monitor baseline root value under $\pi_\theta$ so finite-$M$ iteration cannot overfit to specific sampled boards.

### 4.6 Risks & Mitigations (Approach 2)

| Risk | Failure Mode | Mitigation |
| --- | --- | --- |
| **Particle degeneracy** | Repeated exact filtering + surprise reweighting collapses swarm onto 1–3 boards | Monitor $\mathrm{ESS} / M$ continuously; force refill below `0.35`, inject fresh samples at median log-weight, full reset on `alive == 0` or OOD |
| **Sample overfitting** | Dynamic waves chase noisy high-variance estimates from a few lucky particles | Stratified CRN pairing, advantage clipping ($c = 0.35$), evaporation $\gamma = 0.20$, mandatory $\beta = 0.02$ MMD anchor |
| **Branch-cap blind spots** | `top_k_actions = 16` prunes a low-prior tactical capture or Flag threat | Always whitelist capturing/adjacent Flag moves or ablate `top_k_actions = None` on tactical positions |
| **Stale pheromone lock-in** | Cross-turn trail carries over after board structure shifts | Hard-clear `_edge_trail` on every battle/reveal event; apply 50% cross-turn decay otherwise |
| **Clock drift from dynamic waves** | Repeated sharp positions trigger `5 + 3` waves and exceed matched latency budget | Track rolling average seconds/move and compare all algorithms strictly at matched mean wall-clock latency |

---

## 5. End-to-End Coupled Runtime Loop

At test time, both approaches compose cleanly around the untouched Ataraxos simulator and frozen policy/belief models:

```text
Opponent moves (a_t, public event e_t, geometry g_t)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ 1. pyengine (StrategoRolloutBuffer) — EXACT rules        │
│    • ApplyActions, GetTerminatedSince, chase/2-sq flags  │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ 2. PersistentParticleSwarm.filter_exact()                │
│    • Drop particles violating move/Scout/battle/counts   │
└──────────────────────────┬───────────────────────────────┘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ 3. TemporalJEPABeliefAdapter (Approach 1)                │
│    • Step 40-slot GRU state z_t (keyed by start-sq ID)   │
│    • Score surprise δ_t^(i) for surviving particles      │
│    • Soft-reweight: log w_i ← log w_i - τ_s · δ_t^(i)    │
│    • Check OOD alarm: min_i δ_t^(i) > θ_OOD              │
└──────────────────────────┬───────────────────────────────┘
                           ▼
           ESS < 0.35·M or OOD or alive == 0?
              ├── Yes → Frozen Belief Decoder (+ Δℓ_t) refills pool
              └── No  → Reuse surviving weighted particles (0 decoder calls)
                           │
                           ▼
┌──────────────────────────────────────────────────────────┐
│ 4. PheromoneMMDSearch (Approach 2)                       │
│    • Init log τ from log π_θ + warm trail (0 if battle)  │
│    • W base waves (+ W_extra if sharp / battle / OOD)    │
│      – Select C_w via log τ + UCB - anti_pheromone       │
│      – Draw stratified CRN particle slice                │
│      – Exact pinned rollouts in pyengine (depth d)       │
│      – Evaporate & deposit clipped centered advantage    │
│    • Readout: exact KL-anchored MMD (α=0.002, β=0.02)    │
│    • Sample played move M ~ π_search                     │
└──────────────────────────────────────────────────────────┘
```

---

## 6. Validation Protocol, Ablations & Go/No-Go Gates

### 6.1 Clean Ablation Matrix

Never bundle changes blindly. Isolate each component's contribution at **matched wall-clock seconds/move** on Tesla T4:

| Variant | Particle Pool | Rollout Allocation | Belief Model | What It Isolates |
| --- | --- | --- | --- | --- |
| **B0** | Fresh every turn | Uniform flat MMD | Frozen spatial | Exact Ataraxos baseline parity |
| **S1** | Persistent (exact filter + ESS) | Uniform flat MMD | Frozen spatial | Compute savings & stability of particle reuse |
| **S2** | Persistent (exact filter + ESS) | CRN + Multi-wave `Pheromone-MMD` | Frozen spatial | Pure Monte Carlo allocation & variance gain |
| **S3** | Persistent (exact filter + ESS) | S2 + dynamic waves + cross-turn trails | Frozen spatial | Value of adaptive compute & warm-starting |
| **J1** | *Offline eval only* | N/A | Frozen + LeJEPA adapter | Belief NLL gain (with & without channels 43–108, 251–354) |
| **S3+J1** | Persistent + surprise reweight + OOD | S3 (OOD triggers extra waves) | Frozen + LeJEPA adapter | End-to-end gain of coupled JEPA + swarm |
| **S4** *(stretch)* | Persistent + surprise | Depth 2–4 bilateral MMD/CFR+ + $p_\phi$ | Frozen + LeJEPA adapter | Gain of breaking single-step search ceiling |

### 6.2 Evaluation Methodology

* **Classic Stratego match harness:** Enforce the **200-move battleless draw rule** (matching Strategus evaluation). Always run **paired/mirrored setups** (swap Red/Blue on every starting board pair) to cancel setup luck, log every game immediately to JSONL (surviving Kaggle's 12-hour session cap), and report Effective Win Rate $(W + 0.5D) / N$ with **Wilson 95% confidence intervals**. Because randomization compresses Stratego margins (Ataraxos used 2,000 games per raw checkpoint pair in its training matrix), start with 100 paired setups (200 games) for coarse signal and expand only promising winners.
* **Fast belief metrics before full games:** Evaluate Approach 1 first using teacher-forced hidden-piece NLL and calibration error—segmented by game phase (early moves 1–100, midgame 101–400, late game 400+ where cumulative booleans saturate)—and explicitly run an **ablation toggle masking out channels 43–108 and 251–354**.
* **Read-only human OOD test:** Use the publicly released archive of the **20 Ataraxos vs. Pim Niemeijer games** (`ataraxosai.github.io`; 15 wins, 1 loss, 4 draws) strictly as a *held-out, zero-training* validation set to test whether the temporal LeJEPA adapter and OOD surprise alarm generalize to human play without hurting calibration.

### 6.3 Phased Milestones & Gate Criteria

1. **Gate 0 — Upstream Probe & T4 Micro-Benchmark (Zero training):** Build `pyengine` once for `sm_75`, archive it as a private Kaggle Dataset, inspect `pretrained/final_run`, and measure `belief_decode_100_ms`, `rollout_1000_d40_ms`, and `rollout_400_d10_ms` on 1 T4. *Pass:* reproducible setup, confirmed model weights, known latency budget.
2. **Gate 1 — Zero-Training Swarm Shootout (`B0` vs. `S1`–`S3`):** Implement `PersistentParticleSwarm` + `PheromoneMMDSearch` with zero weight updates. *Pass:* fewer belief-decoder calls/game and equal-or-higher Effective Win Rate at matched T4 seconds/move (or equal strength at lower latency).
3. **Gate 2 — Offline LeJEPA Belief Adapter (`J1`):** Dump one static Classic game cache, train `TemporalJEPABeliefAdapter` in `fp16` AMP (with `fp32` `SIGReg`). *Pass:* strictly lower overall and move-400+ belief NLL than frozen baseline (plus non-catastrophic NLL when cumulative boolean channels are zeroed), and lower/calibrated surprise on held-out human games.
4. **Gate 3 — Closed-Loop Coupled Agent (`S3+J1` vs. `S3` & `B0`):** Wire $\delta_t^{(i)}$ into particle reweighting and OOD alarms. *Pass:* measurable win-rate improvement or sharper tactical/late-game accuracy over `S3` at matched latency.
5. **Gate 4 — Stretch (Subgame Solving / Adapter RL):** Proceed to depth 2–4 bilateral MMD/CFR+ solving with internal $p_\phi$ propagation—or tiny KL-anchored move-adapter fine-tuning—only after Gates 1–3 clear.

---

## 7. Starting Hyperparameter Baseline

| Module | Parameter | Initial Value | Role |
| --- | --- | :---: | --- |
| **Particle Swarm** | $M$ (`num_particles`) | `256` | Pool size maintained across turns |
| **Particle Swarm** | $\eta_{\text{ESS}}$ (`ess_refill_ratio`) | `0.35` | Refill trigger threshold ($\mathrm{ESS} < 0.35M$) |
| **Particle Swarm** | $\tau_s$ (`surprise_temp`) | `0.25` | Gentle log-weight penalty on surprise |
| **Particle Swarm** | $\theta_{\text{OOD}}$ (`ood_surprise_threshold`) | `1.5` | Triggers full reset + extra waves (calibrate on val set) |
| **Pheromone-MMD** | `num_waves` / `extra_waves_sharp` | `5` / `3` | 400 base rollouts (+240 on sharp/battle/OOD) |
| **Pheromone-MMD** | `wave_rollouts` / `rollout_depth` | `80` / `10` | Rollouts per wave; compare depth `10` vs. `40` |
| **Pheromone-MMD** | `top_k_actions` | `16` | Prior branching cap (ablate vs. `None`) |
| **Pheromone-MMD** | $\gamma$ / $\gamma_{\text{turn}}$ | `0.20` / `0.50` | Per-wave & cross-turn evaporation (1.0 on battle) |
| **Pheromone-MMD** | $\eta_{\text{dep}}$ / $c$ (`adv_clip`) | `1.0` / `0.35` | Log-pheromone advantage deposit & clip |
| **Pheromone-MMD** | $\kappa$ / $c_{\text{ucb}}$ / $p_{\text{anti}}$ | `1.0` / `0.35` / `2.0` | Trail power, exploration bonus, chase/2-sq penalty |
| **Pheromone-MMD** | $\alpha$ / $\beta$ | `0.002` / `0.02` | Exact Ataraxos MMD reverse-KL anchors |
| **LeJEPA Adapter** | `latent_dim` / `dropout` | `128` / `0.2` | Compact 40-slot GRU dim; OOD dropout |
| **LeJEPA Adapter** | $\lambda$ (`lambda_sigreg`) / `num_slices` | `0.05` / `512` | `SIGReg` weight & random 1D projections (`fp32`) |
| **LeJEPA Adapter** | $\beta_{\text{jepa}}$ / event weights | `0.5` / `1.0` vs. `4.0` | JEPA loss weight; quiet vs. key-event weighting |
| **Runtime** | `amp_dtype` / `max_battleless_moves` | `float16` / `200` | T4 AMP safety; Strategus eval parity |

---

## 8. Open Items Pending Gate-0 Verification

Before writing the final `strategum/adapters.py` glue layer against `third_party/ataraxos`, four facts must be measured directly from the repo and a live Tesla T4 session:

1. **Checkpoint completeness:** Confirm whether `AtaraxosAI/stratego`'s `pretrained/final_run` ships all three Classic weights (setup, move, *and* belief) or only a subset (which dictates whether Gate 1 can run zero-training immediately).
2. **Exact internal API signatures:** Inspect the Python module layouts and tensor shapes around belief-encoder token outputs (to gather the $d=512$ vectors keyed by starting-square channels 355–454) and `StrategoRolloutBuffer` non-initial state pinning for rollouts.
3. **T4 latency ratio:** Record actual `belief_decode_100_ms` vs. `rollout_400_d10_ms` and `rollout_1000_d40_ms` to tune `num_particles`, `num_waves`, and `ess_refill_ratio` so paired 200-game evaluations fit comfortably inside 12-hour Kaggle runs.
4. **Calibrating $\theta_{\text{OOD}}$ and $\tau_s$:** Measure the empirical distribution of $\delta_t^{(i)}$ on in-distribution self-play vs. out-of-distribution games once `J1` finishes its first offline epoch, replacing the placeholder `1.5` threshold with a quantile-based cutoff (e.g., 98th percentile of in-distribution minimum surprise).