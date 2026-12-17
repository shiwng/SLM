<p align="center">
  <img src="figures/slm-wordmark.svg" alt="SLM" width="720">
</p>
<p align="center"><strong>The IDE for training your models.</strong></p>
<p align="center">Describe the change. Train a candidate. Test it against the original.</p>
<p align="center"><a href="#install"><img src="figures/install.svg" alt="Install" width="110"></a></p>

![Improve Model view with the Qwen target, original and candidate scores, and the option to train from examples](figures/improve-model.png)

![Model Lab view with model sources, local runtime selection, and baseline evaluation](figures/model-lab.png)

## Install

Private macOS preview. No installer is published in this repository yet.

![A frontier recipe and an editable local model feed the trainer, which produces a frozen candidate](figures/training-loop.svg)

## 1. Can a model rewrite its own weights?

**Frontier-guided editing:** an external model proposes a patch. **Self-editing:** the same model acts as editor. Neither requires a gradient update in the cited experiments.

$$
\begin{aligned}
\Delta_t &=
   \mathcal E_{\psi_t}\big(\theta_t,\mathcal D_{\mathrm{diag}},\mathcal H_t\big),\\
\widetilde\theta_t&=\theta_t+\Delta_t,\qquad
   \operatorname{supp}(\Delta_t)\subseteq S,\quad
   \|\Delta_t\|_0\le B,\quad \|\Delta_t\|_F\le\rho,\\
\theta_{t+1}&=
\begin{cases}
\widetilde\theta_t,& A_{\mathrm{dev}}(\widetilde\theta_t,\theta_t)=1,\\
\theta_t,& \text{otherwise}.
\end{cases}
\end{aligned}
$$

The proposal sees diagnostics and prior development feedback $\mathcal H_t$, never the sealed set. Self-editing sets $\psi_t=\theta_t$; frontier-guided editing uses a separate $\psi_t$. $S,B,\rho$ bound where and how far a patch can move.

![Published results from a damaged-copy repair experiment and two selected Self-WSP math runs](figures/weight-rewriting-evidence.svg)

*Results reported by the papers, not SLM.* [Rewrite Own Weights](https://arxiv.org/abs/2611.21885) reports repair of a deliberately damaged copy. [Self-WSP](https://arxiv.org/abs/2611.28833) reports selected math gains and finds that random search sometimes competes. Neither establishes a general self-improvement guarantee.

## 2. A local weight edit as least squares

Treat one projection as a map from activation keys $K$ to desired values $M$. Use background keys $K_0$ to penalize collateral change. This is a regularized single-layer model inspired by [MEMIT](https://arxiv.org/abs/2210.07229), not its full multilayer algorithm.

$$
R=M-W_0K,\qquad
\mathcal J(\Delta)=
\|\Delta K-R\|_F^2+\lambda\|\Delta K_0\|_F^2+\mu\|\Delta\|_F^2.
$$

$$
\nabla_\Delta\mathcal J
=2(\Delta K-R)K^\top+2\lambda\Delta K_0K_0^\top+2\mu\Delta .
$$

$$
\Delta^\star\big(KK^\top+\lambda K_0K_0^\top+\mu I\big)=RK^\top,\qquad \mu>0 .
$$

Solve the linear system. A small residual does not establish a behavior change.

## 3. Train an adapter

For approved prompts $x$ and answers $y$, optimize the answer tokens while keeping the base frozen.

$$
\mathcal L_{\mathrm{SFT}}(\phi)
=-\frac{1}{N_{\mathrm{ans}}}
\sum_{(x,y)\in\mathcal D_{\mathrm{train}}}
\sum_{t=1}^{|y|}\log p_{\theta_0,\phi}(y_t\mid x,y_{<t}).
$$

For a projection $W_0\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$, an adapter trains $A$ and $B$:

$$
W'=W_0+\frac{\alpha}{r}BA,\qquad
\operatorname{rank}(BA)\le r,\qquad
N_{\mathrm{adapter}}=r(d_{\mathrm{in}}+d_{\mathrm{out}}).
$$

![Log-scale comparison of adapter parameter counts at ranks 4–64 and a dense update](figures/adapter-rank.svg)

*Computed example, not a benchmark.* Rank 16 trains 131,072 parameters for this layer, versus 16,777,216 dense parameters. That is 0.78125% of the dense count. It does not imply an equivalent change in runtime, memory, or quality.

### Compare the directions two adapters learn

For orthonormal bases $U$ and $V$, compare their first $i$ and $j$ directions:

$$
\phi(i,j)=
\frac{\|U_{[:,1:i]}^\top V_{[:,1:j]}\|_F^2}{\min(i,j)}
=\frac{\sum_{\ell=1}^{\min(i,j)}\cos^2\vartheta_\ell}{\min(i,j)}\in[0,1].
$$

![Three synthetic grayscale heatmaps compare shared, reordered, and independently random directions](figures/subspace-overlap.svg)

*Original synthetic data, inspired by the three-panel comparison in [LoRA](https://arxiv.org/abs/2106.09685).* White means full overlap; black means none.

## 4. Compress a layer, not its score

Let $X$ hold calibration activations and choose an invertible $S$ with $SS^\top=XX^\top$ when the covariance is full rank. Under that assumption, [activation-weighted low-rank compression](https://arxiv.org/abs/2403.07378) gives:

$$
\begin{aligned}
\|(W-W_k)X\|_F^2
 &=\operatorname{tr}\!\big((W-W_k)XX^\top(W-W_k)^\top\big)\\
 &=\|(W-W_k)S\|_F^2,\\
W_k^\star&=[WS]_kS^{-1},\qquad
\|(W-W_k^\star)X\|_F^2=\sum_{i>k}\sigma_i(WS)^2 .
\end{aligned}
$$

![A synthetic singular spectrum illustrates how relative compression error falls with retained rank](figures/spectral-tail.svg)

*Synthetic spectrum, no benchmark claim.* A layer-level approximation bound does not guarantee model-level accuracy.

## 5. Prove it learned

![Diagnostics and development precede a frozen candidate and sealed comparison with the base and prompt-only control](figures/sealed-evaluation.svg)

On each sealed case, compare the candidate and control using the same scorer $s$. For a higher-is-better metric:

$$
\widehat{\Delta}
=\frac{1}{n}\sum_{i=1}^{n}
\big[s(\text{candidate},x_i)-s(\text{control},x_i)\big].
$$

A proposed verification rule sets a minimum useful gain $\delta$ before training and checks protected tasks $J$ against tolerances $\varepsilon_j$:

$$
\operatorname{LCB}(\Delta)\ge\delta,\qquad
\Delta_j\ge-\varepsilon_j\quad(j\in J).
$$

Freeze the candidate before opening the sealed set. Use the base and a strong prompt-only baseline as controls. If the evidence is missing or too thin, mark the run **unverified**.

## Scope

- **Train:** user-approved examples and a compatible editable checkpoint, such as a supported local or Hugging Face Safetensors snapshot.
- **Connect:** Ollama and LM Studio can expose models for inference. A server tag or GGUF file is not automatically an editable training checkpoint.
- **Keep:** preserve the base and return a separate candidate. The local adapter path exists; broad provider coverage, verified gains on custom tasks, and portable merged export are still open.
