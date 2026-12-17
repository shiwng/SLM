# SLM

**An IDE to train models.**

Connect a frontier model, choose a smaller open-weight model, and describe what it should learn. The frontier model proposes the experiment; the local trainer runs it.

![A frontier recipe and an editable local model feed the trainer, which produces a frozen candidate](figures/training-loop.svg)

## 1. Train from examples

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

## 2. Prove it learned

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

## 3. Weight editing is a separate experiment

$$
\theta'=\theta_0+\Delta\theta,\qquad
\operatorname{supp}(\Delta\theta)\subseteq S.
$$

$S$ is the approved set of editable weights. Compare any direct edit with a matched random edit and an unchanged base before calling it a win. This is research, not the default training path.

## Scope

- **Train:** user-approved examples and a compatible editable checkpoint, such as a supported local or Hugging Face Safetensors snapshot.
- **Connect:** Ollama and LM Studio can expose models for inference. A server tag or GGUF file is not automatically an editable training checkpoint.
- **Keep:** preserve the base and return a separate candidate. The local adapter path exists; broad provider coverage, verified gains on custom tasks, and portable merged export are still open.

[LoRA](https://arxiv.org/abs/2106.09685) · [Weight-space editing](https://arxiv.org/abs/2611.28833)
