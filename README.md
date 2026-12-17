<p align="center">
  <img src="figures/slm-wordmark.svg" alt="SLM" width="720">
</p>
<p align="center"><strong>The IDE for training your models.</strong></p>
<p align="center">Describe the change. Train a candidate. Test it against the original.</p>
<p align="center"><a href="https://github.com/shiwng/SLM/releases/tag/v2.0.16-preview.1"><img src="figures/install.svg" alt="Install" width="110"></a></p>

![Improve Model view with the Qwen target, original and candidate scores, and the option to train from examples](figures/improve-model.png)

![Model Lab view with model sources, local runtime selection, and baseline evaluation](figures/model-lab.png)

## Install

[SLM 2.0.16 Preview](https://github.com/shiwng/SLM/releases/tag/v2.0.16-preview.1) is available as a DMG for Apple Silicon Macs (macOS 13 or later).

**Preview:** not notarized and did not pass Gatekeeper in preflight. Do not enter real API keys in agent presets or command fields; they may be stored locally in plaintext. This repository contains the research README and figures, not the app source.

![A frontier recipe and an editable local model feed the trainer, which produces a frozen candidate](figures/training-loop.svg)

## 1. Can a model rewrite its own weights?

**Frontier-guided editing:** an external model proposes a patch. **Self-editing:** the same model acts as editor. Neither requires a gradient update in the cited experiments.

![An editor proposes a bounded patch. Keep it only if it passes development checks.](figures/rewrite-equation.svg)

The editor sees diagnostic and development feedback. The sealed set stays hidden.

![Published results from a damaged-copy repair experiment and two selected Self-WSP math runs](figures/weight-rewriting-evidence.svg)

*Results reported by the papers, not SLM.* [Rewrite Own Weights](https://arxiv.org/abs/2611.21885) reports repair of a deliberately damaged copy. [Self-WSP](https://arxiv.org/abs/2611.28833) reports selected math gains and finds that random search sometimes competes. Neither establishes a general self-improvement guarantee.

## 2. A local weight edit as least squares

Fit the layer to the new targets while discouraging changes on background examples. This is a regularized single-layer model inspired by [MEMIT](https://arxiv.org/abs/2210.07229), not its full multilayer algorithm.

![R is the target residual. Minimize squared error and protect background keys, then solve the stated normal equation.](figures/weight-fit-equation.svg)

Solve the linear system. A small residual does not establish a behavior change.

## 3. Train an adapter

Train on approved answers. Keep the base weights frozen.

![Average negative log probability over answer tokens. Add the scaled low-rank product BA to a frozen base layer.](figures/adapter-equation.svg)

![Log-scale comparison of adapter parameter counts at ranks 4–64 and a dense update](figures/adapter-rank.svg)

*Computed example, not a benchmark.* Rank 16 trains 131,072 parameters for this layer, versus 16,777,216 dense parameters. That is 0.78125% of the dense count. It does not imply an equivalent change in runtime, memory, or quality.

### Compare the directions two adapters learn

Compare the leading directions in two learned updates. Here the norm is the Frobenius norm.

![Squared Frobenius overlap between two orthonormal bases divided by the smaller rank.](figures/overlap-equation.svg)

![Three synthetic grayscale heatmaps compare shared, reordered, and independently random directions](figures/subspace-overlap.svg)

*Original synthetic data, inspired by the three-panel comparison in [LoRA](https://arxiv.org/abs/2106.09685).* White means full overlap; black means none.

## 4. Compress a layer, not its score

When the calibration activations have full-rank covariance, [activation-weighted low-rank compression](https://arxiv.org/abs/2403.07378) gives:

![With a full-rank calibration covariance, whiten activations, truncate WS, and compute squared error from the discarded spectrum.](figures/compression-equation.svg)

![A synthetic singular spectrum illustrates how relative compression error falls with retained rank](figures/spectral-tail.svg)

*Synthetic spectrum, no benchmark claim.* A layer-level approximation bound does not guarantee model-level accuracy.

## 5. Prove it learned

![Diagnostics and development precede a frozen candidate and sealed comparison with the base and prompt-only control](figures/sealed-evaluation.svg)

Score the same sealed examples for both models. Higher is better.

![Measure paired gains on sealed cases and require a confidence bound and protected-task tolerances.](figures/eval-equation.svg)

Freeze the candidate before opening the sealed set. Use the base and a strong prompt-only baseline as controls. If the evidence is missing or too thin, mark the run **unverified**.

## Scope

- **Train:** user-approved examples and a compatible editable checkpoint, such as a supported local or Hugging Face Safetensors snapshot.
- **Connect:** Ollama and LM Studio can expose models for inference. A server tag or GGUF file is not automatically an editable training checkpoint.
- **Keep:** preserve the base and return a separate candidate. The local adapter path exists; broad provider coverage, verified gains on custom tasks, and portable merged export are still open.
