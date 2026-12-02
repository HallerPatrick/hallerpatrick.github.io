---
layout: post
clickable: true
layout_type: "Essay"
title_prefix: "Residual Stream"
title: "An Appreciation of the Backbone of every LLM"
comments: false
published: true
cover: "/assets/images/residuals/social-card.png"
description: "Why an LLM is better understood as a stack of layers enriching one shared hidden state, and what Hyper-Connections, mHC, Attention Residuals and looped models change about it."
keywords: "Residual Stream, Transformers, Hyper-Connections, mHC, Attention Residuals, AttnRes, Looped Language Models, Layer Pruning"
---

<script>
  window.MathJax = { tex: { inlineMath: [["\\(", "\\)"]], displayMath: [["\\[", "\\]"]] } };
</script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"></script>
<link rel="stylesheet" href="{{ '/assets/css/residual-stream.css' | relative_url }}">

<div data-rs-stage="intro"></div>

Some time ago, I ran a small experiment that followed an interpretability paper by [Bick et al.](https://arxiv.org/pdf/2504.18574): I removed layers from a pretrained LLM and measured how its downstream scores changed. Because I thought of a deep network as a chain of dependent transformations, I expected performance to collapse. Instead, the scores declined gradually, and on some tasks they did not decline at all.

<img class="post-image" src="{{ '/assets/images/residuals/pruning.png' | relative_url }}" alt="Downstream scores after pruning layers">
<p class="rs-note">Figure from <a href="https://arxiv.org/pdf/2504.18574">Bick et al. (2025)</a>.</p>

As the figure shows, knowledge scores decrease gradually as more layers are pruned, and MMLU remains nearly constant until layer 17, that is, until layers 31 through 17 have been removed.

This result is difficult to reconcile with the common picture of a neural network as a pipeline, in which layer 1 transforms the input and passes it to layer 2, which transforms it again, and so on. If one function were removed from the middle of such a call chain, the program should fail.

A different picture explains the result better. Each token has one hidden state, which every layer *reads* and to which every layer *adds* an update, so that the layers act as enrichers of a shared state. This shared state is the **residual stream**. Much of the current research on architectures, including Hyper-Connections, DeepSeek's mHC, Kimi's Attention Residuals and looped models, can be read as a set of proposals for how this stream should be organized.

This post therefore describes what the residual stream is, why it makes LLMs robust to the removal of layers, where it is limited, and how recent work addresses these limitations.

<div data-rs-stage="compose"></div>

<p style="color:gray;padding-top:50px"><i class="fa fa-circle" style="color:orange"></i> Chapter 1</p>
## Two ways to look at the same network

Modern decoder-only transformers are built from blocks of the following form, which is the "Pre-Norm" variant used in nearly all LLMs:

$$
h_{l+1} = h_l + f_l\big(\mathrm{Norm}(h_l)\big)
$$

Here $$h_l$$ denotes the hidden state of a single token as it enters layer $$l$$, and $$f_l$$ is either an attention block or an MLP. The essential term is $$h_l \,+$$, because the layer computes an update and adds it to the state it received instead of replacing that state.

If this recurrence is unrolled over all $$L$$ layers, the result is

$$
h_L = h_0 + \sum_{l=0}^{L-1} f_l\big(\mathrm{Norm}(h_l)\big), \qquad \text{logits} = W_U \, \mathrm{Norm}(h_L)
$$

where $$h_0$$ is the token embedding and $$W_U$$ the unembedding matrix. The final representation is therefore *the embedding plus the sum of all updates that the layers have written*. Each layer reads the current state through a normalization and a few linear projections, and it writes its result back by addition. The figure below contrasts both views, and a layer can be removed in each of them.

<figure class="rs-fig" data-rs-fig="compose">
  <p class="rs-title">Figure 1 · Same network, two mental models</p>
  <figcaption>In the composition view (A), each function consumes exactly the output of its predecessor, so that removing one function leaves all downstream functions with inputs they have never seen. In the residual view (B), removing a layer deletes one term from the sum, while the stream and the contributions of all other layers remain.</figcaption>
</figure>

Formally, a residual network is still a composition, since each block is the map $$h \mapsto h + f_l(\mathrm{Norm}(h))$$ and the network chains $$L$$ of these maps. Because each map is close to the identity, however, the network behaves more like a sum of small edits than like a deep chain of transformations.

Anthropic's [Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) (Elhage et al., 2021) established this view in interpretability research. It describes the residual stream as a communication channel that performs no computation itself: layers communicate only by writing to it and reading from it, and because the stream is high-dimensional, different layers can use different subspaces without interfering with each other. Attention heads are the only components that move information *between* token positions, whereas all other computation stays within the stream of a single token.

For this reason, part of the literature generalizes attention to a **token mixer**, a role that competitive alternatives such as the delta-rule family (GDN, KDA, EDA, etc.) and state-space models (Mamba) can also fill, while the MLP serves as the **channel mixer**.

<div data-rs-stage="paths"></div>

<p style="color:gray;padding-top:50px"><i class="fa fa-circle" style="color:orange"></i> Chapter 2</p>
## Why you can cut an LLM and it keeps working

### Many paths instead of one

[Veit et al. (2016)](https://arxiv.org/abs/1605.06431) offer an intuitive explanation for why residual networks tolerate missing layers, although they studied ResNets for image classification. If each block is written as $$(I + f_l)$$, the product for three layers expands to

$$
(I + f_3)(I + f_2)(I + f_1) = I + f_1 + f_2 + f_3 + f_2 f_1 + f_3 f_1 + f_3 f_2 + f_3 f_2 f_1
$$

Each term corresponds to a *path* through the network that either visits or skips each layer. With $$L$$ layers there are $$2^L$$ paths, and most of them have a length of about $$L/2$$. The expansion is exact only if the $$f_l$$ are linear, so for nonlinear layers it remains an intuition, albeit a useful one.

When one layer is deleted from a plain network without skip connections, its single path is destroyed. In a residual network, by contrast, only the half of the paths that pass through that layer is lost, whereas the other half, which has the same distribution of lengths, remains intact.

<figure class="rs-fig" data-rs-fig="paths">
  <p class="rs-title">Figure 2 · Paths through a residual network</p>
  <figcaption>Number of paths of each length in the unrolled view of an L-layer residual network, which follows a binomial distribution. Deleting a layer removes the dashed half of the paths, while the surviving paths keep the same shape, shifted by at most one. Veit et al. showed that deleting single blocks from a trained ResNet barely changes its error, whereas the same intervention reduces a VGG network to chance level.</figcaption>
</figure>

<div data-rs-stage="prune"></div>

### The same holds for LLMs

Several studies report the same effect for LLMs, and to a larger degree than one might expect:

- [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887) (Gromov et al., 2024) removes contiguous blocks of layers from open-weight models such as Llama-2-70B and observes minimal degradation on question-answering benchmarks until a large fraction of the layers, up to roughly half, has been removed, provided that a short QLoRA "healing" step follows the pruning. The block to remove is selected by the angular distance between its input and output, since a block that barely changes the direction of the stream is a good candidate.
- [ShortGPT](https://arxiv.org/abs/2403.03853) (Men et al., 2024) uses a similar score, "Block Influence", which is one minus the cosine similarity between a layer's input and output, and finds substantial redundancy across the layers of LLMs.
- [The Remarkable Robustness of LLMs: Stages of Inference?](https://arxiv.org/abs/2406.19384) (Lad et al., 2024) deletes *and swaps* adjacent layers and finds that the models retain most of their prediction accuracy without any fine-tuning. Although swapping two functions in a call chain should be fatal, swapping two edits to a shared state often has little effect.

The first and last layers are an exception in all of these studies, because they map tokens to features and features back to a next-token distribution, so that removing them causes large losses. The redundancy is concentrated in the middle and later layers.

<div data-rs-stage="lens"></div>

### You can read the stream mid-way

A further indication that the stream is a shared workspace is that the hidden state after *any* intermediate layer can be passed through the final norm and the unembedding to obtain a reasonable next-token distribution. This technique is known as the [logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens) (nostalgebraist, 2020). Its predictions are vague in early layers and become sharper with depth, as though every layer refined a running estimate. The [tuned lens](https://arxiv.org/abs/2303.08112) (Belrose et al., 2023) improves on it with a small learned affine map per layer, which indicates that the representation drifts somewhat across depth. Nevertheless, the fact that a (nearly) shared readout works at all implies that the layers write into approximately the same space.

<div data-rs-stage="dilution"></div>

<p style="color:gray;padding-top:50px"><i class="fa fa-circle" style="color:orange"></i> Chapter 3</p>
## The downside of one shared lane

Because every layer writes into the same vector with a fixed weight of 1 and nothing is ever removed, the stream grows with depth.

Under Pre-Norm, this growth has a specific consequence. Each layer *reads* a normalized version of the stream and therefore does not see its growing magnitude, but it *writes* an unnormalized update, so that an update of fixed size becomes a progressively smaller relative change. The [Attention Residuals paper](https://arxiv.org/abs/2603.15031) calls this effect *PreNorm dilution*: hidden-state magnitudes grow as $$O(L)$$ with depth, which dilutes each layer's contribution and forces later layers to learn larger outputs in order to influence the accumulated state.

The toy model below illustrates the mechanism. Every layer writes a vector of equal size into a 256-dimensional stream. If the writes point in random, unrelated directions, the stream grows like $$\sqrt{L}$$, whereas it grows like $$L$$ if they share a common direction. In both cases, the write of a deep layer is a small fraction of the state to which it is added.

<figure class="rs-fig" data-rs-fig="dilution">
  <p class="rs-title">Figure 4 · Toy model of stream growth (not a real model)</p>
  <figcaption>Each of 32 layers adds a unit-length vector to the stream, and the slider sets how strongly the writes share a common direction. Top: norm of the stream after each layer, with √L and L as reference. Bottom: size of each layer's write relative to the stream at the moment it is written.</figcaption>
</figure>

This mechanism connects to the pruning results. If the write of a deep layer only nudges the stream, the angle between that layer's input and output is small, so that removing the layer changes little; Gromov et al. and ShortGPT use precisely this angle to decide which layers to remove. Some of the apparently redundant layers may therefore be layers that the architecture does not allow to contribute strongly enough.

The AttnRes paper identifies two further limitations of a single additive lane. Since a layer only sees the *mixture* of all preceding outputs, it cannot selectively retrieve an individual contribution, such as the output of layer 3. Moreover, attention and MLP layers must read the same mixture, although they might benefit from different weightings.

<div data-rs-stage="engineer"></div>

<p style="color:gray;padding-top:50px"><i class="fa fa-circle" style="color:orange"></i> Chapter 4</p>
## Engineering the stream

If the stream is this central, the network could also learn how it is organized. Recent proposals address three distinct questions: how *wide* the stream should be, *how* layers read from it, and how *often* they write into it. The diagrams below summarize each design, and the following sections discuss them in turn.

<figure class="rs-fig" data-rs-fig="variants">
  <p class="rs-title">Figure 5 · Ways to wire the residual stream</p>
  <div data-rs-caption="res"><p>Standard residual: \( h_{l+1} = h_l + f_l(\mathrm{Norm}(h_l)) \). The stream has one lane, and every write has weight 1.</p></div>
  <div data-rs-caption="hc"><p>Hyper-Connections: \( x_{l+1} = H^{\mathrm{res}}_l x_l + {H^{\mathrm{post}}_l}^{\top} F(H^{\mathrm{pre}}_l x_l) \) with \( x_l \in \mathbb{R}^{n \times C} \). The stream is \( n \) lanes wide: \( H^{\mathrm{pre}} \) mixes the lanes into the layer input, \( H^{\mathrm{post}} \) distributes the output back, and \( H^{\mathrm{res}} \) mixes the lanes with each other. The mixing weights in the diagram are random and serve only as illustration.</p></div>
  <div data-rs-caption="mhc"><p>mHC: the wiring is the same, but \( H^{\mathrm{res}}_l \) is projected with Sinkhorn-Knopp onto the doubly stochastic matrices, whose rows and columns sum to 1 and whose entries are non-negative. Mixing can therefore move signal between lanes, although it can neither amplify nor cancel it.</p></div>
  <div data-rs-caption="attn"><p>Attention Residuals: \( h_l = \sum_{i=0}^{l-1} \alpha_{i \to l}\, v_i \) with \( v_0 = h_1 \) (the embedding), \( v_i = f_i(h_i) \), and \( \alpha_{i \to l} = \mathrm{softmax}_i\big(w_l^{\top} \mathrm{RMSNorm}(v_i)\big) \). Each layer attends over all previous layer outputs with its own learned query \( w_l \). The weights shown are illustrative, but they follow the pattern reported in the paper, in which most weight falls on the previous layer and some on the embedding.</p></div>
  <div data-rs-caption="loop"><p>Looping: a block \( R \) with shared weights is applied \( T \) times, and each application reads the stream and writes a refinement back. Depth, and thus compute, grows with \( T \), whereas the parameter count stays constant.</p></div>
  <figcaption>Wiring diagrams, simplified. Normalization layers are omitted.</figcaption>
</figure>

<div data-rs-stage="hc"></div>

### Hyper-Connections: make the stream wider

[Hyper-Connections](https://arxiv.org/abs/2409.19606) (Zhu et al., ByteDance, ICLR 2025) replace the single residual vector with $$n$$ parallel copies, so that the stream becomes an $$n \times C$$ matrix instead of a $$C$$-dimensional vector. Each layer receives three small learnable mappings: one mixes the $$n$$ lanes into the layer input, one distributes the layer output over the lanes, and an $$n \times n$$ matrix mixes the lanes with each other:

$$
x_{l+1} = H^{\mathrm{res}}_l \, x_l + {H^{\mathrm{post}}_l}^{\top} \, F\big(H^{\mathrm{pre}}_l \, x_l,\; W_l\big)
$$

Because the layers still receive a standard $$C$$-dimensional input, the expensive part of the model is unchanged. The stream, however, gains capacity, and the network learns how strongly each layer's output is mixed in and to which lanes it is routed. With $$n = 1$$ and all mappings set to 1, the formulation reduces to the standard residual.

<div data-rs-stage="mhc"></div>

### mHC: make it wider, safely

Hyper-Connections become unstable at scale. DeepSeek's [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880) (December 2025) observes that, when HC is unrolled over many layers, the signal from an early layer reaches a late layer multiplied by the product $$\prod_l H^{\mathrm{res}}_l$$. In a standard residual this product is the identity, which provides the stable "gradient highway", whereas unconstrained matrices allow it to drift arbitrarily far from the identity. In their 27B model, the maximum gain of this composite mapping peaks at around 3000, and training exhibits a loss spike.

mHC therefore constrains every $$H^{\mathrm{res}}_l$$ to be *doubly stochastic*, i.e., non-negative with every row and every column summing to 1. Such a matrix can only redistribute signal between lanes, since its spectral norm is at most 1, and because a product of doubly stochastic matrices is again doubly stochastic, the constraint holds at arbitrary depth. The projection uses the classic [Sinkhorn-Knopp](https://en.wikipedia.org/wiki/Sinkhorn%27s_theorem) algorithm, which exponentiates the raw matrix and then alternately normalizes its columns and rows (20 iterations in the paper). $$H^{\mathrm{pre}}$$ and $$H^{\mathrm{post}}$$ are kept non-negative with sigmoids so that signals cannot cancel each other.

<figure class="rs-fig" data-rs-fig="sinkhorn">
  <p class="rs-title">Figure 6 · Sinkhorn-Knopp and why the constraint matters</p>
  <figcaption>Left: a random positive 4×4 matrix, whose columns and then rows are normalized at each Sinkhorn step; sums that have not yet reached 1 are highlighted. Right: a toy version of the depth problem, showing the gain (maximum absolute row sum) of a product of 60 random near-identity 4×4 matrices, unconstrained versus Sinkhorn-projected. While the projected product stays at 1 up to Sinkhorn's finite-iteration error, the unconstrained product drifts by orders of magnitude. In the real 27B model, mHC reduces the composite gain from about 3000 to about 1.6.</figcaption>
</figure>

With $$n = 4$$ lanes, mHC increases training time by about 6.7%. On the 27B model it outperforms both the baseline and HC on most benchmarks; BBH, for example, rises from 43.8 (baseline) and 48.9 (HC) to 51.0, and MMLU from 59.0 and 63.0 to 63.4.

<div data-rs-stage="attnres"></div>

### Attention Residuals: let each layer choose what to read

Kimi's [Attention Residuals](https://arxiv.org/abs/2603.15031) (March 2026) addresses a different aspect of the problem. It observes that the residual recurrence over depth resembles an RNN over time, because all prior information is compressed into a single state $$h_l$$ and combined with fixed weights. Since transformers resolved this limitation in the time dimension by replacing recurrence with attention, AttnRes applies the same idea to depth:

$$
h_l = \sum_{i=0}^{l-1} \alpha_{i \to l} \, v_i, \qquad
v_i = \begin{cases} h_1 & i = 0 \\ f_i(h_i) & i \geq 1 \end{cases}, \qquad
\alpha_{i \to l} = \frac{\exp\!\big(w_l^{\top} \mathrm{RMSNorm}(v_i)\big)}{\sum_{j=0}^{l-1} \exp\!\big(w_l^{\top} \mathrm{RMSNorm}(v_j)\big)}
$$

Each layer thus *attends* over the individual outputs of all previous layers and the embedding instead of receiving their sum. Because the query $$w_l$$ is a single learned vector per layer, the number of additional parameters is negligible. The RMSNorm on the keys prevents layers with large outputs from dominating the weights, which directly addresses the dilution problem from Chapter 3. Moreover, the $$w_l$$ are initialized to zero, so that every layer initially averages its sources uniformly and becomes selective only during training.

Since storing every layer output costs $$O(Ld)$$ memory per token, full AttnRes becomes problematic with pipeline parallelism at scale. Block AttnRes therefore groups the layers into $$N$$ blocks, sums the outputs within each block as usual, and attends only over the block summaries, which reduces memory to $$O(Nd)$$. With $$N = L$$ the method recovers full AttnRes, and with $$N = 1$$ it reduces to a standard residual, while about 8 blocks already recover most of the gains.

In the scaling experiments, Block AttnRes matches the loss of a baseline trained with 1.25× more compute, and its integration into Kimi Linear (48B total and 3B active parameters, 1.4T tokens) improves all evaluated benchmarks. The comparison table also includes mHC, which reaches almost the same loss as AttnRes at every model size, although the two methods are conceptually quite different.

<div data-rs-stage="loop"></div>

### Looping: write into the stream more often

If layers are refinement steps on a shared state, each set of weights can also be applied more than once. Looped, or recurrent-depth, models apply the same block several times, so that every iteration reads the stream and writes a further refinement into it. Depth thereby becomes a quantity that can be chosen at inference time rather than a fixed property of the checkpoint.

Although the idea dates back to [Universal Transformers](https://arxiv.org/abs/1807.03819) (Dehghani et al., 2019), it has only recently been scaled to LLMs:

- [Recurrent Depth](https://arxiv.org/abs/2502.05171) (Geiping et al., 2025) divides the model into a prelude, a recurrent core and a coda. During training, the core is iterated a randomly sampled number of times and receives the input embedding again at every step, so that at test time more iterations can be spent on harder problems, which scales compute without generating additional tokens.
- [Ouro](https://arxiv.org/abs/2510.25741) (Zhu et al., ByteDance, 2025) loops a weight-tied stack, running the 24 layers of Ouro-1.4B four times, and learns an early-exit gate that allows easy tokens to stop sooner. The 1.4B and 2.6B models reportedly match non-looped models of up to 12B parameters on a wide range of benchmarks. The accompanying analysis is consistent with the enricher view, because looping leaves the knowledge capacity unchanged at about 2 bits per parameter, whereas it substantially improves the model's ability to *manipulate* the knowledge it stores.

Looping is therefore more natural in the residual-stream picture than in the call-chain picture. Whereas feeding a function its own output is an unusual operation, applying a further edit to a shared state is not, so that looping effectively allows the model to consider an input for longer.

<div data-rs-stage="backbone"></div>

<p style="color:gray;padding-top:50px"><i class="fa fa-circle" style="color:orange"></i> Chapter 5</p>
## The backbone

In summary, an LLM can be described as follows. Each token has a stream, a single vector that begins as an embedding and ends as a prediction. The layers read from this stream, compute an update and add it back, and while attention layers can read the streams of other tokens, MLPs read only their own. No layer erases what another layer has written.

From this perspective, the results from the beginning of the post are expected. Removing a middle layer removes a few entries from a long record to which many other layers have contributed, the order of these entries matters less than the pipeline view suggests, and reading the record halfway through already indicates where it is heading.

The four directions from Chapter 4 fit into the same picture:

| | What it changes about the stream | Main idea |
|---|---|---|
| Hyper-Connections | width | $$n$$ lanes with learned mixing |
| mHC | width, kept stable | mixing restricted to doubly stochastic matrices |
| AttnRes | how layers read | softmax attention over all previous layer outputs |
| Looping | how often layers write | reuse the same weights for more refinement steps |

Although the transformer receives most of the credit for modern LLMs, and attention most of the credit within the transformer, the component that holds the architecture together is the `x + f(x)` from a [2015 image classification paper](https://arxiv.org/abs/1512.03385). Because of it, a hundred layers can be stacked, a dozen removed, a few swapped, the state read halfway through, or the whole network looped, and recent work has finally begun to give it attention of its own.

<div data-rs-stage-end></div>

<br>

#### <i class="fa fa-book" style="color:orange"></i> References

- He et al. (2015). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385).
- Veit, Wilber & Belongie (2016). [Residual Networks Behave Like Ensembles of Relatively Shallow Networks](https://arxiv.org/abs/1605.06431).
- Dehghani et al. (2019). [Universal Transformers](https://arxiv.org/abs/1807.03819).
- nostalgebraist (2020). [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).
- Elhage et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html).
- Belrose et al. (2023). [Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112).
- Gromov et al. (2024). [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887).
- Men et al. (2024). [ShortGPT: Layers in Large Language Models are More Redundant Than You Expect](https://arxiv.org/abs/2403.03853).
- Lad, Gurnee & Tegmark (2024). [The Remarkable Robustness of LLMs: Stages of Inference?](https://arxiv.org/abs/2406.19384).
- Zhu et al. (2025). [Hyper-Connections](https://arxiv.org/abs/2409.19606). ICLR 2025.
- Geiping et al. (2025). [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171).
- Zhu et al. (2025). [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) (Ouro).
- DeepSeek-AI (2025). [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880).
- Kimi Team (2026). [Attention Residuals](https://arxiv.org/abs/2603.15031).

<script src="{{ '/assets/js/residual-stream.js' | relative_url }}" defer></script>
