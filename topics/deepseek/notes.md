**DeepSeek V4.1** (newest release: V4.1-Flash-1214, Dec 2026). A small version you can run; the real sizes are below.

- **Width 5,120**, vocabulary 129,280; 64 attention heads sharing **1 key-value head**.
- **Mixture of experts**: 384 routed experts + 1 shared; each token uses **6**. 552B parameters, only **8–16B active** per token.
- 20 encoder + 20 decoder causal blocks; **CSA2** shares cached attention between layers; context up to **1M tokens**.
- It also sees images: a 32-block vision encoder → MLP projector → interleaved with the text.

**Training**: 45T text-and-image tokens (64K → 1M context) → SFT → RL → on-policy distillation.

Sources: [paper](https://arxiv.org/abs/2609.19969) · [model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [changelog](https://api-docs.deepseek.com/updates/)