**Phi-4-reasoning-vision-15B** (Microsoft, March 2026: the newest Phi; no Phi-5 yet). A small VLM that reads screens, documents and charts, and thinks longer only when needed.

- **Vision**: SigLIP-2, 27 blocks, width 1,152, 16×16 patches, **up to 3,600 patches** (dynamic resolution keeps small text readable).
- **Projector**: Linear 1,152 → 5,120, GELU, Linear 5,120 → 5,120 (**mid-fusion**).
- **Language model**: Phi-4, 40 blocks, 40 heads with 10 key-value heads, FFN 17,920; vocabulary 100,352; context 16,384.
- Image tokens look at each other in both directions; text stays causal.

**Training** (one epoch each): projector only (1.4B tokens) → everything (188.5B tokens) → long context, many images and safety (12B tokens).

Sources: [paper](https://arxiv.org/abs/2603.03975) · [model card](https://huggingface.co/microsoft/Phi-4-reasoning-vision-15B)