**Does safety survive tampering?**

Open-weight LLMs and VLMs refuse harmful requests, but fine-tuning the weights can undo it. The question: does **image-path** safety (more spread out) last longer than **text-path** safety, or fall with it?

- **Measure** refusal for text and image requests, before and after tampering.
- **Compare** Qwen2.5-VL (shared backbone) with Phi-4 multimodal (adapters).
- **Explain** with the geometry of the safety subspace.
- **Defend**: make that subspace harder to remove, without losing usefulness.