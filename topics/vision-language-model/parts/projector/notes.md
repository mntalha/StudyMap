**Projector**

Maps image vectors into the language model’s space. In *edge-vlm-robot*: Linear 256 → 192, GELU, Linear 192 → 192, after a **pixel shuffle** joins 2×2 neighbours (64 tokens → 16). In *How AI Models Work* (chapter 6), it is trained first while the vision encoder and the LLM stay frozen.