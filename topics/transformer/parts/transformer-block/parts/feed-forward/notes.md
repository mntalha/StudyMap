Two Linear layers with GELU between, on each token alone: wider, then back.

- **Here:** 768 → 3,072 → 768 · (B, 5, 768) → (B, 5, 768)
- **Between:** LayerNorm 2 → *Feed-forward* → Add 2
- **Code:** `y = W2 · gelu(W1 · x)`
- **Watch:** Most of a transformer’s weights are here.
