Two Linear layers with GELU between, on each token alone: wider, then back.

- **Here:** 96 → 384 → 96 · (B, 18, 96) → (B, 18, 96)
- **Between:** Cross-attention to the image → *Feed-forward* → Next-token scores
- **Code:** `y = W2 · gelu(W1 · x)`
- **Watch:** Most of a transformer’s weights are here.
