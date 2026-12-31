Two Linear layers with GELU between, on each token alone: wider, then back.

- **Here:** 128 → 512 → 128 · (B, 10, 128) → (B, 10, 128)
- **Between:** Cross-attention to the image → *Feed-forward* → Next-token scores
- **Code:** `y = W2 · gelu(W1 · x)`
- **Watch:** Most of a transformer’s weights are here.
