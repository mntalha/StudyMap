What its code does, step by step:

1. widen: each token → 256 neurons
2. each neuron's own mix of 3 kinds: excite (GELU), gate (Sigmoid), relay
3. narrow back, add the input (residual)

- **Here:** (B, T, 384) → (B, T, 384)
- **Between:** Decoder blocks → *Neuronal diversity FFN* → LayerNorm
- **Code:** `out = x + act @ W2`
