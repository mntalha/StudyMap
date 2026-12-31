Every token asks (Q) and answers (K, V). Q·Kᵀ/√d says who looks at whom; softmax makes it weights; the output mixes the V’s. Each head does this on its own slice.

- **Here:** 12 heads · width 768 · masked · (B, 5, 768) → (B, 5, 768)
- **Between:** LayerNorm → *Masked attention* → Add
- **Code:** `w = softmax(Q @ K.T / √d_head); y = w @ V`
- **Watch:** Head size = width ÷ heads. Masked (causal): a token can’t see the ones after it.
