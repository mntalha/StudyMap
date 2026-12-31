Every token asks (Q) and answers (K, V). Q·Kᵀ/√d says who looks at whom; softmax makes it weights; the output mixes the V’s. Each head does this on its own slice.

- **Here:** 4 heads · width 96 · masked · (B, 18, 96) → (B, 18, 96)
- **Between:** Positions → *Decoder self-attention* → Cross-attention to the image
- **Code:** `w = softmax(Q @ K.T / √d_head); y = w @ V`
- **Watch:** Head size = width ÷ heads. Masked (causal): a token can’t see the ones after it.
