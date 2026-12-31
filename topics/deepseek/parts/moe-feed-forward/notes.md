What its code does, step by step:

1. the router scores every expert for every token: (B, T, 8)
2. each token keeps its 2 best experts
3. each token goes to its experts; their answers are weighed

- **Here:** (B, T, 256) → (B, T, 256)
- **Between:** Attention blocks → *MoE feed-forward* → RMSNorm
- **Code:** `out = out + top[..., slot:slot + 1] * torch.einsum('bth,bthd->btd', h, W2[e])`
