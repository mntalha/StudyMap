Adds two equal shapes: the residual (skip) connection.

- **Here:** (B, 5, 768) + (B, 5, 768) → (B, 5, 768)
- **Between:** Masked attention, Tokens in → *Add* → LayerNorm 2, Add 2
- **Code:** `y = a + b`
- **Watch:** Gives the gradient a straight path back.
