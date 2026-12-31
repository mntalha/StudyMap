Adds two equal shapes: the residual (skip) connection.

- **Here:** (B, 5, 768) + (B, 5, 768) → (B, 5, 768)
- **Between:** Feed-forward, Add → *Add 2* → end
- **Code:** `y = a + b`
- **Watch:** Gives the gradient a straight path back.
