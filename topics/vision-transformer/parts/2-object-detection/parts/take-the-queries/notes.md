Keeps only the last tokens (e.g. the object queries).

- **Here:** last 3 · (B, 199, 64) → (B, 3, 64)
- **Between:** Transformer block → *Take the queries* → Class head, Box head
- **Code:** `y = x[:, -count:]`
