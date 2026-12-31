A smooth ReLU: small negatives leak through a little.

- **Here:** (B, 196, 192) → (B, 196, 192)
- **Between:** Projector 1 → *GELU* → Projector 2
- **Code:** `y = x · Φ(x)`
- **Watch:** The default in transformers.
