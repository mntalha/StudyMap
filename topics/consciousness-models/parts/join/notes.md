Joins tensors one after the other along one axis.

- **Here:** (B, 16) + (B, 64) → (B, 80)
- **Between:** Global workspace, Carrier (a GRU in the paper) → *Join* → Action (7 moves), Self-model
- **Code:** `y = torch.cat([a, b], dim)`
- **Watch:** The other axes must match.
