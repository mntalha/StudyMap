Your own code block.

- **Here:** (B, 128) → (B, 128)
- **Between:** Linear 128 → *SiLU 3* → Action (14 joints)
- **Code:** `out = x * torch.sigmoid(x)`
