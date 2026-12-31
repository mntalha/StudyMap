What its code does, step by step:

1. 4 slots of 16 numbers: a small stage
2. slots compete for it
3. written into the slots: (B, 4, 16)
4. broadcast: one summary for all (B, 16)

- **Here:** (B, 64) → (B, 16)
- **Between:** Carrier (a GRU in the paper) → *Global workspace* → Join
- **Code:** `broadcast = workspace.mean(1)`
