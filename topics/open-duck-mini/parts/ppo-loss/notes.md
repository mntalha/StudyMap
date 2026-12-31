What its code does, step by step:

1. what the robot tried
2. how likely it was before…; …and with the policy now
3. it went better than expected (from the rewards)
4. PPO: more of it, clipped

- **Here:** (B, 14) → scalar
- **Between:** Action (14 joints) → *PPO loss* → end
- **Code:** `loss = -torch.min(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()`
