What its code does, step by step:

1. the expert's action chunk: 16 moves (dx, dy)
2. noise, and a time τ between 0 and 1
3. a point on the way from noise to the actions
4. the action head (random here); sees the scene, x_τ and τ; and says which way to move x_τ
5. flow matching: point from noise to the actions

- **Here:** (B, 128) → scalar
- **Between:** Summary → *Flow-matching loss* → end
- **Code:** `loss = ((velocity - (a - eps)) ** 2).mean()`
