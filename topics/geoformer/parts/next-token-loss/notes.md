What its code does, step by step:

1. the scores at each position…; …for the token that really comes next
2. −log(chance of the right next token), averaged

- **Here:** (B, 18, 230) + (B, 18) → scalar
- **Between:** Next-token scores, Outlines → tokens → *Next-token loss* → end
- **Code:** `loss = F.cross_entropy(guess, answer)`
