What its code does, step by step:

1. the scores at each position…; …for the token that really comes next
2. −log(chance of the right next token), averaged

- **Here:** (B, 10, 520) + (B, 10) → scalar
- **Between:** Next-token scores, Map → tokens → *Next-token loss* → end
- **Code:** `loss = F.cross_entropy(guess, answer)`
