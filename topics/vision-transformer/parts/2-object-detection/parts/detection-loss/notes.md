Matches each object to one query (Hungarian matching), then adds class and box losses.

- **Here:** (B, 3, 3) + (B, 3, 4) → scalar
- **Between:** Class head, Sigmoid → *Detection loss* → end
- **Code:** `rows, cols = linear_sum_assignment(cost); loss = ce + L1(box) + GIoU`
- **Watch:** Unmatched queries learn “no object”.
