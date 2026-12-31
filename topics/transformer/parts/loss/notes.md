**Loss and backprop**

- The answers are the same sentence **shifted by one**: after “The” comes “ cat”.
- Cross-entropy = −log(chance of the right token), averaged over the positions.
- The last token has no answer: its label is **−100**, left out.
- **Backprop** sends ∂loss back: every value and weight gets its gradient (see **Backward** above the board, and Step by Step).