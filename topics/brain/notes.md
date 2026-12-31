**BRAIN — Bio-inspired Reconfigurable Adaptive Intelligence Network** (my model, [mntalha/BRAIN](https://github.com/mntalha/BRAIN)). A decoder-only transformer that changes its own structure while it learns, like a developing brain.

- **Neuronal diversity**: each FFN neuron learns its own mix of **GELU** (excite), **Sigmoid** (gate) and **Identity** (relay). Early layers become GELU-heavy; later layers gate and relay.
- **Grows**: wider when neurons are busy (>80%), new FFN neurons where a layer is saturated, a new layer when the loss plateaus (near-zero init, so nothing is forgotten).
- **Prunes** dormant connections (keeping at least 30%).
- **v10**: d=384, 6 heads, 4 layers, **3 sweeps** (forward → feedback from the block above → forward), per-sweep neuromodulators, 4 dendritic compartments; ~24.6M parameters.
- Results: competitive perplexity with **23% fewer parameters** (WikiText-2); v8: **38.6 PPL** at 24.2M on WikiText-103.