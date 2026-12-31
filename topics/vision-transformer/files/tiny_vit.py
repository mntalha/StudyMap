"""A small, inspectable Vision Transformer (ViT) that does three jobs on tiny pictures of shapes.

An 8×8 image is cut into 2×2 patches. Each patch becomes one row of a table, exactly like a word in a GPT-style
model, and three extra rows are put in front:

- [CLS] answers "what kind of shape is in this image?"                     (classification, as in ViT)
- [DET1], [DET2] each look for one object and report its class and box     (detection, as in YOLOS and DETR)
- every patch row reports the class of its own 4 pixels                     (segmentation, as in SETR and Segmenter)

The encoder blocks are the same as in a GPT-style transformer, without the mask: every row may look at every other
row, because the whole image is there from the start. `forward(image)` keeps every intermediate table.

Training: `loss` scores one forward pass against the right answers (with Hungarian matching for the boxes),
`backward` computes the gradient of every weight by backpropagation, and `train` repeats
forward → loss → backward → update with Adam. Inference: `forward`, then `predict`.
"""

from dataclasses import dataclass
from itertools import permutations

import numpy as np


IMAGE_SIZE = 8                                  # pixels per side
PATCH_SIZE = 2                                  # pixels per patch side
GRID = IMAGE_SIZE // PATCH_SIZE                 # 4 patches per side
N_PATCHES = GRID * GRID                         # 16 patches
PATCH_PIXELS = PATCH_SIZE * PATCH_SIZE          # 4 numbers per patch
N_DET = 2                                       # detection rows: at most 2 objects per image
CLASSES = ("square", "plus", "bar")
SEG_CLASSES = ("background", *CLASSES)          # every pixel is background or part of a shape
DET_CLASSES = (*CLASSES, "no object")           # a [DET] row may also say: I found nothing
NO_OBJECT = len(CLASSES)
FIRST_PATCH = 1 + N_DET                         # the row of patch 0 in the token table
TOKENS = ("CLS", *(f"DET{i + 1}" for i in range(N_DET)), *(f"p{i}" for i in range(N_PATCHES)))
BOX_WEIGHT = 5.0                                # a box error counts 5×, as in DETR

SHAPES = {
    "square": (np.ones((3, 3)), np.ones((4, 4))),
    "plus": (np.array([[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]),),
    "bar": (np.ones((2, 4)), np.ones((4, 2))),
}


# The data: pictures of shapes, with the right answer for every task


@dataclass
class Example:
    """One image and its answers. Boxes are (center x, center y, width, height), as fractions of the image."""

    image: np.ndarray          # (8, 8): 1 where a shape is, 0 elsewhere
    label: int                 # classification: which kind of shape the image shows
    mask: np.ndarray           # segmentation: (8, 8) class of every pixel, 0 = background
    boxes: np.ndarray          # detection: (objects, 4)
    box_labels: np.ndarray     # detection: (objects,) the class of each box


def make_example(rng: np.random.Generator, label: int | None = None, n_objects: int | None = None) -> Example:
    """A random image with 1 or 2 shapes of one kind, placed so that they don't touch."""
    label = int(rng.integers(len(CLASSES))) if label is None else label
    n_objects = int(rng.integers(1, N_DET + 1)) if n_objects is None else n_objects
    if not 0 <= label < len(CLASSES) or not 1 <= n_objects <= N_DET:
        raise ValueError(f"Choose a label below {len(CLASSES)} and 1 to {N_DET} objects.")
    while True:
        image = np.zeros((IMAGE_SIZE, IMAGE_SIZE))
        near = np.zeros((IMAGE_SIZE + 2, IMAGE_SIZE + 2), dtype=bool)   # every shape, grown by 1 pixel
        boxes = []
        for _ in range(n_objects):
            options = SHAPES[CLASSES[label]]
            shape = options[int(rng.integers(len(options)))]
            h, w = shape.shape
            y, x = int(rng.integers(IMAGE_SIZE - h + 1)), int(rng.integers(IMAGE_SIZE - w + 1))
            if near[y + 1:y + 1 + h, x + 1:x + 1 + w].any():
                break
            image[y:y + h, x:x + w] = shape
            near[y:y + h + 2, x:x + w + 2] = True
            boxes.append([(x + w / 2) / IMAGE_SIZE, (y + h / 2) / IMAGE_SIZE, w / IMAGE_SIZE, h / IMAGE_SIZE])
        if len(boxes) == n_objects:
            mask = np.where(image > 0, label + 1, 0)
            return Example(image, label, mask, np.array(boxes), np.full(n_objects, label))


def make_dataset(n: int, seed: int = 0) -> list[Example]:
    """n random examples; the classes take turns, so each one appears equally often."""
    rng = np.random.default_rng(seed)
    return [make_example(rng, label=i % len(CLASSES)) for i in range(n)]


def datasets() -> tuple[list[Example], list[Example]]:
    """The fixed split used everywhere: 2,000 training images and 300 test images the model never trains on."""
    return make_dataset(2000, seed=1), make_dataset(300, seed=2)


# Building blocks


def softmax(x: np.ndarray) -> np.ndarray:
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def layer_norm(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)


def patchify(image: np.ndarray) -> np.ndarray:
    """(8, 8, ...) → (16, 4, ...): one row per 2×2 patch, left to right, then top to bottom."""
    extra = image.shape[2:]
    patches = image.reshape(GRID, PATCH_SIZE, GRID, PATCH_SIZE, *extra).swapaxes(1, 2)
    return patches.reshape(N_PATCHES, PATCH_PIXELS, *extra)


def unpatchify(rows: np.ndarray) -> np.ndarray:
    """The reverse of patchify: (16, 4, ...) → (8, 8, ...)."""
    extra = rows.shape[2:]
    grid = rows.reshape(GRID, GRID, PATCH_SIZE, PATCH_SIZE, *extra).swapaxes(1, 2)
    return grid.reshape(IMAGE_SIZE, IMAGE_SIZE, *extra)


@dataclass
class HeadTrace:
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    scores: np.ndarray
    weights: np.ndarray
    context: np.ndarray


def attention_head(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> HeadTrace:
    """Scaled dot-product attention with no mask: every row may look at every row."""
    scores = (q @ k.T) / np.sqrt(q.shape[-1])
    weights = softmax(scores)
    return HeadTrace(q, k, v, scores, weights, weights @ v)


@dataclass
class AttentionTrace:
    heads: list[HeadTrace]
    joined: np.ndarray
    output: np.ndarray


class MultiHeadAttention:
    def __init__(self, width: int, n_heads: int, rng: np.random.Generator) -> None:
        if width < 1 or n_heads < 1 or width % n_heads:
            raise ValueError("Choose a positive width divisible by the number of heads.")
        shape = (n_heads, width, width // n_heads)
        scale = 1 / np.sqrt(width)
        self.w_q = rng.normal(0, scale, shape)
        self.w_k = rng.normal(0, scale, shape)
        self.w_v = rng.normal(0, scale, shape)
        self.w_o = rng.normal(0, scale, (width, width))

    def forward(self, x: np.ndarray) -> AttentionTrace:
        heads = [attention_head(x @ self.w_q[h], x @ self.w_k[h], x @ self.w_v[h]) for h in range(len(self.w_q))]
        joined = np.concatenate([head.context for head in heads], axis=-1)
        return AttentionTrace(heads, joined, joined @ self.w_o)


@dataclass
class BlockTrace:
    normalized: np.ndarray
    attention: AttentionTrace
    after_attention: np.ndarray
    ff_input: np.ndarray
    ff_hidden: np.ndarray
    ff_output: np.ndarray
    output: np.ndarray


class EncoderBlock:
    """normalize → attention → add back, then normalize → feed-forward → add back."""

    def __init__(self, width: int, n_heads: int, ff_width: int, rng: np.random.Generator) -> None:
        self.attention = MultiHeadAttention(width, n_heads, rng)
        self.w_in = rng.normal(0, 1 / np.sqrt(width), (width, ff_width))
        self.w_out = rng.normal(0, 1 / np.sqrt(ff_width), (ff_width, width))

    def forward(self, x: np.ndarray) -> BlockTrace:
        normalized = layer_norm(x)
        attention = self.attention.forward(normalized)
        after_attention = x + attention.output
        ff_input = layer_norm(after_attention)
        ff_hidden = np.maximum(0, ff_input @ self.w_in)
        ff_output = ff_hidden @ self.w_out
        output = after_attention + ff_output
        return BlockTrace(normalized, attention, after_attention, ff_input, ff_hidden, ff_output, output)


# The model


@dataclass
class ForwardTrace:
    """Every intermediate table of one forward pass; the shapes are for the default model (width 12)."""

    image: np.ndarray               # (8, 8)
    patches: np.ndarray             # (16, 4): one row per patch
    patch_vectors: np.ndarray       # (16, 12) = patches · W_patch
    tokens: np.ndarray              # (19, 12): [CLS], [DET1], [DET2], then the 16 patch vectors
    position_vectors: np.ndarray    # (19, 12)
    embeddings: np.ndarray          # (19, 12) = tokens + positions
    blocks: list[BlockTrace]
    hidden: np.ndarray              # (19, 12): the final rows, normalized
    class_logits: np.ndarray        # (3,)    from the [CLS] row
    class_probabilities: np.ndarray
    det_logits: np.ndarray          # (2, 4)  from the [DET] rows: 3 classes + no object
    det_probabilities: np.ndarray
    box_hidden: np.ndarray          # (2, 24) the box head's hidden layer, after ReLU
    box_logits: np.ndarray          # (2, 4)  before the sigmoid
    boxes: np.ndarray               # (2, 4)  center x, center y, width, height, from 0 to 1
    seg_logits: np.ndarray          # (8, 8, 4) from the patch rows: 4 pixels × 4 classes each
    seg_probabilities: np.ndarray


class TinyViT:
    """A pre-norm ViT encoder with three output heads; forward keeps intermediates for inspection."""

    def __init__(self, *, width: int = 12, n_heads: int = 2, ff_width: int = 24, n_layers: int = 2,
                 seed: int = 0) -> None:
        if min(width, n_heads, ff_width, n_layers) < 1:
            raise ValueError("All model dimensions must be positive.")
        rng = np.random.default_rng(seed)
        self.w_patch = rng.normal(0, 1 / np.sqrt(PATCH_PIXELS), (PATCH_PIXELS, width))
        self.cls_token = rng.normal(0, 0.5, width)
        self.det_tokens = rng.normal(0, 0.5, (N_DET, width))
        self.position_embeddings = rng.normal(0, 0.2, (len(TOKENS), width))
        self.blocks = [EncoderBlock(width, n_heads, ff_width, rng) for _ in range(n_layers)]
        scale = 1 / np.sqrt(width)
        self.w_class = rng.normal(0, scale, (width, len(CLASSES)))
        self.w_det_class = rng.normal(0, scale, (width, len(DET_CLASSES)))
        self.w_box_in = rng.normal(0, scale, (width, ff_width))       # the box head is a small MLP, as in DETR
        self.w_box_out = rng.normal(0, 1 / np.sqrt(ff_width), (ff_width, 4))
        self.w_seg = rng.normal(0, scale, (width, PATCH_PIXELS * len(SEG_CLASSES)))

    def parameters(self) -> dict[str, np.ndarray]:
        """Every learned table, by name. Training updates these arrays in place."""
        params = {"w_patch": self.w_patch, "cls_token": self.cls_token, "det_tokens": self.det_tokens,
                  "position_embeddings": self.position_embeddings}
        for b, block in enumerate(self.blocks, start=1):
            attention = block.attention
            params |= {f"block{b}.w_q": attention.w_q, f"block{b}.w_k": attention.w_k,
                       f"block{b}.w_v": attention.w_v, f"block{b}.w_o": attention.w_o,
                       f"block{b}.w_in": block.w_in, f"block{b}.w_out": block.w_out}
        return params | {"w_class": self.w_class, "w_det_class": self.w_det_class, "w_box_in": self.w_box_in,
                         "w_box_out": self.w_box_out, "w_seg": self.w_seg}

    def forward(self, image: np.ndarray) -> ForwardTrace:
        image = np.asarray(image, dtype=float)
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Supply one {IMAGE_SIZE}×{IMAGE_SIZE} grayscale image.")
        patches = patchify(image)
        patch_vectors = patches @ self.w_patch
        tokens = np.vstack([self.cls_token, self.det_tokens, patch_vectors])
        embeddings = tokens + self.position_embeddings
        x = embeddings
        blocks = []
        for block in self.blocks:
            result = block.forward(x)
            blocks.append(result)
            x = result.output
        hidden = layer_norm(x)
        class_logits = hidden[0] @ self.w_class
        det_rows = hidden[1:FIRST_PATCH]
        det_logits = det_rows @ self.w_det_class
        box_hidden = np.maximum(0, det_rows @ self.w_box_in)
        box_logits = box_hidden @ self.w_box_out
        per_patch = (hidden[FIRST_PATCH:] @ self.w_seg).reshape(N_PATCHES, PATCH_PIXELS, len(SEG_CLASSES))
        seg_logits = unpatchify(per_patch)
        return ForwardTrace(image, patches, patch_vectors, tokens, self.position_embeddings.copy(), embeddings,
                            blocks, hidden, class_logits, softmax(class_logits), det_logits, softmax(det_logits),
                            box_hidden, box_logits, sigmoid(box_logits), seg_logits, softmax(seg_logits))


# Training: how wrong is one forward pass, and which way should every weight move?


def match(trace: ForwardTrace, example: Example) -> list[tuple[int, int]]:
    """Hungarian matching, by trying every assignment: (detection row, object) pairs with the lowest cost.

    Cost of a pair: −(the row's probability for the object's class) + 5 × (the L1 distance between the boxes).
    """
    best: list[tuple[int, int]] = []
    best_cost = np.inf
    for rows in permutations(range(N_DET), len(example.box_labels)):
        cost = sum(-trace.det_probabilities[r, example.box_labels[j]]
                   + BOX_WEIGHT * np.abs(trace.boxes[r] - example.boxes[j]).sum() for j, r in enumerate(rows))
        if cost < best_cost:
            best, best_cost = list(zip(rows, range(len(rows)))), cost
    return best


@dataclass
class LossTrace:
    """The three losses of one example, and the gradient where each head's output begins."""

    classification: float
    segmentation: float
    detection_class: float
    detection_box: float
    matches: list[tuple[int, int]]      # (detection row, object)
    det_targets: np.ndarray             # (2,): the class each [DET] row should say
    d_class_logits: np.ndarray          # (3,)
    d_det_logits: np.ndarray            # (2, 4)
    d_box_logits: np.ndarray            # (2, 4)
    d_seg_logits: np.ndarray            # (8, 8, 4)

    @property
    def total(self) -> float:
        return self.classification + self.segmentation + self.detection_class + self.detection_box


def loss(trace: ForwardTrace, example: Example) -> LossTrace:
    """Cross-entropy for the class, for every pixel and for every [DET] row; L1 for the matched boxes."""
    p = trace.class_probabilities
    classification = float(-np.log(p[example.label]))
    d_class = p.copy()
    d_class[example.label] -= 1                                  # softmax + cross-entropy: guess − answer

    pixels = trace.seg_probabilities
    rows, cols = np.indices(example.mask.shape)
    segmentation = float(-np.log(pixels[rows, cols, example.mask]).mean())
    d_seg = pixels.copy()
    d_seg[rows, cols, example.mask] -= 1
    d_seg /= example.mask.size                                   # the average over 64 pixels

    matches = match(trace, example)
    targets = np.full(N_DET, NO_OBJECT)
    for r, j in matches:
        targets[r] = example.box_labels[j]
    q = trace.det_probabilities
    detection_class = float(-np.log(q[np.arange(N_DET), targets]).mean())
    d_det = q.copy()
    d_det[np.arange(N_DET), targets] -= 1
    d_det /= N_DET

    n_objects = len(matches)
    detection_box = 0.0
    d_boxes = np.zeros_like(trace.boxes)
    for r, j in matches:
        error = trace.boxes[r] - example.boxes[j]
        detection_box += BOX_WEIGHT * float(np.abs(error).sum()) / n_objects
        d_boxes[r] = BOX_WEIGHT * np.sign(error) / n_objects
    d_box_logits = d_boxes * trace.boxes * (1 - trace.boxes)    # back through the sigmoid
    return LossTrace(classification, segmentation, detection_class, detection_box, matches, targets,
                     d_class, d_det, d_box_logits, d_seg)


def layer_norm_backward(x: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """The gradient at the input of layer_norm(x), given the gradient at its output; row by row."""
    sigma = np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
    x_hat = (x - x.mean(axis=-1, keepdims=True)) / sigma
    return (grad - grad.mean(axis=-1, keepdims=True) - x_hat * (grad * x_hat).mean(axis=-1, keepdims=True)) / sigma


@dataclass
class BackwardTrace:
    """Gradients of the total loss: at the final rows (where the three heads meet), between the blocks, at the
    embeddings and for every weight."""

    hidden: np.ndarray
    block_outputs: list[np.ndarray]
    embeddings: np.ndarray
    weights: dict[str, np.ndarray]


def backward(model: TinyViT, trace: ForwardTrace, losses: LossTrace) -> BackwardTrace:
    """Backpropagation: walk the forward pass in reverse and apply the chain rule at every step."""
    grads = {name: np.zeros_like(w) for name, w in model.parameters().items()}
    hidden = trace.hidden
    d_hidden = np.zeros_like(hidden)
    # The three heads, each on its own rows of the final table
    grads["w_class"] = np.outer(hidden[0], losses.d_class_logits)
    d_hidden[0] = model.w_class @ losses.d_class_logits
    det_rows = hidden[1:FIRST_PATCH]
    grads["w_det_class"] = det_rows.T @ losses.d_det_logits
    grads["w_box_out"] = trace.box_hidden.T @ losses.d_box_logits
    d_box_hidden = (losses.d_box_logits @ model.w_box_out.T) * (trace.box_hidden > 0)
    grads["w_box_in"] = det_rows.T @ d_box_hidden
    d_hidden[1:FIRST_PATCH] = losses.d_det_logits @ model.w_det_class.T + d_box_hidden @ model.w_box_in.T
    d_per_patch = patchify(losses.d_seg_logits).reshape(N_PATCHES, -1)
    grads["w_seg"] = hidden[FIRST_PATCH:].T @ d_per_patch
    d_hidden[FIRST_PATCH:] = d_per_patch @ model.w_seg.T
    # The encoder, in reverse
    d_out = layer_norm_backward(trace.blocks[-1].output, d_hidden)
    block_outputs = [d_out] * len(model.blocks)
    for b in reversed(range(len(model.blocks))):
        block, step, name = model.blocks[b], trace.blocks[b], f"block{b + 1}."
        block_outputs[b] = d_out
        block_input = trace.embeddings if b == 0 else trace.blocks[b - 1].output
        # Second half, in reverse: output = after_attention + ReLU(LN(after_attention) · W_in) · W_out
        grads[name + "w_out"] = step.ff_hidden.T @ d_out
        d_pre = (d_out @ block.w_out.T) * (step.ff_hidden > 0)
        grads[name + "w_in"] = step.ff_input.T @ d_pre
        d_after = d_out + layer_norm_backward(step.after_attention, d_pre @ block.w_in.T)
        # First half, in reverse: after_attention = x + concat(heads of LN(x)) · W_o
        attention = block.attention
        grads[name + "w_o"] = step.attention.joined.T @ d_after
        d_joined = d_after @ attention.w_o.T
        d_normalized = np.zeros_like(step.normalized)
        size = attention.w_q.shape[2]
        for h, head in enumerate(step.attention.heads):
            d_context = d_joined[:, h * size:(h + 1) * size]
            d_v = head.weights.T @ d_context
            d_weights = d_context @ head.v.T
            d_scores = head.weights * (d_weights - (d_weights * head.weights).sum(axis=-1, keepdims=True))
            d_scores /= np.sqrt(size)
            d_q, d_k = d_scores @ head.k, d_scores.T @ head.q
            grads[name + "w_q"][h] = step.normalized.T @ d_q
            grads[name + "w_k"][h] = step.normalized.T @ d_k
            grads[name + "w_v"][h] = step.normalized.T @ d_v
            d_normalized += d_q @ attention.w_q[h].T + d_k @ attention.w_k[h].T + d_v @ attention.w_v[h].T
        d_out = d_after + layer_norm_backward(block_input, d_normalized)
    # The embeddings: every row goes back to the table it came from
    grads["position_embeddings"] = d_out.copy()
    grads["cls_token"] = d_out[0].copy()
    grads["det_tokens"] = d_out[1:FIRST_PATCH].copy()
    grads["w_patch"] = trace.patches.T @ d_out[FIRST_PATCH:]
    return BackwardTrace(d_hidden, block_outputs, d_out, grads)


LOSS_NAMES = ("classification", "segmentation", "detection_class", "detection_box")


def train(model: TinyViT, examples: list[Example], steps: int = 2500, learning_rate: float = 0.01,
          batch_size: int = 32, seed: int = 0) -> list[dict[str, float]]:
    """Adam on every weight, with a learning rate that shrinks to 0 along a cosine curve. Each step uses a random
    batch of examples; returns the batch's average losses before each step."""
    params = model.parameters()
    first = {name: np.zeros_like(w) for name, w in params.items()}     # Adam's running average of the gradient
    second = {name: np.zeros_like(w) for name, w in params.items()}    # ... and of the squared gradient
    rng = np.random.default_rng(seed)
    history = []
    for t in range(1, steps + 1):
        batch = [examples[i] for i in rng.choice(len(examples), size=min(batch_size, len(examples)), replace=False)]
        total = {name: np.zeros_like(w) for name, w in params.items()}
        record = dict.fromkeys(LOSS_NAMES, 0.0)
        for example in batch:
            trace = model.forward(example.image)
            losses = loss(trace, example)
            for key in LOSS_NAMES:
                record[key] += getattr(losses, key) / len(batch)
            for name, grad in backward(model, trace, losses).weights.items():
                total[name] += grad / len(batch)
        history.append(record | {"total": sum(record.values())})
        rate = learning_rate * 0.5 * (1 + np.cos(np.pi * (t - 1) / steps))    # cosine decay
        for name, w in params.items():
            g = total[name]
            first[name] = 0.9 * first[name] + 0.1 * g
            second[name] = 0.999 * second[name] + 0.001 * g * g
            step = (first[name] / (1 - 0.9 ** t)) / (np.sqrt(second[name] / (1 - 0.999 ** t)) + 1e-8)
            w -= rate * step                                             # one small step downhill
    return history


# Inference: from one forward pass to answers


@dataclass
class Detection:
    row: int                   # which [DET] row found it
    label: int
    probability: float
    box: np.ndarray            # center x, center y, width, height, from 0 to 1


@dataclass
class Prediction:
    label: int
    probability: float
    mask: np.ndarray           # (8, 8): the most likely class of every pixel
    detections: list[Detection]


def predict(trace: ForwardTrace) -> Prediction:
    """The answers: the most likely class, every pixel's most likely class, and every [DET] row that found
    something (its most likely class is not "no object")."""
    label = int(trace.class_probabilities.argmax())
    detections = []
    for r in range(N_DET):
        best = int(trace.det_probabilities[r].argmax())
        if best != NO_OBJECT:
            detections.append(Detection(r, best, float(trace.det_probabilities[r, best]), trace.boxes[r].copy()))
    return Prediction(label, float(trace.class_probabilities[label]), trace.seg_probabilities.argmax(axis=-1),
                      detections)


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two (center x, center y, width, height) boxes."""
    a0, a1 = a[:2] - a[2:] / 2, a[:2] + a[2:] / 2
    b0, b1 = b[:2] - b[2:] / 2, b[:2] + b[2:] / 2
    overlap = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None).prod()
    return float(overlap / (a[2:].prod() + b[2:].prod() - overlap))


def evaluate(model: TinyViT, examples: list[Example]) -> dict[str, float]:
    """Classification accuracy; pixel accuracy and mean IoU over the 4 pixel classes; and the share of objects
    found with the right class and IoU ≥ 0.5 (recall) and of detections that are right (precision)."""
    right_labels = right_pixels = found = n_objects = right_detections = n_detections = 0
    intersection, union = np.zeros(len(SEG_CLASSES)), np.zeros(len(SEG_CLASSES))
    for example in examples:
        prediction = predict(model.forward(example.image))
        right_labels += prediction.label == example.label
        right_pixels += int((prediction.mask == example.mask).sum())
        for c in range(len(SEG_CLASSES)):
            intersection[c] += ((prediction.mask == c) & (example.mask == c)).sum()
            union[c] += ((prediction.mask == c) | (example.mask == c)).sum()
        hits = [[d.label == example.box_labels[j] and box_iou(d.box, example.boxes[j]) >= 0.5
                 for j in range(len(example.boxes))] for d in prediction.detections]
        found += sum(any(row[j] for row in hits) for j in range(len(example.boxes)))
        right_detections += sum(any(row) for row in hits)
        n_objects += len(example.boxes)
        n_detections += len(prediction.detections)
    return {"accuracy": right_labels / len(examples),
            "pixel_accuracy": right_pixels / (len(examples) * IMAGE_SIZE ** 2),
            "mean_iou": float((intersection[union > 0] / union[union > 0]).mean()),
            "recall": found / n_objects, "precision": right_detections / max(n_detections, 1)}
