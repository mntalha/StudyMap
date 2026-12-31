# What changed in each version

StudyMap's versions are MAJOR.MINOR.PATCH ([semantic versioning](https://semver.org)): MAJOR when the way your topics
are kept changes, MINOR for something new, PATCH for a fix. The version is in `version.py`; each one is a Git tag
(`v1.0.0`) with a release on GitHub. The newest version comes first.

## [Unreleased]

## [1.0.0] - 2026-12-31

The first version: everything StudyMap does today.

### Topics on every computer (new)
- Your topics live in StudyMap's `topics` folder, inside the StudyMap repository on GitHub, so every computer with
  StudyMap has them.
- **Sync** (top right) sends this computer's changes to GitHub and brings in your other computers'. It runs when the
  app opens, every few minutes (sending only, so an open page never changes under you) and when it closes.
- A file changed on two computers keeps this computer's version; the other one is saved in the topics folder's
  `.history`, so nothing is lost. Only the topics folder is ever sent, never unfinished app code.
- A new StudyMap on GitHub comes in only when you choose **Update StudyMap** (the Sync button says **Update
  available** and shows what changed).
- Old versions (`.history`) and removed things (`.trash`) stay on each computer.

### Windows and Mac (new)
- `python install.py` sets StudyMap up on a new computer, or brings it up to date: its Python environment, its
  libraries, PyTorch built for that computer (NVIDIA GPU, Apple GPU, or CPU), Git and GitHub checks, and the icon
  (desktop and Start menu on Windows, Applications on a Mac).
- On a Mac, boards run on the Apple GPU; the app's settings, the reMarkable app's notebooks, the Copilot CLI and
  “Show in Finder” are found where macOS keeps them.

### Clear about what runs and what is connected (new)
- StudyMap is a desktop app: its window shows StudyMap's engine, which runs on this computer only (127.0.0.1).
- **Settings › About StudyMap** checks each connection and says what to do: the engine, your topics, GitHub (Sync),
  PyTorch, the AI and the reMarkable. It also shows this version history.
- “Connection lost” now says what it means (StudyMap was closed or restarted, or the computer slept), and a short
  sleep or a busy moment no longer loses the page.
- Opening StudyMap a second time brings the open window to the front, instead of a second copy that would save over
  the first one's changes.

### Boards
- A big zoomable board for each topic: blocks (layers), connections, notes, images, HTML figures and frames; each
  block is a part with its own notes, files and board inside.
- The Library of ML parts and ready-made models (GPT, ViT, CNN, Transformer and ResNet blocks); a layer added while a
  block is selected comes after it, connected.
- Shapes are checked as you build: green lines fit, red ones (and a flag) don't.
- Blocks show their settings even zoomed out (“×12 layers · 12 heads · width 768 · MLP 3,072”).
- Drag a box on the empty board to select blocks; Ctrl+click (⌘+click on a Mac) adds one; the right mouse button,
  Space or the hand tool move the board.
- Topics are numbered; drag a topic card to change the order and the numbers follow.

### Running models on real samples
- **Run** sends a sentence or a photo through every block's PyTorch code, on the GPU, in a worker process; each
  block shows what really came out. **Run Selected** runs only the selected blocks (and what feeds them).
- Trained weights when the board is GPT-2 or ViT-Base (real predictions), else small random weights that stay the
  same every run, so runs can be compared (**Compare**: how much each block changed).
- Boards with a loss go backward: the gradient of every block, line and weight. Positions without an answer (like
  image tokens in a vision-language model) are labeled −100 and left out of the loss.
- Object detection blocks (object queries, Hungarian matching, detection loss), text, tokenizer, causal attention,
  and Custom layers with your own code and any number of inputs.
- A data check before every run, like a production pipeline: wrong data is stopped (Run Anyway to see what it does),
  unusual data is flagged.
- Python environments of your own, with the libraries you add; Anaconda environments work too.

### Seeing inside
- Tap a block: the sample, what came out, and its code a step at a time with the real value after each step; edit
  and run it right there.
- A block's own page: its board first; “Pass the sample through this layer” and “Its code, step by step” open and
  close under it.
- **Step by Step**: the model as drawings (A the whole model, B inside a block, C attention head by head, D the
  feed-forward), walked with Back and Next, with your notes on each step.
- **Code**: a block's code full size, with the value after every line, and two runs side by side.

### Notes, handwriting and AI
- Notes are notes on the board (Markdown and math); a block's notes are written in its panel.
- reMarkable: pages from the reMarkable app, live from the tablet (Developer Mode) or through Screen Share; keep
  notebooks in a part; **Make Digital** turns a handwritten page into notes.
- **Ask AI** (GitHub Copilot) explains and changes boards and figures; point at a part of a figure to change it.

### Quality and security
- CI on GitHub (every change, on Windows, macOS and Linux): install as on a new computer, lint, the data gates,
  every test, and the app must start and show a topic. Topics sent by Sync get their own quick check.
- Security: a code scan (bandit), known vulnerabilities in the libraries (pip-audit), GitHub's CodeQL analysis every
  week, and Dependabot for safer library versions. The trained weights and the sample photo are pinned to exact
  versions on Hugging Face. Drawings from the AI can't define XML entities.
- From a security review, before sharing topics between computers:
  - A block's own code that came from another computer runs only after you read and trust it once on each computer
    (**Review Code**, then **Trust and Run**); code written here is trusted at once.
  - StudyMap answers only as this computer (127.0.0.1, localhost, or your Tailscale name), so a web page elsewhere
    can't reach it (DNS rebinding).
  - Files are served in a sandbox unless they are pictures or PDFs, and unknown kinds are downloaded, not opened.
  - reMarkable page lists that came with topics are checked, so they can't put a script into the page or name files
    outside the part.
- Known and accepted, until fixes exist: Pillow's ImageMath divide issue (GHSA-rr9w-vmjp-9cg9; StudyMap doesn't use
  ImageMath) and two setuptools issues (PYSEC-2026-3447, GHSA-xmj3-9gf7-h52w; fixed only in versions PyTorch can't
  use yet, and StudyMap doesn't use setuptools while running).

[Unreleased]: https://github.com/mntalha/StudyMap/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/mntalha/StudyMap/releases/tag/v1.0.0
