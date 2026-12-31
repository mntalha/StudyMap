# StudyMap

A study board for each topic. Put the parts of a model on a big canvas, connect them, and keep your notes,
photos, PDFs, HTML figures and reMarkable pages right next to them. An AI assistant can explain, add layers, fix shapes,
make figures and turn your handwriting into clean notes.

![The board of a Transformer topic: blocks with their shapes, green lines where the shapes fit, a figure and notes, and the selected Transformer block's settings, shapes and notes on the right](docs/screenshot.png)

```
Topic: Transformer                                          (the whole window)
 ┌ Board ─────────────────────────────────────────────────┐ ┌ reMarkable ── ● Live ┐
 │ [ ▶ Run ] [ Step by Step ]  loss 4.68  Forward|Backward │ │ ┌──────────────────┐ │
 │ [Text] → [Tokenizer] → [Embedding] → [Block ×12] → …   │ │ │ the page you are │ │
 │  green line = the shapes fit   red line + ⚑ = wrong     │ │ │ writing on       │ │
 │ [Notes] [photo of my notes] [my HTML figure] [$QK^T$]   │ │ └──────────────────┘ │
 └─────────────────────────────────────────────────────────┘ │ [✨ Make Digital]     │
 ┌ Photos & Files ── everything you added ────────────────┐ │ kept here: ▢ ▢ ▢ ▢   │
 └─────────────────────────────────────────────────────────┘ └──────────────────────┘
                                                                (stays in view as you scroll)
 Tap a block    → it lifts, and its notes show on the right
 Double-click   → open the block: its own notes, files and board (as deep as you like)
 Ask AI         → "add dropout after the attention", "make a figure of this block"
```

## Start

StudyMap is a desktop app for Windows and Mac. It opens in its own window, with its own icon; the window shows
StudyMap's engine, which runs on your computer only (see [What runs](#what-runs-and-when-it-says-connection-lost)).
Your topics come along: they are in the `topics` folder, and Sync keeps them the same on every computer.

You need [Python 3.12](https://www.python.org/downloads/) and Git (Windows: `winget install Git.Git`; Mac:
`xcode-select --install`). Then, in a terminal:

```
git clone https://github.com/mntalha/StudyMap.git
cd StudyMap
python install.py          (on a Mac: python3 install.py)
```

`install.py` makes StudyMap's own Python environment (`.venv`) with everything it needs, adds PyTorch built for this
computer (an NVIDIA GPU, a Mac's GPU, or the CPU), checks Git and your GitHub sign-in, and adds the **StudyMap** icon:
on the desktop and in the Start menu (Windows), in Applications (Mac). From then on, click the icon. Closing the window
closes the app.

For Sync, sign in to GitHub once: install [GitHub CLI](https://cli.github.com) (`winget install GitHub.cli` or
`brew install gh`), run `gh auth login`, then `install.py` again. The AI also needs a GitHub Copilot plan.

**Updates:** when a new StudyMap is on GitHub, the Sync button says **Update available**; tap it to see what changed
and **Update StudyMap**, then open it again (it says when to run `install.py` first, for new libraries). By hand:
`git pull`, then `python install.py`. What changed in each version: [CHANGELOG.md](CHANGELOG.md), or
**Settings › About StudyMap**.

`.venv/bin/python main.py` (Windows: `.venv\Scripts\python main.py`) opens it from a terminal; add `--server` to run
it without a window, at http://localhost:8080.

## How to use it

| To… | Do this |
|---|---|
| Start a topic | **New Topic**. List its main parts, one per line: each becomes a block, connected left to right. Start its name with a number (“3 · Vision Transformer”) and Topics lists it in that order. |
| Change the order of topics | On **Topics**, press a card and move it to another place: the others slide out of the way and every number changes as you go (1 · …, 2 · …, 3 · …). Let go and that order is kept. |
| Add a block | **Library** (top left of the board): drag a part onto the board, or click it. Search finds parts fast. A layer added while a block is selected comes after it, connected: click Image, then Conv2d, and you have Image → Conv2d. |
| Start from a whole model | Library → **Ready-made**: GPT, ViT, small CNN, a Transformer or ResNet block from the inside. |
| Connect blocks | Drag from the dot on the right of one block to the dot on the left of the next. |
| Check the shapes | Lines turn **green** when the shapes fit, **red** (and the block gets a ⚑ flag) when they don't. The top bar says how many problems there are; tap it to jump to the first one. Tap a line to see why. |
| Change a block | Tap it. The panel on the right shows the sample that goes in (change it and press Enter) and what came out in its latest run. **Inside · its code** opens (and closes) its code a step at a time, with the real value each step made: the pencil changes it and **▶ Run** runs it right there. Below: **My notes** (write right there; they are the notes of the block's part) and its name, type and settings (like `heads` or `kernel`). |
| Select several, move around | Drag on the empty board: a box selects every block it touches (or Ctrl+click blocks one by one; ⌘+click on a Mac). To move the board: drag with the right mouse button, hold Space and drag, or tap the hand in the toolbar. The mouse wheel zooms. |
| Go deeper | Double-click a block, or tap **Open**. Its own page has its board first (with its notes), and under it two sections that open when you tap them and close again: **Pass the sample through this layer** (the sample, change it there; **In** → the layer → **Out**; **Pass Through** runs it) and **Its code, step by step** (the real value after each step; **Edit Code** changes it). Closed, each shows a one-line summary. To go back, use **‹** on the board or the path above the title: you land where you were, with the block selected. |
| See the big picture or the details | Each block shows what matters about it, even zoomed out: “×12 layers · 12 heads · width 768 · MLP 3,072”, “16×16 patches”, “64 filters 3×3”. And its input and output shapes (after a run, the real ones). Zoom in: hints, the start of each block's notes, a small picture of its own board. |
| Group blocks | Add a **Frame** (toolbar) and drag blocks into it; they move with it. Give it a name and a repeat count (×12). |
| Name a part of an image | Drop a Frame on the image. It moves with the image and opens a part, like a block. |
| Add notes on the board | The note button in the toolbar, then double-click the note to write (Markdown and math). |
| Add photos, PDFs, HTML figures | Drop files from your computer onto the board, paste a screenshot (Ctrl+V), or use the picture button. They are also kept under **Photos & Files**. |
| Change a figure | On an HTML figure, tap **✎** and click the part to change (a label, a layer, a color), then tell the AI what to change. The button next to it rebuilds the figure as blocks on the board. |
| Follow the data | **Steps** (toolbar) lights up one block at a time, in the order the data flows, with its shapes and notes. ← → to move, Esc to stop. |
| Run it on a real sample | **Run**, above the board: see [Run a board on a sample](#run-a-board-on-a-sample). |
| Copy and paste | Ctrl+C / Ctrl+V (also between boards), Ctrl+D to duplicate, Delete to remove. |
| Make your own parts | Use **Custom layer** (write its code, and its output shape; it takes no input, one or several, like a cross-attention that reads tokens and an image) or change any block, then tap the bookmark button: it goes to **My parts** in the Library. A frame saves with everything inside it. |
| Write notes | Notes live on the board. The part's own notes are its **Notes** note (the AI and Make Digital write there too): double-click it to write, in Markdown and math. Add more notes with the note button. |
| Keep handwriting | **reMarkable**, on the right of every part: see [Handwriting from your reMarkable](#handwriting-from-your-remarkable). |
| Get help from the AI | **Ask AI** on the board: see below. |

## Run a board on a sample

The sample is the first block: a **Text** block holds the sentence (“The cat sat on the”) that goes into the
**Tokenizer**; an **Image** block shows its photo (a sample photo of two cats when the part has none). Tap it to change
it. Opening a part runs its board once; **Run** (above the board) runs it again. Each block runs its PyTorch code on
your GPU and shows what really came out, right on the board: the shape, and a picture of the numbers (blue below 0,
orange above). Tap a block and its run comes first in the panel on the right. **Run** runs every block. **To run only
some**: select them (drag a box around them on the empty board, or click one and Ctrl+click more), then **▶ Run Selected** in the bar that
appears under the toolbar: those blocks run, with the blocks that feed them (they need their inputs), and get a blue dot.
The other blocks keep showing their latest run, dimmed (like Run A, while Run B ran only the selected ones).

```
 [ ▶ Run ] [ Step by Step ]  Run A · “The cat sat on the” · loss 4.68 [Forward|Backward]  [ GPT-2 ▾ ] [ ⬡ StudyMap ▾ ]

 Step by Step                                               vs. Run A ▾   ▶ Run
 (1 Text) (2 Tokenizer) (3 Token embedding) (4 Positional encoding) (5 Transformer block ✎) (6 LayerNorm) …
 ┌ A · Whole model ┐ ┌ B · Inside the block ┐ ┌ C · Inside attention · 12 heads ┐ ┌ D · Inside feed-forward ┐
 │ 3 Token embed.  │ │ 1 normalize each token│ │ Head 1   Head 2   Head 3   Head 4│ │ LayerNorm               │
 │   ↓ (1, 5, 768) │ │ 2 queries, keys, values│ │ Q K V    Q K V    …   +8 more │ │ Linear W_in 768 → 3072  │
 │ 5 Transformer   │ │   (1, 12, 5, 64)      │ │ Q·Kᵀ÷√64 Mask Softmax  ▦ (real)│ │ GELU                    │
 │   ×12 · 12 heads│ │ 3 how well each token…│ │ × V                            │ │ Linear W_out 3072 → 768 │
 └─────────────────┘ └───────────────────────┘ │ Concat heads → 768 · Linear W_o│ └─────────────────────────┘
 5.4 · where each token looks (rows sum to 1)                 ‹ Layer 1 of 12 ›   Code   ▶ Run
   att = scores.softmax(dim=-1)        att (1, 12, 5, 5) ▦     ∂loss/∂att ▦
   ✎ My notes on this step: Rows sum to 1: each token spreads its attention.
 ← Back                                  Step 22 of 40                                  Next →
```

- **Step by Step** (above the board, or **Run This Part** on a block) walks through the model like a drawn explainer.
  The numbered strip at the top is every block in the order it runs. **A** is the whole model, top to bottom, with each
  block's settings and the shape between blocks; **B** is inside the block you are on: the steps of its code, each with
  the shape it makes; for a Transformer block, **C** draws its attention head by head (with each head's real attention
  after a run) and **D** its feed-forward. Tap any box to go to that step. Below: the step itself, with its code and
  real numbers (and gradients), and **your notes on it**. **Back** and **Next** go through every block and every step
  inside it. A Transformer block runs 12 times; ‹ › go through its layers. **Run** runs the block (and what feeds it)
  again and marks what changed.
- **Loss and backpropagation.** A board with a loss block (Cross-entropy, Detection loss, or any block named “… loss”)
  also goes **backward**: every value gets its gradient (how the loss changes with it), and every weight its gradient
  size. **Backward** (above the board) shows the gradients on the blocks. In the loss, positions without an answer get
  the label **−100** and are left out (grey chips): the last word, and in a vision-language model the image tokens.
- **Weights.** When the board is GPT-2 or ViT-Base (like the ready-made ones), it can run with the trained weights:
  real predictions (they download once: about 550 and 350 MB). Any other board, or **Random weights**, gets small
  random weights, the same every run: the outputs mean nothing, but you see how the math works.
- **Code** (on a block): its code, with the value (and gradient) after every line. **Edit Code** changes this block's
  code (kept with the block); **Back to the Original** undoes it. Numbered comments (`# 1. normalize each token`) make
  its steps.
- **Compare**: every run is kept (A, B, C…). Change the sentence, the weights or the code and run again; Compare shows
  how much each block's output changed, and Code shows both runs side by side, line by line, with B − A.

The code of every kind of block is in `block_code.py`. A photo comes from this part's Photos & Files (**Add Photo…**).

### Your own Python environment, with your libraries

Blocks run in the environment picked next to **Run** (⬡ StudyMap: the app's own Python). In **Environments &
Libraries…** (that menu, or Settings):

- **New Environment** makes one of yours. **Start with StudyMap's libraries** (on) gives it PyTorch on the GPU without
  downloading it again; off, it is an empty Python to fill yourself. It lives in `%LOCALAPPDATA%\StudyMap\envs`.
- **Libraries**: add any pip library (`einops timm`), then `import` it in a block's code. PyTorch comes from PyTorch's
  own site, built for NVIDIA GPUs. A block that imports a library its environment lacks shows **Add …**.
- Your **Anaconda** environments show up too, with what they still need to run boards.
- StudyMap's own Python can't be changed here, so the app keeps working.

### The data check

Like a production ML pipeline, a sample is checked before it goes into a model (`gates.py`):

```
 sample ─▶ data check ─▶ model ─▶ output check ─▶ result
           ✋ stop: blank, broken or huge image · empty, binary or too-long text · NaN numbers
           ⚠ warn: noise · very dark or flat photo · grey image · mostly symbols or non-English text
```

A stopped sample shows why, with **Run Anyway** to see what bad data does to the model; warnings stay with the run
(**⚠ data** above the board). After a run, NaN or infinity in any block is flagged too. The CI tests these checks
with real-like good and bad samples (see [Checks on GitHub](#checks-on-github-cicd-and-versions)).

## The AI assistant

**Ask AI** opens a chat about the part on screen. Say what you want in your own words, for example:

- *Add dropout after the attention* → it adds the blocks, connects them and checks the shapes. New things glow.
- *Why is the LM head red?* → it reads the shapes, then explains or fixes them.
- *Make an interactive figure of attention* → an HTML figure on the board (also under Photos & Files).
- *Explain this block in my notes, with the math* → it writes into the notes.
- **✎** on a figure, click a label, then *make this bigger* → it changes just that part of the figure.
- **Make Digital** on a handwritten page → the page as clean notes with math, and your sketches redrawn as labeled drawings.

Tap a block first to talk about that block. Attach a photo (of handwritten notes, say) with the picture button in the chat.
Each change shows in the chat, and **Undo** puts back everything the last answer changed.

It runs on your GitHub Copilot account through the [Copilot SDK](https://pypi.org/project/microsoft-copilot-sdk/). Once:

1. Install GitHub Copilot CLI: `winget install GitHub.Copilot` (Mac: `brew install --cask copilot-cli`)
2. In the chat, tap **Sign in with GitHub**. GitHub opens in Chrome, and the chat shows a code (already copied):
   paste it there and tap **Authorize**, within 15 minutes.

Copilot CLI keeps the sign-in in Windows Credential Manager (on a Mac: the Keychain); StudyMap reads it from there and
hands it to Copilot, in memory only.

Choose the model at the top of the chat; next to each model is how much it costs from your Copilot plan (low to very high).
The AI only gets StudyMap's own tools: it can read and change this topic's boards, notes and figures, and nothing else on your computer.

## Handwriting from your reMarkable

Write on the tablet as usual. The **reMarkable** panel, on the right of every part, shows the page you wrote on last,
and follows you as you write. (Why these ways and not others: [docs/remarkable-options.md](docs/remarkable-options.md).)

```
 Screen Share (easiest)   tablet → reMarkable app's Screen Share window → StudyMap                 live, as you write
 Synced                   tablet → reMarkable cloud → reMarkable app on this computer → StudyMap   when the app syncs
 Developer Mode           tablet → USB cable or Wi-Fi → StudyMap                                live, every stroke
```

**Screen Share, to see your writing live:** open the reMarkable app on this computer; on the tablet, open a notebook,
then **Share** › **Present with Screen Share**; click **Accept** in the reMarkable app. The panel shows your tablet
live. Keep the Screen Share window open (not minimized); it can be small, or on another screen.

The dot at the top says how it comes in: **Live** (Screen Share, or the tablet itself), **Synced** (through the
reMarkable app, a few seconds after you write) or **Paused** (the reMarkable app is closed: tap **Open App**).

1. **Make Digital** has the AI write the page into the notes, with your drawings as clean figures. Check what it
   wrote: it can misread handwriting, and the stronger models (top of the chat) read better. Tap the page to see it large.
2. **Keep Here** keeps that notebook's pages in this part, as a strip of pages under it (or use **…** › Keep a
   Notebook Here… to choose another one). Tap a kept page to see it large and make it digital.

### Live writing, with Developer Mode

What you write shows up at once as quick black lines; a few seconds later the tablet saves the page, and the real page,
with its pens and colors, takes their place. StudyMap only reads from the tablet; nothing is installed on it.

1. **Back up first.** Developer Mode erases the tablet once. Files synced to the reMarkable cloud come back (without
   Connect: only files used in the last 50 days). To save everything: plug in the USB cable, turn on
   **Settings › Storage › USB web interface**, open http://10.11.99.1 in a browser and download each notebook.
2. On the tablet: **Settings › General › Software**, tap the version, then **Advanced › Developer mode**. It restarts
   empty; sign in again and let it sync.
3. With the cable plugged in, in StudyMap: the gear on the Topics page › **Connect Tablet…** (or **Go Live…** in the
   reMarkable panel), and type the password from
   the tablet's **Settings › General › Help › About › Copyrights and licenses** (under GPLv3 Compliance). StudyMap uses
   it once to add its own key, and doesn't keep it. With **Also over Wi-Fi** on, the cable isn't needed after that.

From then on StudyMap connects by itself whenever the tablet is awake and plugged in (or on the same Wi-Fi).
The quick lines assume the page isn't zoomed or scrolled; the real page that follows is always right.
**Forget Tablet** in Settings stops it.

## Open it on your phone or tablet

The app only listens on this computer, so nobody else on your Wi-Fi can open your notes.
To reach it from your phone, at home or away, use **Tailscale** (free). It also gives the secure https link that voice notes will need later.

1. Install Tailscale on this computer and on your phone or tablet, and sign in with the same account: https://tailscale.com/download
2. On this computer, run `tailscale serve --bg 8080`
3. It prints a link like `https://your-laptop.your-tailnet.ts.net`. Open that link on your phone.

The app must be running on this computer while you use it (the desktop app, or `python main.py --server`).
On a phone, the full-screen button gives the board the whole screen.

## Your topics on every computer

Your topics live in StudyMap's own `topics` folder. It is part of the StudyMap repository on GitHub, so every computer
with StudyMap has them, and **Sync** (top right of every page) keeps them the same:

```
 This computer                       GitHub (mntalha/StudyMap)              Your other computer
 StudyMap/topics  ── Sync ────────▶  topics/  ◀──────── Sync ────────────  StudyMap/topics
                  ◀────────────────           ─────────────────────────▶
```

- It runs by itself when StudyMap opens (both ways), every few minutes (sending only, so a page you are working on
  never changes under you) and when it closes. The button says how it stands: **Synced 3 min ago**, **Changes
  waiting** (your other computer sent something: tap Sync), **Update available** (a new StudyMap is on GitHub: tap
  Sync to see what changed, then **Update StudyMap**; StudyMap's code runs on your computer, so it never comes in by
  itself), or **Not synced** (offline, or not signed in: hover it).
- A file changed on both computers keeps this computer's version; the other one goes to the topics folder's
  `.history`, so nothing is lost.
- A block's own code that came from another computer runs only after you read it once on this computer: the run bar
  shows **Review Code**, then **Trust and Run**. Code you write here is trusted at once.
- Sync only ever sends the topics folder. The repository is public: anyone can read your topics on GitHub.

Everything is plain files, so you can open your notes without the app:

```
topics/
  library.json           your saved parts ("My parts")
  settings.json          your settings, like the AI model you chose
  transformer/
    part.json            the name
    board.json           the board: blocks, lines, notes, images, frames
    notes.md             your notes (a block's notes on its steps: under “### Step 3 · …”)
    files/               photos, PDFs, HTML figures, code
    handwriting/         pictures of the pages of the reMarkable notebook kept here
    parts/transformer-block/   one block of the board, with the same layout inside
```

Nothing is deleted for real. Old versions go to `.history/` (a board at most once every 5 minutes) and removed things
go to `.trash/`, inside the topics folder; they stay on each computer (Sync leaves them out). Settings › Notes folder can
move your notes to another folder (they are copied, the old folder stays as a backup); notes outside StudyMap's folder
don't sync. The `STUDYMAP_DATA` environment variable, if set, wins over both.

What belongs to one computer stays outside the topics, in StudyMap's settings folder (`%APPDATA%\StudyMap` on
Windows, `~/Library/Application Support/StudyMap` on a Mac): which notes folder, `studymap.log` (what the app printed
last time, for when something goes wrong) and, once you connect a tablet, StudyMap's key for it.

## What runs, and when it says “Connection lost”

```
 StudyMap window ──shows──▶ StudyMap's engine (Python, http://127.0.0.1: this computer only)
                               ├─ PyTorch worker    starts at the first Run, runs the blocks
                               └─ Copilot runtime   starts at the first AI question
```

Closing the window stops all of them. **Settings › About StudyMap** checks each connection (the engine, your topics,
GitHub, PyTorch, the AI, the reMarkable) and says what to do when one doesn't work.

**Connection lost** means the window can't reach the engine: StudyMap was closed or restarted, or the computer slept.
It reconnects by itself (a short sleep keeps the page as it was); if it stays, open StudyMap again. Opening StudyMap
when it is open already brings its window to the front, instead of a second copy that would save over the first one.

## The code

| File | Job |
|---|---|
| `main.py` | the pages you see (NiceGUI), the Sync button, Settings and About, and starting the app |
| `desktop.py` | the desktop app: its window, icon and shortcuts (Windows, Mac); opening Chrome, the files app and the folder picker |
| `install.py` | sets StudyMap up on a computer, or brings it up to date (Python only, nothing else needed) |
| `sync.py` | your topics on every computer: commits, brings in and sends the topics folder with Git |
| `connections.py` | the checks behind Settings › About StudyMap |
| `version.py` | StudyMap's version (what changed: `CHANGELOG.md`) |
| `board.py` | connects the board in the browser to Python; changes boards (for you and the AI); small board pictures |
| `static/board.js` | the board itself, drawn in the browser with [Vue Flow](https://vueflow.dev) |
| `ai.py` | the connection to GitHub Copilot: sign-in, models, chats |
| `assistant.py` | the AI chat, and the tools it uses to read and change boards, notes and figures (with undo) |
| `layers.py` | the library of ML parts, and the shape checks behind green and red |
| `notes.py` | notes → page, with math and "explain more" |
| `remarkable.py` | reMarkable notebooks: reads them, draws their pages, keeps a notebook's pages in a part |
| `tablet.py` | the tablet with Developer Mode: connecting, copying its notebooks, and the pen as you write |
| `live_page.py`, `static/live.js` | the page you are writing on, live |
| `screen_share.py` | your tablet's screen, copied from the reMarkable app's Screen Share window |
| `block_code.py` | what each kind of block does, as PyTorch code (what Code and Step by Step show) |
| `runner.py` | runs a board on a sample, line by line, in its own process (PyTorch, on the GPU: NVIDIA or Apple) |
| `lab.py` | the run bar, the sample, runs and comparing them, Step by Step, Code (line by line), pictures of numbers |
| `envs.py` | Python environments to run blocks in: yours (venvs), Anaconda's, and adding libraries with pip |
| `gates.py` | the data check: what a sample must pass before it goes into a model, and the output check after |
| `storage.py` | folders and files, and which folder your notes are in |
| `static/` | the look (CSS, the Inter font), the app icon, and a small browser helper for "explain more" |
| `flow/` | Vue Flow, bundled into one file (licenses in `flow/LICENSES.txt`) |

To add a kind of layer, add one line to `LAYERS` in `layers.py`: its name, icon, color and how it changes a shape.

`flow/index.js` was built from `flow/entry.js` with npm and esbuild (Vue itself comes from NiceGUI), and `flow/style.css`
joins the packages' CSS files (`@vue-flow/core` style and theme-default, then controls, minimap and node-resizer):

```powershell
npm install @vue-flow/core @vue-flow/background @vue-flow/controls @vue-flow/minimap @vue-flow/node-resizer vue esbuild
npx esbuild entry.js --bundle --format=esm --minify --external:vue --outfile=index.js
```

## Checks on GitHub (CI/CD) and versions

Every change to StudyMap goes through these on GitHub (`.github/`), and a red ✗ on the commit means something broke:

| Check | When | What |
|---|---|---|
| **CI** (`ci.yml`) | every change | on Windows, macOS and Linux: install as on a new computer (`install.py`), lint (ruff), the data gates, every other test, and the app must start and show a topic; then a security scan (bandit for risky code, pip-audit for vulnerable libraries) |
| **Topics** (`topics.yml`) | Sync sent topics | every board, part and note must open (`tests/check_topics.py`); the full CI skips topic-only changes |
| **CodeQL** (`codeql.yml`) | every change, and weekly | GitHub's security analysis of the Python and JavaScript |
| **Release** (`release.yml`) | a version tag | makes the GitHub release, with that version's part of `CHANGELOG.md` |
| **Dependabot** (`dependabot.yml`) | weekly | a pull request when a library or action has a new or safer version |

Versions are MAJOR.MINOR.PATCH (explained at the top of [CHANGELOG.md](CHANGELOG.md)). To make one: write what changed
under a new heading in `CHANGELOG.md`, set `version.py` to it (a test checks they agree), commit, then
`git tag v1.1.0` and `git push origin v1.1.0`: the release follows.

On this computer: `.venv/bin/python -m pip install -r requirements-dev.txt` (Windows: `.venv\Scripts\python`), then
`python -m pytest` and `python -m ruff check .`. (pip warns that rmscene wants an older `packaging`. That's fine:
rmscene only uses the part of it that hasn't changed.)

## Coming next

1. Voice: talk, and Whisper (on your GPU) writes it down
2. AI organizer: tidy up after a study session, reorganize a topic, combine a topic into one document
