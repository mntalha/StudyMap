# StudyMap

A study board for each topic. Put the parts of a model on a big canvas, connect them, and keep your notes,
photos, PDFs and HTML figures right next to them. An AI assistant can explain, add layers, fix shapes and make figures.

![The board of a Transformer topic: blocks with their shapes, green lines where the shapes fit, a figure and notes, and the selected Transformer block's settings, shapes and notes on the right](docs/screenshot.png)

```
Topic: Transformer
 ┌ Board ──────────────────────────────────────────────────────────────┐
 │ [Tokens] → [Embedding] → [Transformer block ×12] → [LM head]        │
 │     green line = the shapes fit      red line + ⚑ = something wrong │
 │ [photo of my notes]  [my HTML figure]  [sticky note: $QK^T$]         │
 └─────────────────────────────────────────────────────────────────────┘
 Tap a block    → it lifts, and its notes show on the right
 Double-click   → open the block: its own notes, files and board (as deep as you like)
 Ask AI         → "add dropout after the attention", "make a figure of this block"
```

## Start

StudyMap is a desktop app: it opens in its own window, with its own icon. You need Windows 10 or 11 and Python 3.12;
the AI assistant also needs a GitHub Copilot plan. Set it up once, in a terminal:

```powershell
git clone https://github.com/mntalha/StudyMap.git
cd StudyMap
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py --shortcut
```

The last line puts **StudyMap** on your desktop and in the Start menu. From then on, click the icon (no terminal needed).
Closing the window closes the app.

`python main.py` opens it from a terminal; `python main.py --server` runs it without a window, at http://localhost:8080.
The window shows the app with Microsoft Edge WebView2 (part of Windows), just like VS Code or Teams do. The app itself is Python.

## How to use it

| To… | Do this |
|---|---|
| Start a topic | **New Topic**. List its main parts, one per line: each becomes a block, connected left to right. |
| Add a block | **Library** (top left of the board): drag a part onto the board, or click it. Search finds parts fast. |
| Start from a whole model | Library → **Ready-made**: GPT, ViT, small CNN, a Transformer or ResNet block from the inside. |
| Connect blocks | Drag from the dot on the right of one block to the dot on the left of the next. |
| Check the shapes | Lines turn **green** when the shapes fit, **red** (and the block gets a ⚑ flag) when they don't. The top bar says how many problems there are; tap it to jump to the first one. Tap a line to see why. |
| Change a block | Tap it. The panel on the right has its name, type and settings (like `heads` or `kernel`), its input and output shapes, and the notes of its part. |
| Go deeper | Double-click a block, or tap **Open**. Each block is a part with its own notes, files and board. To go back, use **‹** on the board or the path above the title: you land where you were, with the block selected. |
| See the big picture or the details | Each block shows its input and output shapes. Zoom out: big names and shapes. Zoom in: hints, the start of each block's notes, a small picture of its own board, and the shape on each line. |
| Group blocks | Add a **Frame** (toolbar) and drag blocks into it; they move with it. Give it a name and a repeat count (×12). |
| Name a part of an image | Drop a Frame on the image. It moves with the image and opens a part, like a block. |
| Add notes on the board | The note button in the toolbar, then double-click the note to write (Markdown and math). |
| Add photos, PDFs, HTML figures | Drop files from your computer onto the board, paste a screenshot (Ctrl+V), or use the picture button. They are also kept under **Photos & Files**. |
| Copy and paste | Ctrl+C / Ctrl+V (also between boards), Ctrl+D to duplicate, Delete to remove. |
| Make your own parts | Use **Custom layer** (write its output shape) or change any block, then tap the bookmark button: it goes to **My parts** in the Library. A frame saves with everything inside it. |
| Write longer notes | **Notes** under the board. Select a sentence and tap **Explain more** to hide an explanation behind a **+**. |
| Get help from the AI | **Ask AI** on the board: see below. |

## The AI assistant

**Ask AI** opens a chat about the part on screen. Say what you want in your own words, for example:

- *Add dropout after the attention* → it adds the blocks, connects them and checks the shapes. New things glow.
- *Why is the LM head red?* → it reads the shapes, then explains or fixes them.
- *Make an interactive figure of attention* → an HTML figure on the board (also under Photos & Files).
- *Explain this block in my notes, with the math* → it writes into the notes.

Tap a block first to talk about that block. Attach a photo (of handwritten notes, say) with the picture button in the chat.
Each change shows in the chat, and **Undo** puts back everything the last answer changed.

It runs on your GitHub Copilot account through the [Copilot SDK](https://pypi.org/project/microsoft-copilot-sdk/). Once:

1. Install GitHub Copilot CLI: `winget install GitHub.Copilot`
2. In the chat, tap **Sign in with GitHub**. GitHub opens in Chrome, and the chat shows a code (already copied):
   paste it there and tap **Authorize**, within 15 minutes.

Copilot CLI keeps the sign-in in Windows Credential Manager; StudyMap reads it from there and hands it to Copilot.

Choose the model at the top of the chat; next to each model is how much it costs from your Copilot plan (low to very high).
The AI only gets StudyMap's own tools: it can read and change this topic's boards, notes and figures, and nothing else on your computer.

## Open it on your phone or tablet

The app only listens on this computer, so nobody else on your Wi-Fi can open your notes.
To reach it from your phone, at home or away, use **Tailscale** (free). It also gives the secure https link that voice notes will need later.

1. Install Tailscale on this computer and on your phone or tablet, and sign in with the same account: https://tailscale.com/download
2. On this computer, run `tailscale serve --bg 8080`
3. It prints a link like `https://your-laptop.your-tailnet.ts.net`. Open that link on your phone.

The app must be running on this computer while you use it (the desktop app, or `python main.py --server`).
On a phone, the full-screen button gives the board the whole screen.

## Where your notes live

In a folder you choose: at the first start, the Topics page asks (it suggests `Documents\StudyMap`, which OneDrive backs up).
To change it later, use the gear on the Topics page. Your notes move along: they are copied to the new folder, and the
old folder stays as a backup. A folder that already has StudyMap notes is simply opened.
Each part's **…** menu has **Show in File Explorer**.

Everything is plain files, so you can open your notes without the app:

```
StudyMap/
  library.json           your saved parts ("My parts")
  settings.json          your settings, like the AI model you chose
  transformer/
    part.json            the name
    board.json           the board: blocks, lines, notes, images, frames
    notes.md             your notes
    files/               photos, PDFs, HTML figures, code
    parts/transformer-block/   one block of the board, with the same layout inside
```

Nothing is deleted for real. Old versions go to `.history/` (a board at most once every 5 minutes) and removed things
go to `.trash/`, both inside that folder. Which folder you chose is kept in `%APPDATA%\StudyMap\config.json`, next to
`studymap.log` (what the app printed last time, for when something goes wrong). The `STUDYMAP_DATA` environment
variable, if set, wins over the chosen folder.

## The code

| File | Job |
|---|---|
| `main.py` | the pages you see (NiceGUI), and starting the app |
| `desktop.py` | the desktop app: its window, icon and shortcuts; opening Chrome, File Explorer and the folder picker |
| `board.py` | connects the board in the browser to Python; changes boards (for you and the AI); small board pictures |
| `static/board.js` | the board itself, drawn in the browser with [Vue Flow](https://vueflow.dev) |
| `ai.py` | the connection to GitHub Copilot: sign-in, models, chats |
| `assistant.py` | the AI chat, and the tools it uses to read and change boards, notes and figures (with undo) |
| `layers.py` | the library of ML parts, and the shape checks behind green and red |
| `notes.py` | notes → page, with math and "explain more" |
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

Tests: `pip install pytest`, then `python -m pytest`

## Coming next

1. Voice: talk, and Whisper (on your GPU) writes it down
2. reMarkable: pages you write on the tablet show up in their part
3. AI organizer: tidy up after a study session, reorganize a topic, combine a topic into one document
