# Seeing your reMarkable pages in StudyMap

*22 Dec 2026. Sources are at the bottom. "Unverified" marks things I could not confirm.*

> The research behind StudyMap's reMarkable panel. What StudyMap ended up using (Screen Share, the reMarkable app's
> synced copy, and Developer Mode) and how to set it up: [README › Handwriting from your reMarkable](../README.md#handwriting-from-your-remarkable).

## Short answer
- No official way shows your writing live inside another app.
- What works depends on your model:

| Model | Exact pages, no risk | Live while you write | The catch |
|---|---|---|---|
| reMarkable 2 | Yes (USB cable or Wi-Fi) | Yes, shown inside StudyMap | Updates to the tablet's software can break the live view |
| Paper Pro, Paper Pro Move, Paper Pure | Yes, with the USB cable | Only after turning on Developer Mode, **which erases the tablet once** | Without it: reMarkable's own Screen Share, in a separate window |

## The options
1. **USB export (all models, safe).** Plug in the cable and turn on the USB web interface (Settings › Storage). StudyMap downloads the notebook as a PDF that the tablet makes itself, so it looks exactly the same, colors included. Not live, and the cable is needed.
2. **Wi-Fi page sync (reMarkable 2 as is; the Paper line needs Developer Mode).** StudyMap checks for changed pages every few seconds and draws them again. It is close to live: the tablet saves a page 6–10 seconds after you stop writing. The look is close but not identical; pencil and brush texture is approximated.
3. **Live screen mirror (reMarkable 2: goMarkableStream; Paper Pro: rmlive, which needs Developer Mode).** A small program on the tablet serves a live web page of its screen (about 0.1 s delay), and StudyMap shows it in a panel. The look is exact, because it is the screen, but it is only a picture: no saved notes. It has broken after some software updates.
4. **reMarkable cloud (unofficial, all models, wireless).** Not live (pages arrive after you pause). This goes against reMarkable's account terms (sections 7 and 11; they may close the account). It may not work on a free account (unclear).
5. **reMarkable's own Screen Share (desktop or web app).** No risk and live. *Update:* StudyMap now copies the tablet's screen out of the desktop app's Screen Share window into its own panel, so this works inside StudyMap (the window has to stay open, not minimized).

## My suggestion
- **reMarkable 2:** use 3 and 2 together. You see the page live while you write, and each page is also saved in the right part, ready for the AI clean-up step.
- **Paper Pro without Developer Mode:** use 1 for exact pages. When you want live, use reMarkable's Screen Share (5), which StudyMap now shows in its panel.
- **Paper Pro with Developer Mode** (only if you accept one full erase and the warranty note): the same as reMarkable 2, using rmlive.

## Good to know
- Developer Mode on the Paper line erases the tablet once (sync first). Defects it causes are not covered by warranty, a warning shows at every start, and each software update needs a re-install of the helper program.
- The reMarkable 2 has SSH built in (password: Settings › Help › About › Copyrights and licenses), so nothing is erased.
- Unverified: whether the reMarkable 2 is still sold; free-account cloud access; whether the live page can be embedded (very likely; no blocking headers found).

## Sources
- Models: remarkable.com/shop/all/paper-tablets · xda-developers.com/remarkable-reveals-black-and-white-paper-pure-two-times-faster/
- Developer Mode: developer.remarkable.com/documentation/developer-mode · support.remarkable.com/s/article/Developer-mode
- SSH: remarkable.guide/guide/access/ssh.html
- USB web interface: support.remarkable.com/s/article/Importing-and-exporting-files · remarkable.guide/tech/usb-web-interface.html
- Screen Share: support.remarkable.com/s/article/Screen-Share
- Cloud without a subscription: support.remarkable.com/s/article/Using-reMarkable-without-a-subscription · Account terms: support.remarkable.com/s/article/Terms-and-Conditions-for-reMarkable-Accounts
- Live view: github.com/owulveryck/goMarkableStream · github.com/jpolitz/rmlive · github.com/VTrelat/rmpp-toolkit
- Drawing pages: github.com/ricklupton/rmscene · github.com/ricklupton/rmc · github.com/Azeirah/remarks
- Cloud tools: github.com/ddvk/rmapi · github.com/SamMorrowDrums/remarkable-mcp · github.com/adamtdm/Un-remarkable
- When pages are saved: github.com/Caerii/codrawer-bridge (docs/investigations/xochitl-pen-data.md)
