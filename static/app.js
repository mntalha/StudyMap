// A small browser helper (all other logic is in Python):
// 1. Tap a + after a sentence to show or hide its explanation.
// 2. Tap "Edit" in an explanation to change it (tells Python which one).
// 3. Remember the last text you selected in the notes, for the "Explain more" button.

document.addEventListener("click", (event) => {
  const chip = event.target.closest(".xp-chip");
  if (chip) {
    const box = document.getElementById(chip.dataset.target);
    if (!box) return;
    const isOpen = box.classList.toggle("open");
    chip.classList.toggle("open", isOpen);
    chip.textContent = isOpen ? "−" : "+";
    return;
  }
  const edit = event.target.closest(".xp-edit");
  if (edit) emitEvent("explain_edit", edit.dataset.key);
});

let smSelection = "";
document.addEventListener("selectionchange", () => {
  const selection = document.getSelection();
  const text = selection ? selection.toString().trim() : "";
  const node = selection && selection.anchorNode;
  const element = node && (node.nodeType === 1 ? node : node.parentElement);
  // Keep the last selection: on phones, tapping a button clears it before the tap arrives.
  if (text && element && element.closest(".sm-notes") && !element.closest(".xp-box, pre")) smSelection = text;
});

function smTakeSelection() {
  const text = smSelection;
  smSelection = "";
  return text;
}
