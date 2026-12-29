// A small browser helper (all other logic is in Python): tap a + after a sentence to show or hide its explanation,
// and drag the cards on Topics to change their order.

document.addEventListener("click", (event) => {
  const chip = event.target.closest(".xp-chip");
  if (!chip) return;
  const box = document.getElementById(chip.dataset.target);
  if (!box) return;
  const isOpen = box.classList.toggle("open");
  chip.classList.toggle("open", isOpen);
  chip.textContent = isOpen ? "−" : "+";
});

// Topics: drag a card to another place. The others slide out of the way; on letting go, the new order goes to the app,
// which numbers the topics in that order.
(() => {
  let dragged = null;
  let start = "";
  let quietUntil = 0;
  const cardAt = (target) => (target && target.closest ? target.closest(".sm-topics > .sm-topic[data-path]") : null);
  const order = (grid) => [...grid.children].map((card) => card.dataset.path).filter(Boolean);

  const slide = (grid, move) => {
    const cards = [...grid.children];
    const before = new Map(cards.map((card) => [card, card.getBoundingClientRect()]));
    move();
    for (const card of cards) {
      const a = before.get(card);
      const b = card.getBoundingClientRect();
      if (a.left !== b.left || a.top !== b.top) {
        card.animate([{ transform: `translate(${a.left - b.left}px, ${a.top - b.top}px)` }, { transform: "none" }],
                     { duration: 220, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" });
      }
    }
  };

  document.addEventListener("dragstart", (event) => {
    const card = cardAt(event.target);
    if (!card) return;
    dragged = card;
    start = order(card.parentElement).join("\n");
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", card.dataset.path);
    requestAnimationFrame(() => card.classList.add("sm-topic-dragging"));
  });

  document.addEventListener("dragover", (event) => {
    if (!dragged) return;
    event.preventDefault();
    event.dataTransfer.dropEffect = "move";
    const over = cardAt(event.target);
    if (!over || over === dragged || over.parentElement !== dragged.parentElement || performance.now() < quietUntil) return;
    const box = over.getBoundingClientRect();
    const after = event.clientX > box.left + box.width / 2;
    if (after ? over.nextElementSibling === dragged : over.previousElementSibling === dragged) return;
    quietUntil = performance.now() + 160;
    slide(over.parentElement, () => over.parentElement.insertBefore(dragged, after ? over.nextElementSibling : over));
  });

  document.addEventListener("drop", (event) => {
    if (dragged) event.preventDefault();
  });

  document.addEventListener("dragend", () => {
    if (!dragged) return;
    const card = dragged;
    dragged = null;
    card.classList.remove("sm-topic-dragging");
    const now = order(card.parentElement);
    if (now.join("\n") !== start && typeof emitEvent === "function") emitEvent("topics_reordered", now);
  });
})();
