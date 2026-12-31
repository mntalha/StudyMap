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

// Topics: press on a card and move it to another place. The others slide out of the way and every card's number
// changes as you go (1, 2, 3…); on letting go, the new order goes to the app, which keeps those numbers. A press that
// doesn't move is a tap: it opens the topic.
(() => {
  const MOVE = 6; // pixels before a press becomes a drag
  let press = null; // { card, grid, x, y, dx, dy, start, dragging }
  let quietUntil = 0;
  const cards = (grid) => [...grid.children].filter((card) => card.dataset && card.dataset.path);
  const order = (grid) => cards(grid).map((card) => card.dataset.path);

  const renumber = (grid) => {
    cards(grid).forEach((card, n) => {
      const title = card.querySelector(".sm-topic-title");
      if (title && card.dataset.name !== undefined) title.textContent = `${n + 1} · ${card.dataset.name}`;
    });
  };

  const slide = (grid, move) => {
    const others = cards(grid).filter((card) => card !== press.card);
    const before = new Map(others.map((card) => [card, card.getBoundingClientRect()]));
    move();
    for (const card of others) {
      const a = before.get(card);
      const b = card.getBoundingClientRect();
      if (a.left !== b.left || a.top !== b.top) {
        card.animate([{ transform: `translate(${a.left - b.left}px, ${a.top - b.top}px)` }, { transform: "none" }],
                     { duration: 220, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" });
      }
    }
  };

  const follow = (x, y) => {
    // the card stays under the pointer, wherever its place in the grid is now
    const { card, grid } = press;
    const box = grid.getBoundingClientRect();
    card.style.transform = `translate(${x - box.left - press.dx - card.offsetLeft}px, ${y - box.top - press.dy - card.offsetTop}px) scale(1.03)`;
  };

  document.addEventListener("pointerdown", (event) => {
    const card = event.target.closest && event.target.closest(".sm-topics > .sm-topic[data-path]");
    if (!card || event.button !== 0) return;
    const box = card.getBoundingClientRect();
    press = { card, grid: card.parentElement, x: event.clientX, y: event.clientY,
              dx: event.clientX - box.left, dy: event.clientY - box.top, start: order(card.parentElement).join("\n"),
              dragging: false, pointer: event.pointerId };
  });

  document.addEventListener("pointermove", (event) => {
    if (!press || event.pointerId !== press.pointer) return;
    if (!press.dragging) {
      if (Math.hypot(event.clientX - press.x, event.clientY - press.y) < MOVE) return;
      press.dragging = true;
      press.card.classList.add("sm-topic-dragging");
      press.card.setPointerCapture(event.pointerId);
      document.body.classList.add("sm-topics-sorting");
    }
    event.preventDefault();
    follow(event.clientX, event.clientY);
    if (event.clientY < 70) window.scrollBy(0, -14); // near the edges of the window: scroll along
    else if (event.clientY > window.innerHeight - 70) window.scrollBy(0, 14);
    if (performance.now() < quietUntil) return;
    const under = document.elementsFromPoint(event.clientX, event.clientY)
      .map((element) => element.closest && element.closest(".sm-topics > .sm-topic[data-path]"))
      .find((found) => found && found !== press.card);
    if (!under || under.parentElement !== press.grid) return;
    const all = cards(press.grid);
    const after = all.indexOf(press.card) < all.indexOf(under);
    quietUntil = performance.now() + 140;
    slide(press.grid, () => press.grid.insertBefore(press.card, after ? under.nextElementSibling : under));
    renumber(press.grid);
    follow(event.clientX, event.clientY);
  });

  const finish = (event) => {
    if (!press || (event && event.pointerId !== press.pointer)) return;
    const { card, grid, dragging, start } = press;
    press = null;
    if (!dragging) return;
    document.body.classList.remove("sm-topics-sorting");
    card.classList.remove("sm-topic-dragging");
    card.animate([{ transform: card.style.transform }, { transform: "none" }],
                 { duration: 200, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" });
    card.style.transform = "";
    // the press ended a drag, not a tap: the click that follows must not open the topic
    const swallow = (click) => { click.stopPropagation(); click.preventDefault(); };
    window.addEventListener("click", swallow, { capture: true, once: true });
    setTimeout(() => window.removeEventListener("click", swallow, { capture: true }), 400);
    const now = order(grid);
    if (now.join("\n") !== start && typeof emitEvent === "function") emitEvent("topics_reordered", now);
  };
  document.addEventListener("pointerup", finish);
  document.addEventListener("pointercancel", finish);
})();
