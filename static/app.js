// A small browser helper (all other logic is in Python): tap a + after a sentence to show or hide its explanation.

document.addEventListener("click", (event) => {
  const chip = event.target.closest(".xp-chip");
  if (!chip) return;
  const box = document.getElementById(chip.dataset.target);
  if (!box) return;
  const isOpen = box.classList.toggle("open");
  chip.classList.toggle("open", isOpen);
  chip.textContent = isOpen ? "−" : "+";
});
