function copyCode(btn) {
  navigator.clipboard.writeText(btn.nextElementSibling.innerText);
  btn.textContent = "Copied";
  setTimeout(() => (btn.textContent = "Copy"), 1400);
}
