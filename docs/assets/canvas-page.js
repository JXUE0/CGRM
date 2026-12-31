/* The Canvas page: draws a formula with canvas-formula.js. */
{
  const live = JSON.parse(document.getElementById("examples").textContent), root = document.getElementById("try"), $ = s => root.querySelector(s);
  const paint = () => {
    const cv = $("#pic"), ctx = cv.getContext("2d"), oops = $("#oops");
    try {
      const st = parseCanvasDslBrowser($("#formula").value), w = cv.width, h = cv.height, img = ctx.createImageData(w, h), env = Object.create(null), a = w / h;
      env.aspect = a;
      for (let j = 0, q = 0; j < h; j++) {
        env.y = -1 + 2 * j / (h - 1);
        for (let i = 0; i < w; i++) {
          env.x = -a + 2 * a * i / (w - 1);
          let last = 0;
          for (const s of st) { last = evalCanvasNode(s.expr, env); if (s.tgt) env[s.tgt] = last; }
          for (const k of "rgb") { const v = Number.isFinite(env[k]) ? env[k] : last; img.data[q++] = Math.floor(Math.max(0, Math.min(1, v)) * 255 + .5); }
          img.data[q++] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
      oops.textContent = "";
    } catch (e) {
      ctx.clearRect(0, 0, cv.width, cv.height);
      oops.textContent = "Refused: " + e.message.replace("Unsupported canvas function ", "it has no function called ").replace("Canvas DSL syntax", "it can’t read the formula");
    }
  };
  root.addEventListener("click", e => {
    const b = e.target.closest("[data-e]");
    if (b) { $("#formula").value = live[b.dataset.e][1]; root.querySelectorAll("[data-e]").forEach(x => x.setAttribute("aria-pressed", x === b)); paint(); } else if (e.target.id === "paint") paint();
  });
  $("#formula").addEventListener("keydown", e => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") paint(); });
  paint();
}
