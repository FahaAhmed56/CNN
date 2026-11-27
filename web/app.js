const $ = id => document.getElementById(id);
let img = Array.from({ length: 8 }, () => Array(8).fill(0)), truth = null, painting = 0, offset = [0, 0];
const F = MODEL.kb.length;

$("cnnSize").textContent = "(1,370 parameters)"; $("mlpSize").textContent = "(1,510 parameters)";
$("grid").innerHTML = Array.from({ length: 64 }, (_, i) => `<div class="px" data-i="${i}"></div>`).join("");
$("filters").innerHTML = Array.from({ length: F }, (_, f) => `<canvas class="filt" width="3" height="3" id="f${f}"></canvas>`).join("");
$("maps").innerHTML = Array.from({ length: F }, (_, f) => `<canvas class="map" width="8" height="8" id="m${f}"></canvas>`).join("");

// draw the learned filters once (red = positive weight, blue = negative)
for (let f = 0; f < F; f++) {
  const c = $(`f${f}`).getContext("2d"), w = MODEL.K.map(r => r[f]), lim = Math.max(...w.map(Math.abs));
  w.forEach((v, k) => { const a = Math.abs(v) / lim; c.fillStyle = v > 0 ? `rgba(220,38,38,${a})` : `rgba(37,99,235,${a})`; c.fillRect(k % 3, Math.floor(k / 3), 1, 1); });
}

function bars(el, probs, best) {
  $(el).innerHTML = probs.map((p, d) => `<div class="bar ${d === best ? "top" : ""}"><span>${d}</span><div class="track"><div class="fill" style="width:${p * 100}%"></div></div><em>${Math.round(p * 100)}%</em></div>`).join("");
}

function update() {
  document.querySelectorAll(".px").forEach((el, i) => { const v = img[Math.floor(i / 8)][i % 8]; el.style.background = `rgb(${255 - v * 230},${255 - v * 230},${255 - v * 220})`; });
  const empty = img.flat().every(v => v === 0);
  const { logits, maps } = cnnForward(MODEL, img), pc = softmax(logits), pm = softmax(mlpForward(MODEL.mlp, img));
  const bc = pc.indexOf(Math.max(...pc)), bm = pm.indexOf(Math.max(...pm));
  $("cnnGuess").textContent = empty ? "–" : bc; $("mlpGuess").textContent = empty ? "–" : bm;
  for (const [g, b] of [["cnnGuess", bc], ["mlpGuess", bm]]) $(g).className = "big " + (truth === null || empty ? "" : b === truth ? "right" : "wrong");
  bars("cnnBars", empty ? Array(10).fill(0) : pc, bc); bars("mlpBars", empty ? Array(10).fill(0) : pm, bm);
  const top = Math.max(1e-6, ...maps.flat(2));
  for (let f = 0; f < F; f++) {
    const c = $(`m${f}`).getContext("2d"), im = c.createImageData(8, 8);
    for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
      const v = maps[y][x][f] / top, k = (y * 8 + x) * 4;
      im.data[k] = 255 * Math.min(1, v * 1.6); im.data[k + 1] = 200 * Math.max(0, v - .35); im.data[k + 2] = 90 * v + 20; im.data[k + 3] = 255;
    }
    c.putImageData(im, 0, 0);
  }
  $("shiftLbl").textContent = offset[0] || offset[1] ? `${offset[0] > 0 ? "+" : ""}${offset[0]}, ${offset[1] > 0 ? "+" : ""}${offset[1]}` : "shift";
  $("truth").innerHTML = truth === null ? "" : `Real digit: <b>${truth}</b>`;
}

function paint(e) {
  const el = e.target.closest(".px"); if (!el || !painting) return;
  const i = +el.dataset.i, y = Math.floor(i / 8), x = i % 8;
  img[y][x] = painting > 0 ? 1 : 0;
  if (painting > 0) for (const [dy, dx] of [[0, 1], [1, 0], [0, -1], [-1, 0]]) {      // soft edges, like the dataset's blurry strokes
    const yy = y + dy, xx = x + dx; if (yy >= 0 && yy < 8 && xx >= 0 && xx < 8) img[yy][xx] = Math.max(img[yy][xx], 0.35);
  }
  truth = null; offset = [0, 0]; update();
}
$("grid").addEventListener("contextmenu", e => e.preventDefault());
$("grid").addEventListener("mousedown", e => { painting = e.button === 2 ? -1 : 1; paint(e); });
$("grid").addEventListener("mouseover", paint);
window.addEventListener("mouseup", () => (painting = 0));

$("sample").addEventListener("click", () => {
  const s = MODEL.samples[Math.floor(Math.random() * MODEL.samples.length)];
  img = s.x.map(r => r.slice()); truth = s.y; offset = [0, 0]; update();
});
$("clear").addEventListener("click", () => { img = img.map(r => r.map(() => 0)); truth = null; offset = [0, 0]; update(); });
document.querySelectorAll("[data-d]").forEach(b => b.addEventListener("click", () => {
  const [dx, dy] = b.dataset.d.split(",").map(Number);
  img = shiftImg(img, dx, dy); offset = [offset[0] + dx, offset[1] + dy]; update();
}));
$("sample").click();
