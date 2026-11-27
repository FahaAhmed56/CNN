// Forward passes of the trained CNN and MLP (same maths as training/nets.py).
function cnnForward(M, img) {                         // img: 8x8 array of 0..1
  const F = M.kb.length, conv = [];                    // conv[y][x][f]
  for (let y = 0; y < 8; y++) { conv.push([]); for (let x = 0; x < 8; x++) {
    const patch = [];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const yy = y + dy, xx = x + dx; patch.push(yy >= 0 && yy < 8 && xx >= 0 && xx < 8 ? img[yy][xx] : 0);
    }
    conv[y].push(M.kb.map((b, f) => patch.reduce((s, v, k) => s + v * M.K[k][f], b)));
  } }
  const relu = conv.map(r => r.map(c => c.map(v => Math.max(0, v))));
  const flat = [];                                     // 2x2 max-pool, flattened in (y, x, f) order like NumPy
  for (let py = 0; py < 4; py++) for (let px = 0; px < 4; px++) for (let f = 0; f < F; f++)
    flat.push(Math.max(relu[2 * py][2 * px][f], relu[2 * py][2 * px + 1][f], relu[2 * py + 1][2 * px][f], relu[2 * py + 1][2 * px + 1][f]));
  const logits = M.b.map((b, k) => flat.reduce((s, v, i) => s + v * M.W[i][k], b));
  return { logits, maps: relu };
}

function mlpForward(P, img) {
  const x = img.flat();
  const h = P.b1.map((b, j) => Math.max(0, x.reduce((s, v, i) => s + v * P.W1[i][j], b)));
  return P.b2.map((b, k) => h.reduce((s, v, j) => s + v * P.W2[j][k], b));
}

function softmax(z) { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b, 0); return e.map(v => v / s); }

function shiftImg(img, dx, dy) {
  return img.map((row, y) => row.map((_, x) => { const sy = y - dy, sx = x - dx; return sy >= 0 && sy < 8 && sx >= 0 && sx < 8 ? img[sy][sx] : 0; }));
}

if (typeof module !== "undefined") module.exports = { cnnForward, mlpForward, softmax, shiftImg };
