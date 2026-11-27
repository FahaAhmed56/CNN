// Run with: node web/test.js
const fs = require("fs"), path = require("path"), vm = require("vm"), assert = require("assert");
const { cnnForward, mlpForward, shiftImg } = require("./nets.js");
const ctx = {}; vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(__dirname, "model.js"), "utf8") + "\nthis.M = MODEL;", ctx);
const M = JSON.parse(JSON.stringify(ctx.M)), fx = JSON.parse(fs.readFileSync(path.join(__dirname, "test_fixtures.json"), "utf8"));
let passed = 0; const test = (n, f) => { f(); passed++; console.log("  ✓ " + n); };
const maxDiff = (a, b) => Math.max(...a.flatMap((r, i) => r.map((v, j) => Math.abs(v - b[i][j]))));

test("JS CNN gives the same outputs as Python", () => assert.ok(maxDiff(fx.x.map(x => cnnForward(M, x).logits), fx.cnn) < 1e-4));
test("JS MLP gives the same outputs as Python", () => assert.ok(maxDiff(fx.x.map(x => mlpForward(M.mlp, x)), fx.mlp) < 1e-4));
test("shifting moves pixels and fills with blank", () => {
  const img = Array.from({ length: 8 }, () => Array(8).fill(0)); img[3][3] = 1;
  const s = shiftImg(img, 2, -1); assert.strictEqual(s[2][5], 1); assert.strictEqual(s.flat().reduce((a, b) => a + b), 1);
});
test("CNN is right on most bundled samples", () => {
  const ok = M.samples.filter(s => { const l = cnnForward(M, s.x).logits; return l.indexOf(Math.max(...l)) === s.y; }).length;
  console.log(`    ${ok}/${M.samples.length} samples correct`); assert.ok(ok / M.samples.length > 0.9);
});
console.log(`\nAll ${passed} tests passed ✓`);
