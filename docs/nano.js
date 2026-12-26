// A small wrapper around nano.wasm: the trained nanoTabPFN, run in the browser.

export async function loadNano(wasm, index, weights) {
  // wasm, weights: ArrayBuffers. index: {width, layers, heads} from src/export.py
  const { instance } = await WebAssembly.instantiate(wasm);
  const c = instance.exports, put = numbers => {
    const at = c.room(numbers.length);
    new Float32Array(c.memory.buffer, at, numbers.length).set(numbers);
    return at;
  };
  const w = new Float32Array(weights), at = c.start(w.length);
  new Float32Array(c.memory.buffer, at, w.length).set(w);
  c.model(at, index.width, index.layers, index.heads);

  return {
    // rows: an array of equally long arrays of numbers. labels: 0 or 1 for each row
    context(rows, labels) {
      c.clear();
      c.context(put(rows.flat()), put(labels), rows.length, rows[0].length);
      this.columns = rows[0].length;
    },
    // numbers: a flat list of new rows. Returns [kind 0, kind 1, neither] for each, flat
    predict(numbers) {
      const n = numbers.length / this.columns, x = put(numbers), p = c.room(3 * n);
      c.predict(x, n, p);
      return new Float32Array(c.memory.buffer, p, 3 * n).slice();
    },
  };
}
