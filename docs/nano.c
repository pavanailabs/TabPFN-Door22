// nanoTabPFN's forward pass for the browser. Built with `make wasm`; no libraries.
//
// New rows only ever look at the labelled rows, so the work splits in two: context() runs the
// labelled rows once and remembers what they show at every layer, predict() then takes new rows
// in any number of pieces. Weights are read in the order PyTorch saves them.

#include <stddef.h>

#define EXPORT __attribute__((visibility("default")))
typedef float f32;

static f32 exp_(f32 x) {
  if (x < -87) return 0;
  f32 n = __builtin_floorf(x * 1.44269504f + 0.5f);
  f32 r = x - n * 0.693359375f + n * 2.12194440e-4f;
  f32 p = 1 + r * (1 + r * (0.5f + r * (1.6666666e-1f + r * (4.1666666e-2f + r * (8.3333333e-3f + r * 1.3888889e-3f)))));
  union { int i; f32 f; } two = {((int)n + 127) << 23};
  return p * two.f;
}

static f32 gelu(f32 x) {  // x * P(standard normal < x); Numerical Recipes' erfc, good to 1e-7
  f32 z = __builtin_fabsf(x) * 0.70710678f, t = 1 / (1 + 0.5f * z);
  f32 tail = 0.5f * t * exp_(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f +
             t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f +
             t * (-0.82215223f + t * 0.17087277f)))))))));
  return x * (x >= 0 ? 1 - tail : tail);
}

// ---- memory: one block that only grows. JavaScript puts the weights first.
extern unsigned char __heap_base;
static f32 *next;
static f32 *take(size_t n) {
  f32 *p = next;
  next += (n + 3) & ~(size_t)3;
  size_t need = ((size_t)next + 65535) / 65536, have = __builtin_wasm_memory_size(0);
  if (need > have) __builtin_wasm_memory_grow(0, need - have);
  return p;
}
EXPORT f32 *start(size_t n) { next = (f32 *)(((size_t)&__heap_base + 15) & ~(size_t)15); return take(n); }

// ---- weights
typedef struct { f32 *w, *b; } Linear;
typedef struct { Linear in, out; } Attention;
typedef struct { Attention columns, rows; Linear up, down; Linear norm[3]; } Layer;
static Linear embed_x, embed_y, head_up, head_down;
static Layer layer[8];
static int width, layers, heads;
static f32 *mark;

static Linear linear(f32 **p, int in, int out) { Linear l = {*p, *p + in * out}; *p += in * out + out; return l; }

EXPORT void model(f32 *p, int width_, int layers_, int heads_) {
  width = width_, layers = layers_, heads = heads_;
  embed_x = linear(&p, 1, width), embed_y = linear(&p, 1, width);
  for (int l = 0; l < layers; l++) {
    Layer *a = &layer[l];
    a->columns.in = linear(&p, width, 3 * width), a->columns.out = linear(&p, width, width);
    a->rows.in = linear(&p, width, 3 * width), a->rows.out = linear(&p, width, width);
    a->up = linear(&p, width, 4 * width), a->down = linear(&p, 4 * width, width);
    for (int k = 0; k < 3; k++) a->norm[k] = linear(&p, 1, width);
  }
  head_up = linear(&p, width, 4 * width), head_down = linear(&p, 4 * width, 3);
  mark = next;
}

// ---- pieces
static void apply(Linear l, int n, int in, int out, const f32 *x, f32 *y) {  // y = x w' + b for n rows
  for (int o = 0; o < out; o += 4) {
    int k = out - o < 4 ? out - o : 4;
    const f32 *w0 = l.w + o * in, *w1 = k > 1 ? w0 + in : w0, *w2 = k > 2 ? w0 + 2 * in : w0, *w3 = k > 3 ? w0 + 3 * in : w0;
    for (int i = 0; i < n; i++) {
      const f32 *a = x + i * in;
      f32 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (int j = 0; j < in; j++) s0 += a[j] * w0[j], s1 += a[j] * w1[j], s2 += a[j] * w2[j], s3 += a[j] * w3[j];
      f32 s[4] = {s0, s1, s2, s3};
      for (int j = 0; j < k; j++) y[i * out + o + j] = s[j] + l.b[o + j];
    }
  }
}

static void add_and_normalize(f32 *h, const f32 *change, int n, Linear norm) {
  for (int i = 0; i < n; i++, h += width, change += width) {
    f32 mean = 0, spread = 0;
    for (int j = 0; j < width; j++) h[j] += change[j], mean += h[j];
    mean /= width;
    for (int j = 0; j < width; j++) spread += (h[j] - mean) * (h[j] - mean);
    f32 s = 1 / __builtin_sqrtf(spread / width + 1e-5f);
    for (int j = 0; j < width; j++) h[j] = (h[j] - mean) * s * norm.w[j] + norm.b[j];
  }
}

// every query mixes the values of m cells; keys and values are `step` numbers apart
static void look(const f32 *q, const f32 *k, const f32 *v, int m, int step, f32 *out) {
  int d = width / heads;
  f32 a[512], scale = 1 / __builtin_sqrtf(d);
  for (int h = 0; h < heads; h++, q += d, k += d, v += d, out += d) {
    f32 top = -1e30f, sum = 0;
    for (int t = 0; t < m; t++) {
      const f32 *key = k + t * step;
      f32 s = 0;
      for (int j = 0; j < d; j++) s += q[j] * key[j];
      a[t] = s * scale;
      if (a[t] > top) top = a[t];
    }
    for (int t = 0; t < m; t++) sum += a[t] = exp_(a[t] - top);
    for (int j = 0; j < d; j++) out[j] = 0;
    for (int t = 0; t < m; t++) {
      const f32 *value = v + t * step;
      f32 s = a[t] / sum;
      for (int j = 0; j < d; j++) out[j] += s * value[j];
    }
  }
}

static void perceptron(Linear up, Linear down, int n, int out, const f32 *x, f32 *y, f32 *wide) {
  apply(up, n, width, 4 * width, x, wide);
  for (int i = 0; i < n * 4 * width; i++) wide[i] = gelu(wide[i]);
  apply(down, n, 4 * width, out, wide, y);
}

// ---- the network. Cells are ordered row by row; the last column of a row is its label.
enum { MOST = 24, PIECE = 16 };  // columns with the label, new rows handled together
static f32 middle[MOST], stretch[MOST], *seen[8];
static int labelled, columns;

// q, k and v of n cells, then: each looks at the cells of its row; each looks at the labelled rows; each thinks
static void run(f32 *h, int rows, int remember) {
  int n = rows * columns;
  f32 *before = next, *qkv = take(n * 3 * width), *mixed = take(n * width), *out = take(n * width), *wide = take(n * 4 * width);
  for (int l = 0; l < layers; l++) {
    Layer *a = &layer[l];
    int step = 3 * width;
    apply(a->columns.in, n, width, step, h, qkv);
    for (int i = 0; i < n; i++) {
      f32 *row = qkv + i / columns * columns * step;
      look(qkv + i * step, row + width, row + 2 * width, columns, step, mixed + i * width);
    }
    apply(a->columns.out, n, width, width, mixed, out);
    add_and_normalize(h, out, n, a->norm[0]);

    apply(a->rows.in, n, width, step, h, qkv);
    if (remember) for (int i = 0; i < n * step; i++) seen[l][i] = qkv[i];
    for (int i = 0; i < n; i++) {
      f32 *column = seen[l] + i % columns * step;
      look(qkv + i * step, column + width, column + 2 * width, labelled, columns * step, mixed + i * width);
    }
    apply(a->rows.out, n, width, width, mixed, out);
    add_and_normalize(h, out, n, a->norm[1]);

    perceptron(a->up, a->down, n, width, h, out, wide);
    add_and_normalize(h, out, n, a->norm[2]);
  }
  next = before;
}

static void place(const f32 *x, const f32 *label, int rows, f32 *h) {
  for (int r = 0; r < rows; r++)
    for (int c = 0; c < columns; c++, h += width) {
      Linear e = c < columns - 1 ? embed_x : embed_y;
      f32 v = label ? 2 * label[r] - 1 : 0;
      if (c < columns - 1) {
        v = (x[r * (columns - 1) + c] - middle[c]) * stretch[c];
        v = v > 100 ? 100 : v < -100 ? -100 : v;
      }
      for (int j = 0; j < width; j++) h[j] = v * e.w[j] + e.b[j];
    }
}

EXPORT f32 *room(int n) { return take(n); }
EXPORT void clear(void) { next = mark; }

EXPORT void context(const f32 *x, const f32 *label, int rows, int features) {
  labelled = rows, columns = features + 1;
  for (int c = 0; c < features; c++) {
    f32 mean = 0, spread = 0;
    for (int r = 0; r < rows; r++) mean += x[r * features + c] / rows;
    for (int r = 0; r < rows; r++) spread += (x[r * features + c] - mean) * (x[r * features + c] - mean);
    middle[c] = mean, stretch[c] = 1 / (__builtin_sqrtf(spread / (rows - 1)) + 1e-8f);
  }
  for (int l = 0; l < layers; l++) seen[l] = take(rows * columns * 3 * width);
  f32 *h = take(rows * columns * width);
  place(x, label, rows, h);
  run(h, rows, 1);
}

EXPORT void predict(const f32 *x, int rows, f32 *p) {  // three probabilities for every row
  f32 *before = next, *h = take(PIECE * columns * width), *last = take(PIECE * width), *wide = take(PIECE * 4 * width);
  for (int at = 0; at < rows; at += PIECE) {
    int n = rows - at < PIECE ? rows - at : PIECE;
    place(x + at * (columns - 1), 0, n, h);
    run(h, n, 0);
    for (int r = 0; r < n; r++)
      for (int j = 0; j < width; j++) last[r * width + j] = h[((r + 1) * columns - 1) * width + j];
    f32 *z = p + 3 * at;
    perceptron(head_up, head_down, n, 3, last, z, wide);
    for (int r = 0; r < n; r++, z += 3) {
      f32 top = z[0] > z[1] ? z[0] : z[1], sum = 0;
      top = top > z[2] ? top : z[2];
      for (int k = 0; k < 3; k++) sum += z[k] = exp_(z[k] - top);
      for (int k = 0; k < 3; k++) z[k] /= sum;
    }
  }
  next = before;
}
