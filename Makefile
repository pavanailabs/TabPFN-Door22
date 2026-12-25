PY ?= .venv/bin/python
SEEDS ?= 0 1 2 3 4
CLANG ?= /opt/homebrew/opt/llvm/bin/clang

.PHONY: setup train extra test tabpfn4 report bayes course demo demo-data wasm

setup:
	uv venv -p 3.12 .venv
	uv pip install -p .venv -r requirements.txt

# the baseline and the changed model, five times each: weights/baseline-0.pt, weights/neither-0.pt, ...
train:
	for s in $(SEEDS); do for a in baseline neither; do $(PY) src/train.py $$a --seed $$s --out weights/$$a-$$s.pt || exit 1; done; done

# the other practice tables: the cookbook's kind (slices of one cloud), and strangers in fewer tables
extra:
	for s in 0 1 2; do for a in baseline neither; do \
		$(PY) src/train.py $$a --style slices --seed $$s --out weights/extra/$$a-slices-$$s.pt || exit 1; done; done
	for s in 0 1; do for p in 1 3 10 30; do \
		$(PY) src/train.py neither --share $$p --seed $$s --out weights/extra/neither-share$$p-$$s.pt || exit 1; done; done

# every model and rival on the 18 test tables; downloads them from OpenML. After "make course extra"
# add ALL=1 to score those models too, as in the report
test:
	$(PY) src/evaluate.py test weights/baseline-?.pt weights/neither-?.pt $(if $(ALL),weights/extra/*.pt --cookbook)

# the same questions to TabPFN-4; needs TABPFN_TOKEN in .env, prints the cost first, spends only with GO=--go
tabpfn4:
	$(PY) src/tabpfn4.py test $(GO)
	$(PY) src/tabpfn4.py test --strangers 40 $(GO)

# tables and figures from the saved answers; no training, no key
report:
	$(PY) src/report.py test
	$(PY) src/figures.py

# the small world where the right answer has a formula
bayes:
	$(PY) src/bayes.py baseline
	$(PY) src/bayes.py neither

# the course's two notebooks, exactly as published
course:
	$(PY) src/course.py lesson
	$(PY) src/course.py from-scratch

# the browser demo: http://localhost:8022
demo:
	$(PY) -m http.server 8022 -d docs

# the demo's models, examples and results, from weights/ and results/test.json
demo-data:
	$(PY) src/export.py

# rebuild the demo's forward pass; needs a clang that knows wasm32
wasm:
	$(CLANG) --target=wasm32 -O3 -msimd128 -ffast-math -fno-builtin-memcpy -mbulk-memory -nostdlib -fvisibility=hidden \
		-Wl,--no-entry -Wl,--export-dynamic -Wl,--export=__heap_base -Wl,-z,stack-size=65536 -o docs/nano.wasm docs/nano.c
