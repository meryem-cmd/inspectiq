.PHONY: install fetch test app report export benchmark experiments
install:      ; pip install -e ".[dev]"
fetch:        ; inspectiq fetch --deeppcb
test:         ; python -m pytest -q
app:          ; streamlit run app/app.py
export:       ; inspectiq export
benchmark:    ; inspectiq benchmark
report:       ; inspectiq report
experiments:  ; python -m inspectiq.experiments extract && python -m inspectiq.experiments patchcore && python -m inspectiq.experiments padim && python -m inspectiq.experiments autoencoder
