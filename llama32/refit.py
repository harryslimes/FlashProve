#!/usr/bin/env python3
"""Fits the scales again from a calibrate.py run's maxima.json, without the calibration pass
(after a change of scales/fit_scales.py). usage: refit.py GGUF_DIR WSUMS MAXIMA.json ERES OUT_words.json"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scales"))
import calibrate, fit_scales, gguf_weights  # noqa: E402
gg, ws, mx, eres, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
shape = gguf_weights.shape_words(gguf_weights.open_model(gg))
sums = calibrate.read_sums(ws)
_, emb_bits = calibrate.line_of(sums, calibrate.EMBEDDING)
maxima = json.load(open(mx))
words, notes = fit_scales.fit(shape, maxima, calibrate.exponents_for_the_fit(sums, shape), e_res=eres)
words["ew"] = {n: e for n, (e, _) in sums.items() if n != calibrate.EMBEDDING}
words["emb_bits"] = emb_bits
fit_scales.write_private_json(out, words)
sys.exit(fit_scales.report(notes))
