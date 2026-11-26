# This branch's verifier is modified: experiments only

The `tinyllama` branch changes `verifier/src/cp_verify.cpp` (commits `e5822935` and `1d7e14d4`, taken from
github.com/marcellobardus/FlashProve-TinyLlama1.1B) so that a dense model (NE 0) without the `rcl` and
`gcl` clamp lines counts as the standard parameter form and can end `YES`. The upstream verifier
rejects these TinyLlama proofs (`NO: policy-tables`).

No proof check is removed, but this widens `YES` to a model shape that upstream's tests, cheating-prover
trials and soundness arguments did not target. The fork's prover change also skips the worst-case
check under `-public-weights`, so the TinyLlama commitments here never passed it.

Decision (2026-11-26): use this branch for fast experiments only. Anything that other agents or people
rely on uses an unmodified upstream `verifier/`; the `llama32-3b` branch is the reference, since it
packs its dense model into the mixture-of-experts layout and verifies on the unmodified verifier. If
TinyLlama is ever relied on, repack it the same way instead of keeping these verifier commits.
