# Before publishing or submitting the repository

- [ ] Original current `src/` scripts preserved, not overwritten by starter versions.
- [ ] Every script used in the paper is present, including `evaluate_faithfulness.py`, `analyze_faithfulness_failures.py`, `evaluate_test.py`.
- [ ] Confirm any optional `verify_splits.py` and named notebooks actually exist.
- [ ] Repo root contains `src/__init__.py`, README, .gitignore, and configuration/docs required for reproducibility.
- [ ] Dependency freeze recorded from the working Python 3.12 environment and inspected for secrets/local paths.
- [ ] Dataset sources, licenses, label limitations, normalization, and exact-overlap audit accurately documented.
- [ ] Final manuscript numbers match local results JSON/CSVs; don't retune based on held-out test.
- [ ] `.gitignore` enforced, `git status` / `git ls-files` reviewed for raw mental-health text, private predictions, weights, credentials.
- [ ] Notebook outputs containing any raw posts or identities cleared.
- [ ] AI assistance and human contributions disclosed accurately.
- [ ] Conference-anonymous submission does not disclose author identities through GitHub links, metadata, or acknowledgments.
- [ ] Full team can explain dataset provenance, model choice, SHAP methodology, matched evaluation and main limitations.

Review each item rather than checking the boxes automatically.
