# Research plan: Beyond Accuracy

## Main question
How faithful and robust are explanations of models trained to classify dataset-labeled depression-related versus normal social-media texts?

## H1 / H2 / H3 (to test, not assume true)
H1: Fine-tuned DistilBERT has higher macro-F1 than TF-IDF + LR on the held-out dataset.
H2: Explanations identifying high-attribution tokens show a larger prediction confidence drop under deletion than random-token controls.
H3: Linguistic perturbations involving negation, tense and recovery statements reveal shortcut behavior or inconsistent attributions.

## Mandatory core experiments
1. EDA, provenance, label and leakage audits; explain unavoidable metadata limitations.
2. Majority class, TF-IDF + LR, DistilBERT on fixed data; dev-tune and test once.
3. Macro-F1, per-class precision/recall, balanced accuracy, confusion matrices.
4. SHAP token attribution for a small stratified held-out sample, with fixed budget/seed; compare LR coefficients.
5. Top-k-attribution deletion versus random-token deletion, report average change in original-class probability; be explicit that this is an imperfect proxy for faithfulness.
6. Qualitative error taxonomy (negation, quotation, metaphor, recovery language, long posts, community cues).

## Optional only after core results
- Different random seeds, cross-dataset test after label-provenance verification.
- Synthetic/minimally edited examples with manual linguistic rubric.
- Gradio interface as local research visualization, not a public mental-health diagnostic service.

## Conference / paper
Find a legitimate workshop with an eligible deadline. Match its template/page limit; submit formally and document venue. Disclose AI use, datasets and all source projects. Use paper structure: abstract, intro, related work, data, methods, experiments, analysis, limitations/ethics, conclusion.
