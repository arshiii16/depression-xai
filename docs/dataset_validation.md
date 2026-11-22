# Dataset candidate validation and go/no-go checklist

**Candidate:** https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset
**Status:** CONDITIONALLY ACCEPTABLE. Do not claim full validation before local download/audit.

## Confirmed by the dataset card (not independent validation)
- 48,945 training examples in four categories; 992 balanced test examples (248 each).
- `text`, `status` columns in the two essential CSVs.
- Derived by merging datasets by Komati, Sarkar, and Murarka et al.
- Derived-dataset license declared CC BY 4.0.
- Labels based on community/dataset mapping, not clinical review.
- Default Hugging Face dataset viewer currently reports incompatible columns from feature CSV.

## Must do locally
- [ ] Download exact CSV files and record SHA-256 (`python -m src.prepare_data`).
- [ ] Record after-filter per-class sample counts for Depression/Normal.
- [ ] Remove empty rows, contradictory exact-key labels and duplicates.
- [ ] Check exact overlap among train/dev/test; inspect high-similarity near-duplicates separately.
- [ ] Trace original dataset copyrights/licensing and verify compatibility/permissions.
- [ ] Check whether the input contains subreddit markers, explicit target-label terms, timestamps or author identifiers.
- [ ] Document author-level separation as **unverified** unless author identifiers are obtained.
- [ ] Manually audit a random, reproducible sample for ambiguous labels and spurious text cues, with a written protocol.
- [ ] Check how class distributions differ and note artificial balance of supplied test set.
- [ ] Establish a fair dataset for analysis; if serious contamination, select a new dataset.

## No-go conditions
- Originating-source terms incompatible with the planned research/public release.
- Major label contamination or leakage that cannot be reasonably isolated.
- Source mismatches so large that reported classification is not meaningful.

**Never claim clinical diagnosis accuracy.** Share aggregate results and anonymized examples only, avoid publishing raw sensitive posts.
