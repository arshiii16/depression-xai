# Dataset provenance, scope, and limitations

## Dataset
Derived release: [ourafla/Mental-Health_Text-Classification_Dataset](https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset). The project uses the **Normal (0)** and **Depression (1)** categories only.

The derived dataset's documentation identifies upstream sources including Nikhileswar Komati's *Suicide and Depression Detection*, Suchintika Sarkar's *Sentiment Analysis for Mental Health*, and the mental-health Reddit collection discussed by Murarka et al. (2021). The sources have heterogeneous collection and labeling conventions. The resulting labels are **not clinical diagnoses**. Per-row originating source and author IDs are not provided in the processed `text,label` CSV files.

## Confirmed from the local experiment record

| Split | Normal | Depression | Total |
|---|---:|---:|---:|
| Train | 15,208 | 12,128 | 27,336 |
| Development | 2,684 | 2,140 | 4,824 |
| Held-out test | 248 | 248 | 496 |

The preparation report recorded **248 unique normalized text overlaps** between the original upstream train and test files. It excluded matching training texts and later found zero exact normalized overlap between processed train, development, and test splits. Local data checks also reported no missing values or exact duplicates in those processed splits.

## What cannot be established from released files

- Author-disjoint partitioning or individual-level independence.
- Absence of near duplicates or paraphrases.
- True clinical mental-health status, diagnostic validity, or prevalence.
- Exhaustive original-source annotation provenance and all upstream redistribution rights.

The Hugging Face merged release indicates CC BY 4.0, but that **does not independently certify** the license status of every upstream input. Do not redistribute raw or filtered text in a public repository without separate permission checks.

## Reproducibility actions before release

1. Keep local `results/data_audit.json` (or the actual audit filename) and save recorded SHA-256 checksums in a private manifest.
2. Record the exact Hugging Face revision / snapshot commit if recoverable. If unavailable, disclose that the dataset revision was not pinned rather than fabricating one.
3. Check the preprocessing script's normalization, conflicts, deduplication, and split selection against the method section of the manuscript.
4. Do not commit raw or processed user-generated text, especially mental-health posts.
