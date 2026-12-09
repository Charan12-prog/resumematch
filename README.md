# ResumeMatch: A Smarter Job Search for Students

CS547/DS547 Information Retrieval, WPI, Fall 2026
Team: Charan Sabavath, Gayathri Reddy, Rudwick Reddy Baddam
Website: https://charan12-prog.github.io/resumematch/
Live app: https://resumematch-wpi.streamlit.app

Upload a resume and get the jobs you fit **and** are eligible for. ResumeMatch searches about 124K LinkedIn
postings with your whole resume, explains every match (matched and missing skills), flags jobs that won't
sponsor a visa, need a security clearance or US citizenship, or ask for more experience than you have
(with the sentence as proof), and groups reposted copies of the same job.

## What's in this repository

| File | What it is |
|---|---|
| `resumematch_core.py` | All search code: BM25, dense search (bge-small + FAISS), hybrid RRF, skill re-ranking, skill extraction, eligibility detection, skill-gap advisor, repost detection, and `load()` |
| `notebooks/01_data_cleaning.ipynb` | Cleans the raw Kaggle CSVs into `jobs_clean.parquet` and `resumes_clean.parquet` |
| `notebooks/03_resumematch.ipynb` | Loads everything and runs searches, repost detection and labeling |
| `app.py` | Streamlit web app (research dataset + optional live jobs from the Adzuna API) |
| `export_app_data.py` | Colab cell that exports the small data files the app downloads |
| `eval_search_part1.py` | Search evaluation, part 1: runs 5 methods on test resumes and saves a shuffled pool to label |
| `eval_search_part3.py` | Search evaluation, part 3: hand labels (0/1/2) → P@5 and nDCG@5 tables |
| `requirements.txt` | Python dependencies |
| `docs/index.html` | The project website (GitHub Pages) |

## Setup

**Requirements:** Python 3.10 or newer and about 2 GB of free disk space. We developed and tested on
Google Colab (free tier, 12 GB RAM). A GPU is only needed to build the embeddings once; on a CPU that
step is much slower. Searching works on a CPU.

```bash
git clone https://github.com/Charan12-prog/resumematch
cd resumematch
pip install -r requirements.txt
```

The embedding model `BAAI/bge-small-en-v1.5` (about 130 MB) downloads automatically from Hugging Face on
first use.

## Data

Raw data (public, from Kaggle; free account needed):

- LinkedIn Job Postings: https://www.kaggle.com/datasets/arshkon/linkedin-job-postings → `postings.csv` (493 MB)
- Resume Dataset: https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset → `Resume.csv` (54 MB)

Put both files in one folder, for example `data/`. They are too large for GitHub, so they are not in
this repository.

Processed files (cleaned data, embeddings, repost groups, our hand labels): [Google Drive folder](https://drive.google.com/drive/folders/1nE3M-RLclyyP2teA6HYxcCLdD0CNwe6q?usp=sharing) (view only).

## How to run

1. **Clean the data.** Run `notebooks/01_data_cleaning.ipynb` with `DATA` set to your data folder. It
   writes `jobs_clean.parquet` (123,782 jobs) and `resumes_clean.parquet` (2,484 resumes).
2. **Load and search** (Python or a notebook):

```python
import resumematch_core as rc

DATA = 'data'
bm25, dense, hybrid, resumematch = rc.load(DATA)   # first run also builds the embeddings into data/embeddings/

resume = rc.resumes[rc.resumes['category'] == 'INFORMATION-TECHNOLOGY'].iloc[0]['text']
rc.search(resumematch, resume)                                        # ranked jobs with explanations
rc.search(resumematch, resume, need_sponsorship=True, no_clearance=True, my_years=2)   # with filters
rc.skill_gap(resumematch, resume)                                     # which skills to learn next
```

3. **Repost detection** (run once, about 3 minutes; the result is saved and loaded automatically next time):

```python
rc.build_reposts(DATA)        # writes data/reposts.parquet, prints summary numbers
```

On Google Colab: put the data and `resumematch_core.py` in a Drive folder, mount Drive, add the
folder to `sys.path`, then run the same code.

## Methods (short)

- **BM25** (k1 = 1.2, b = 0.75) over title + skills + description.
- **Dense search:** `BAAI/bge-small-en-v1.5` embeddings in a FAISS inner-product index. The resume is
  split into ~200-word pieces; each job keeps its best score over the pieces (max-sim).
- **Hybrid:** Reciprocal Rank Fusion (c = 60) of the BM25 and dense top 100.
- **Skill re-ranking (our method):** hybrid score scaled to 0–1 + w × matched skills / (job skills + 2),
  using a dictionary of 262 skills with aliases. We tested w = 0, 0.1, 0.3, 0.5; w = 0 (plain hybrid)
  scored best, so the app ranks with Hybrid by default and uses skills for explanations and the skill gap.
- **Eligibility detection:** regular-expression rules with negation handling for visa sponsorship,
  security clearance / US citizenship, and years of experience; each flag stores a snippet as evidence.
- **Repost detection:** MinHash (128 hashes, 5-word shingles) + LSH (32 bands × 4 rows); postings are
  grouped when they have the same company, the same title and ≥ 70% similar descriptions.

## Results

| What we measured | Result |
|---|---|
| Repost detection | 123,782 postings → 99,936 unique jobs (26.1% are copies); precision 98% (49/50 hand-checked pairs) |
| Eligibility flags, v1 | 78% precision (31/40 hand-checked) |
| Eligibility flags, v2 (after fixing negation and "Clearance: None" rules, fresh sample) | 88% precision (35/40): sponsorship 100%, clearance 73%, years 90% |
| Search quality, 9 test resumes, nDCG@5 | keyword on titles 0.515 · BM25 0.453 · dense 0.599 · **hybrid 0.613** · hybrid + skills 0.593 |
| Search quality, good-fit P@5 | keyword on titles 0.244 · BM25 0.222 · dense 0.311 · **hybrid 0.356** · hybrid + skills 0.311 |
| Small user study, 3 students | Apply-worthy jobs in top 10, keyword vs ResumeMatch: 10 vs 7, 7 vs 7, 0 vs not done (no own resume); overall rating 4/5 from all three |


Hybrid search is 19% better than a keyword title search on nDCG@5. Labels and per-resume scores are in
the processed-data folder.

## Live jobs (optional)

The app can also rank today's postings from the Adzuna API. Add `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` to
Streamlit Secrets (never commit keys). Adzuna returns only short description snippets, so live mode is a
demo feature and is not part of the evaluation.

## Limitations

Eligibility flags are automated text detection, not legal advice: "not flagged" does not mean
eligible. The research data is a 2023–2024 snapshot, so those postings may be closed. Search results were judged
by our team on 9 resumes, which is a small sample.
