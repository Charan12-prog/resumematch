# ===== ResumeMatch: export compact files for the web app (run in Colab after cell 1 has loaded everything) =====
# Makes DATA/app_data/ with: jobs_app.parquet, bm25.npz, bm25_vocab.json, emb.npy, samples.json
import os, json
import numpy as np
import pandas as pd
import resumematch_core as rc

OUT = DATA + '/app_data'
os.makedirs(OUT, exist_ok=True)
J = rc.jobs

# 1. one posting per repost group (the app shows each job once)
keep = ~J['repost_group'].duplicated().values
idx = np.where(keep)[0]
cols = ['job_id', 'title', 'company_name', 'location', 'job_posting_url', 'normalized_salary',
        'formatted_experience_level', 'remote_allowed', 'skills',
        'no_sponsorship', 'offers_sponsorship', 'sponsorship_evidence',
        'needs_clearance', 'us_citizen_only', 'clearance_evidence', 'min_years', 'years_evidence',
        'repost_count', 'n_locations', 'days_open', 'description']
app = J.iloc[idx][[c for c in cols if c in J]].reset_index(drop=True)
app['description'] = app['description'].str.slice(0, 3000)
app['skills'] = app['skills'].apply(list)
app.to_parquet(OUT + '/jobs_app.parquet', index=False, compression='zstd')

# 2. BM25 weights for the same jobs (already computed, so the app doesn't rebuild them)
W = rc.bm25.W[idx].tocsr()
np.savez_compressed(OUT + '/bm25.npz', data=W.data.astype(np.float16), indices=W.indices.astype(np.int32),
                    indptr=W.indptr.astype(np.int64), shape=np.array(W.shape))
with open(OUT + '/bm25_vocab.json', 'w') as f:
    json.dump({w: int(i) for w, i in rc.bm25.vec.vocabulary_.items()}, f)

# 3. embeddings for the same jobs (float16 halves the size; scores barely change)
emb = rc.embed_jobs(DATA + '/embeddings')        # loads the saved chunks, nothing is recomputed
np.save(OUT + '/emb.npy', emb[idx].astype(np.float16))

# 4. a few example resumes for the "Try an example" button
samples = {}
for cat in ['INFORMATION-TECHNOLOGY', 'ACCOUNTANT', 'HR', 'HEALTHCARE', 'ENGINEERING', 'SALES']:
    r = rc.resumes[rc.resumes['category'] == cat]
    if len(r):
        samples[cat.replace('-', ' ').title()] = r.iloc[0]['text'][:6000]
with open(OUT + '/samples.json', 'w') as f:
    json.dump(samples, f)

print(f"{len(J):,} postings -> {len(app):,} unique jobs exported")
for f in sorted(os.listdir(OUT)):
    print(f"  {f:20s} {os.path.getsize(OUT + '/' + f) / 1e6:7.1f} MB")
