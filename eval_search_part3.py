# ===== ResumeMatch search test, part 3: score the methods from your labels =====
# One string per resume: one digit per job, in the order they were printed. 2 = good fit, 1 = partly, 0 = not relevant
LABELS = {
    1: "",
    2: "",
    3: "",
    4: "",
    5: "",
    6: "",
    7: "",
    8: "",
    9: "",
    10: "",
}
import json
import numpy as np, pandas as pd

POOL = json.load(open(DATA + '/search_pool.json'))
lab, rows = {}, []
POOL = [p for p in POOL if LABELS[p['resume']].strip().lower() != 'skip']   # "skip" = mislabeled resume, left out
for p in POOL:
    s = LABELS[p['resume']].replace(' ', '')
    assert len(s) == len(p['pool']), f"Resume {p['resume']}: need {len(p['pool'])} digits, got {len(s)}"
    lab[p['resume']] = {int(i): int(c) for i, c in zip(p['pool'], s)}


def ndcg(rels, ideal, k=5):
    dcg = sum((2 ** r - 1) / np.log2(n + 2) for n, r in enumerate(rels[:k]))
    idcg = sum((2 ** r - 1) / np.log2(n + 2) for n, r in enumerate(sorted(ideal, reverse=True)[:k]))
    return dcg / idcg if idcg else 0.0


for p in POOL:
    L = lab[p['resume']]
    for m, ids in p['runs'].items():
        rels = [L[i] for i in ids] + [0] * (5 - len(ids))
        rows.append({'resume': p['resume'], 'category': p['category'], 'method': m,
                     'P@5 (good fit)': np.mean([x == 2 for x in rels]),
                     'P@5 (good or partly)': np.mean([x >= 1 for x in rels]),
                     'nDCG@5': ndcg(rels, list(L.values()))})
res = pd.DataFrame(rows)
order = list(POOL[0]['runs'])
print(f"Scored {len(POOL)} resumes")
summary = res.groupby('method')[['P@5 (good fit)', 'P@5 (good or partly)', 'nDCG@5']].mean().loc[order].round(3)
display(summary)
display(res.pivot(index='category', columns='method', values='nDCG@5')[order].round(2))
pd.DataFrame([{'resume': p['resume'], 'category': p['category'], 'job_row': i, 'title': rc.jobs.iloc[i]['title'],
               'label': lab[p['resume']][i]} for p in POOL for i in p['pool']]).to_csv(DATA + '/search_labels.csv', index=False)
res.to_csv(DATA + '/search_results_per_resume.csv', index=False)
print("Saved search_labels.csv and search_results_per_resume.csv")
