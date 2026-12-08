# ===== ResumeMatch search test, part 1: build the pool of jobs to label (run after cell 1) =====
import json, re
import numpy as np, pandas as pd, textwrap
import resumematch_core as rc

R, J = rc.resumes, rc.jobs
GROUP = J['repost_group'].values if 'repost_group' in J else np.arange(len(J))

# 10 test resumes, one per category; skip resumes whose first words don't match their category (mislabeled)
CATS = {'INFORMATION-TECHNOLOGY': ['INFORMATION', 'IT ', 'SYSTEM', 'NETWORK', 'TECHNOLOG', 'SUPPORT', 'DEVELOPER'],
        'ACCOUNTANT': ['ACCOUNT'], 'HR': ['HR ', 'HUMAN RESOURCE', 'RECRUIT'],
        'HEALTHCARE': ['NURSE', 'HEALTH', 'MEDICAL', 'PATIENT', 'CLINIC'], 'ENGINEERING': ['ENGINEER'],
        'SALES': ['SALES'], 'TEACHER': ['TEACHER'], 'DESIGNER': ['DESIGN'],
        'FINANCE': ['FINANC', 'ANALYST'], 'CHEF': ['CHEF', 'COOK', 'CULINARY']}
test = []
for cat, keys in CATS.items():
    for _, r in R[R['category'] == cat].iterrows():
        if any(k in r['text'][:80].upper() for k in keys):
            test.append(r)
            break
test = pd.DataFrame(test).reset_index(drop=True)


def headline(text):
    """What a person would type on LinkedIn: the job title at the top of the resume."""
    head = re.split(r'\s(?:Summary|Profile|Professional|Career|Skills|Experience|Objective|Qualifications)\b', text[:120])[0]
    return ' '.join(head.split()[:6]).title()


title_bm25 = rc.BM25().fit(J['title'].fillna('').tolist())      # LinkedIn-style baseline: keywords vs job titles
METHODS = {
    'Keyword on titles (LinkedIn-style)': lambda q, h: title_bm25.search(h, 10)[0],
    'BM25 (full resume)': lambda q, h: rc.bm25.search(q, 10)[0],
    'Dense (meaning)': lambda q, h: rc.dense.search(q, 10)[0],
    'Hybrid (BM25 + dense)': lambda q, h: rc.hybrid.search(q, 10)[0],
    'ResumeMatch (hybrid + skills)': lambda q, h: rc.resumematch.search(q, 10)[0],
}


def top_unique(ids, n=5):
    out, seen = [], set()
    for i in ids:
        if GROUP[i] in seen:
            continue
        seen.add(GROUP[i])
        out.append(int(i))
        if len(out) == n:
            break
    return out


POOL = []
rng = np.random.default_rng(0)
for t, r in test.iterrows():
    h = headline(r['text'])
    runs = {m: top_unique(f(r['text'], h)) for m, f in METHODS.items()}
    pool = sorted({i for ids in runs.values() for i in ids})
    rng.shuffle(pool)                                    # mixed order, so you can't tell which method found a job
    POOL.append({'resume': t + 1, 'category': r['category'], 'headline': h, 'runs': runs, 'pool': [int(i) for i in pool]})
with open(DATA + '/search_pool.json', 'w') as f:
    json.dump(POOL, f)
print(f"{len(POOL)} test resumes, {sum(len(p['pool']) for p in POOL)} jobs to label. Saved to search_pool.json\n")


def show(first, last):
    for p in POOL[first - 1:last]:
        r = test.iloc[p['resume'] - 1]
        print('=' * 110)
        print(f"RESUME {p['resume']}  |  {p['category']}  |  \"{p['headline']}\"")
        print('  resume skills:', ', '.join(rc.resume_skills(r['text'])[:15]) or '-')
        print('  resume start :', textwrap.shorten(r['text'], 230))
        print('-' * 110)
        for k, i in enumerate(p['pool'], start=1):
            j = J.iloc[i]
            print(f"  [{k:2d}] {j['title']}  @ {j['company_name']}")
            print(f"       skills: {', '.join(list(j['skills'])[:8]) or '-'}  |  {textwrap.shorten(str(j['description']), 150)}")
        print(f"  -> RESUME {p['resume']}: type {len(p['pool'])} digits (0/1/2)\n")


show(1, 5)
