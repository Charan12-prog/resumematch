"""ResumeMatch web app (Streamlit).

Search engine: our hybrid search (BM25 + bge-small dense, max-sim over resume pieces, RRF) with
skill-aware re-ranking, eligibility filters with evidence, repost grouping and a skill-gap advisor.
Page design based on our teammate's first Streamlit prototype.

Run locally:   streamlit run app.py
Data: the files made by export_app_data.py, in ./app_data/ or downloaded from DATA_URL on first start.
"""
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer

from resumematch_core import (NOT_LEARNABLE, QUERY_PREFIX, detect_eligibility, explain_match, extract_skills,
                              refine_skills, resume_skills, tokenize)

APP_DIR = Path(__file__).parent / 'app_data'
DATA_URL = os.environ.get('RESUMEMATCH_DATA_URL',
                          'https://github.com/Charan12-prog/resumematch/releases/download/app-data-v1')
FILES = ['jobs_app.parquet', 'bm25.npz', 'bm25_vocab.json', 'emb.npy', 'samples.json']
W_SKILL, RRF_C, DEPTH = 0.3, 60, 300

st.set_page_config(page_title='ResumeMatch | CS547', page_icon='💼', layout='wide')
st.markdown("""<style>
.block-container{max-width:1180px;padding-top:1.7rem;padding-bottom:3rem}
.hero{background:linear-gradient(120deg,#142a4b,#254b76);color:#fff;border-radius:18px;padding:28px 32px;margin-bottom:20px}
.hero h1{font-size:2.35rem;margin:0;color:white}
.hero p{color:#dbeafe;margin:8px 0 0;font-size:1rem}
[data-testid="stMetric"]{padding:12px;border-radius:12px;background:rgba(130,150,170,.08)}
.badge{display:inline-block;font-size:.78rem;font-weight:600;padding:2px 9px;border-radius:999px;margin:0 6px 4px 0}
.b-bad{background:rgba(220,60,50,.14);color:#d9534f}
.b-ok{background:rgba(40,160,90,.15);color:#2e9e62}
.b-warn{background:rgba(230,150,20,.16);color:#c98a10}
.b-info{background:rgba(70,120,200,.15);color:#4a7fd0}
.chip{display:inline-block;font-size:.8rem;padding:1px 8px;border-radius:6px;margin:0 4px 4px 0;background:rgba(130,150,170,.15)}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>💼 ResumeMatch</h1><p>Find jobs you fit <b>and</b> can get. '
            'See why each job matches, what is missing, and which postings rule you out.</p></div>',
            unsafe_allow_html=True)


# ---------------------------------------------------------------- data + model (loaded once per server)
def _ensure_files():
    """Downloads the data files once per server start, so a new release is always picked up after a reboot."""
    APP_DIR.mkdir(exist_ok=True)
    if (APP_DIR / '.local').exists():           # developer copy on disk: use it as it is
        return
    for f in FILES:
        tmp = APP_DIR / (f + '.part')
        urllib.request.urlretrieve(f'{DATA_URL}/{f}', tmp)
        tmp.replace(APP_DIR / f)


@st.cache_resource(show_spinner='Loading 100K jobs and the search model (first visit only, about 1 minute)…')
def load_engine():
    _ensure_files()
    jobs = pd.read_parquet(APP_DIR / 'jobs_app.parquet')
    z = np.load(APP_DIR / 'bm25.npz')
    W = sp.csr_matrix((z['data'].astype(np.float32), z['indices'], z['indptr']), shape=tuple(z['shape']))
    vocab = json.loads((APP_DIR / 'bm25_vocab.json').read_text())
    vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, vocabulary=vocab)
    emb = np.load(APP_DIR / 'emb.npy').astype(np.float32)
    samples = json.loads((APP_DIR / 'samples.json').read_text())
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')
    model.max_seq_length = 512
    model.encode(['warm up'])                       # first encode is slow; do it during loading
    jobs['skills'] = [refine_skills(sk, d) for sk, d in zip(jobs['skills'], jobs['description'].fillna(''))]
    skill_sets = [frozenset(s) for s in jobs['skills']]
    for c in ['no_sponsorship', 'offers_sponsorship', 'needs_clearance', 'us_citizen_only']:
        jobs[c] = jobs[c].fillna(False).astype(bool)
    for c in ['min_years', 'repost_count', 'n_locations', 'normalized_salary']:
        jobs[c] = pd.to_numeric(jobs[c], errors='coerce')
    loc = jobs['location'].fillna('').str.lower().values.astype(str)
    return dict(jobs=jobs, W=W, vec=vec, emb=emb, model=model, samples=samples, skill_sets=skill_sets, loc=loc)


# ---------------------------------------------------------------- search
def bm25_scores(E, text):
    q = E['vec'].transform([text]).astype(np.float32)
    q.data = q.data * 9 / (8 + q.data)
    return np.asarray((E['W'] @ q.T).todense()).ravel()


def dense_scores(E, text, words=200):
    w = text.split()
    pieces = [' '.join(w[i:i + words]) for i in range(0, max(len(w), 1), words)][:8]
    q = E['model'].encode([QUERY_PREFIX + p for p in pieces], normalize_embeddings=True).astype(np.float32)
    return (E['emb'] @ q.T).max(axis=1)          # max-sim: each job keeps its best piece


def _top(scores, mask, n):
    s = np.where(mask, scores, -np.inf)
    n = min(n, int(mask.sum()))
    if n == 0:
        return np.array([], dtype=int)
    top = np.argpartition(-s, n - 1)[:n]
    top = top[np.argsort(-s[top])]
    return top[np.isfinite(s[top])]


@st.cache_data(max_entries=64, show_spinner=False)
def query_scores(text):
    """BM25 and dense scores for every job; cached, so changing filters or method doesn't re-search."""
    E = load_engine()
    b = bm25_scores(E, text)
    return np.where(b > 0, b, -np.inf).astype(np.float32), dense_scores(E, text).astype(np.float32)


def rank(E, text, mask, method, n=DEPTH):
    """Returns job indices (best first) and a score for each, searching only jobs where mask is True."""
    b, d = query_scores(text)
    if method == 'BM25 (keywords)':
        top = _top(b, mask, n)
        return top, b[top]
    if method == 'Dense (meaning)':
        top = _top(d, mask, n)
        return top, d[top]
    fused = {}
    for ids in (_top(b, mask, n), _top(d, mask, n)):
        for r, i in enumerate(ids):
            fused[i] = fused.get(i, 0) + 1 / (RRF_C + r + 1)
    top = np.array(sorted(fused, key=fused.get, reverse=True)[:n], dtype=int)
    score = np.array([fused[i] for i in top])
    if method == 'Hybrid (BM25 + dense)' or len(top) == 0:
        return top, score
    rs = set(resume_skills(text))                  # ResumeMatch: + w x matched skills / (job skills + 2)
    best = score.max()
    new = np.array([score[k] / best + W_SKILL * len(E['skill_sets'][i] & rs) / (len(E['skill_sets'][i]) + 2)
                    for k, i in enumerate(top)])
    order = np.argsort(-new)
    return top[order], new[order]


def skill_gap(E, ids, have_skills, good=50, top=6):
    J, sets = E['jobs'], [E['skill_sets'][i] for i in ids]
    have = set(have_skills)

    def n_good(h):
        return sum(1 for js in sets if js and 100 * len(js & h) / len(js) >= good)

    base = n_good(have)
    missing = Counter(s for js in sets for s in js - have if s not in NOT_LEARNABLE)
    sal = J['normalized_salary'].values[ids]
    rows = []
    for skill, n_ask in missing.most_common(15):
        has = np.array([skill in js for js in sets])
        a, b = sal[has], sal[~has]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        pay = f"${np.median(a) / 1000:,.0f}K vs ${np.median(b) / 1000:,.0f}K" if len(a) >= 5 and len(b) >= 5 else 'not enough data'
        rows.append({'Skill to learn': skill, 'Asked by (of your top jobs)': n_ask,
                     'New 50%+ matches': n_good(have | {skill}) - base,
                     'Median pay: jobs asking vs not': pay})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(['New 50%+ matches', 'Asked by (of your top jobs)'], ascending=False).head(top)
    return base, len(sets), df.reset_index(drop=True)


def extract_text(upload):
    if upload is None:
        return ''
    data = upload.getvalue()
    name = upload.name.lower()
    if name.endswith('.pdf'):
        from pypdf import PdfReader
        return '\n'.join(p.extract_text() or '' for p in PdfReader(io.BytesIO(data)).pages)
    if name.endswith('.docx'):
        from docx import Document
        return '\n'.join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    return data.decode('utf-8', errors='replace')



# ---------------------------------------------------------------- live jobs (Adzuna API, beta)
ADZUNA_URL = 'https://api.adzuna.com/v1/api/jobs/us/search/{page}'
_TAG = re.compile(r'<[^>]+>')


def adzuna_keys():
    try:
        return st.secrets['ADZUNA_APP_ID'], st.secrets['ADZUNA_APP_KEY']
    except Exception:
        return os.environ.get('ADZUNA_APP_ID'), os.environ.get('ADZUNA_APP_KEY')


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_live(what, where, days, pages=1):
    """Up to 50 US postings from the last `days` days, newest first. One API call per new search;
    the same search is reused for 6 hours (the free Adzuna test plan has only a few calls)."""
    fake = os.environ.get('RESUMEMATCH_FAKE_LIVE')        # test file instead of the API
    if fake:
        return json.loads(Path(fake).read_text())
    app_id, app_key = adzuna_keys()
    out = []
    for page in range(1, pages + 1):
        params = {'app_id': app_id, 'app_key': app_key, 'results_per_page': 50, 'what': what,
                  'max_days_old': days, 'sort_by': 'date', 'content-type': 'application/json'}
        if where:
            params['where'] = where
        req = urllib.request.Request(ADZUNA_URL.format(page=page) + '?' + urllib.parse.urlencode(params),
                                     headers={'Accept': 'application/json', 'User-Agent': 'ResumeMatch-CS547'})
        with urllib.request.urlopen(req, timeout=20) as r:
            res = json.load(r).get('results', [])
        out += res
        if len(res) < 50:
            break
    return out


def _ago(iso):
    try:
        h = (datetime.now(timezone.utc) - datetime.fromisoformat(iso.replace('Z', '+00:00'))).total_seconds() / 3600
    except Exception:
        return ''
    return f'{max(1, int(h))} hours ago' if h < 48 else f'{int(h // 24)} days ago'


def rank_live(E, query, my_skills, raw):
    """Same engine on live postings: dense max-sim over resume pieces + w x skill share, reposts merged."""
    rows, seen = [], {}
    for r in raw:
        desc = _TAG.sub(' ', r.get('description') or '').strip()
        title = _TAG.sub('', r.get('title') or '').strip()
        comp = (r.get('company') or {}).get('display_name', '')
        key = (comp.lower(), ' '.join(re.findall(r'[a-z0-9]+', title.lower())))
        if key in seen:                                  # same company + same title = repost
            rows[seen[key]]['copies'] += 1
            continue
        seen[key] = len(rows)
        text = title + '. ' + desc
        rows.append(dict(title=title, company=comp, location=(r.get('location') or {}).get('display_name', ''),
                         created=r.get('created', ''), url=r.get('redirect_url', ''), text=text, desc=desc,
                         salary=r.get('salary_min'), salary_pred=str(r.get('salary_is_predicted')) == '1', copies=1,
                         skills=refine_skills(extract_skills(text), text), **detect_eligibility(desc)))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    emb = E['model'].encode(df['text'].tolist(), normalize_embeddings=True).astype(np.float32)
    w = query.split()
    pieces = [' '.join(w[i:i + 200]) for i in range(0, max(len(w), 1), 200)][:8]
    q = E['model'].encode([QUERY_PREFIX + p for p in pieces], normalize_embeddings=True).astype(np.float32)
    dense = (emb @ q.T).max(axis=1)
    rs = set(my_skills)
    share = np.array([len(set(s) & rs) / (len(s) + 2) for s in df['skills']])
    df['score'] = dense / (dense.max() or 1) + W_SKILL * share
    return df.sort_values('score', ascending=False).reset_index(drop=True)


MIN_LIVE_SKILLS = 3   # below this, a match % from a short snippet is misleading, so we don't show one


def show_live(E, query, my_skills, what, where, days, count, f_visa, f_clear, use_years, my_years):
    if not all(adzuna_keys()) and not os.environ.get('RESUMEMATCH_FAKE_LIVE'):
        st.warning('Live jobs need a free Adzuna API key. Add ADZUNA_APP_ID and ADZUNA_APP_KEY in the app settings (Secrets).')
        return
    if not what.strip():
        st.error('For live jobs, type a job title in "Add skills or a job title" (for example: data analyst).')
        return
    try:
        with st.spinner(f'Getting jobs posted in the last {days} day(s) and matching them to your resume…'):
            what_clean = ' '.join(re.sub(r'[^A-Za-z0-9+#. ]', ' ', what).split())
            raw = fetch_live(what_clean, where.strip(), days)
            df = rank_live(E, query, my_skills, raw)
    except Exception as e:
        st.error(f'Could not reach the live job source right now ({type(e).__name__}). Try again, or switch back to the research dataset.')
        return
    st.caption('🟢 **Live (beta):** US postings from the last few days via the Adzuna job search API. '
               'Adzuna only shares a short part of each description, so skills and eligibility flags are checked '
               'on that short text and can miss things. Open the posting to read the full requirements. '
               'Not part of our measured accuracy results. Jobs by [Adzuna](https://www.adzuna.com).')
    if df.empty:
        st.info('No live postings found. Live search needs every word of your title in the job, so use a short title '
                '(for example "marketing intern" instead of "Marketing & Brand Development Intern"), '
                'leave the location empty, or choose 7 days.')
        return
    keep = np.ones(len(df), bool)
    if f_visa:
        keep &= ~df['no_sponsorship'].values
    if f_clear:
        keep &= ~(df['needs_clearance'].values | df['us_citizen_only'].values)
    if use_years:
        y = pd.to_numeric(df['min_years'], errors='coerce').values
        keep &= np.isnan(y) | (y <= my_years)
    st.success(f'Found **{len(raw)}** fresh postings ({len(raw) - len(df)} reposts merged); '
               f'your filters removed **{int((~keep).sum())}**.', icon='🟢')
    for r, (_, j) in enumerate(df[keep].head(count).iterrows(), start=1):
        pct, matched, missing = explain_match(my_skills, j['skills'])
        with st.container(border=True):
            st.markdown(f"#### {r}. {j['title']}")
            st.caption(f"{j['company']} · {j['location']} · 🕒 posted {_ago(j['created'])}")
            b = []
            if j['no_sponsorship']: b.append(('b-bad', '🚫 No visa sponsorship'))
            if j['offers_sponsorship']: b.append(('b-ok', '✅ Sponsors visas'))
            if j['needs_clearance']: b.append(('b-bad', '🔒 Security clearance'))
            if j['us_citizen_only']: b.append(('b-bad', '🇺🇸 US citizens only'))
            if j['min_years'] == j['min_years'] and j['min_years'] is not None:
                b.append(('b-warn', f"🕒 {int(j['min_years'])}+ years"))
            if j['copies'] > 1: b.append(('b-info', f"🔁 Posted {j['copies']}x"))
            if j['salary'] and j['salary'] == j['salary'] and not j['salary_pred']:   # skip Adzuna's own salary guesses
                b.append(('b-info', f"💲 ${j['salary'] / 1000:,.0f}K+"))
            if b:
                st.markdown(''.join(f'<span class="badge {c}">{t}</span>' for c, t in b), unsafe_allow_html=True)
            n_sk = len(j['skills'])
            if n_sk >= MIN_LIVE_SKILLS:
                st.progress(pct / 100, text=f'Skill match: {pct}% ({len(matched)} of {n_sk} skills in the short description)')
            elif n_sk:
                st.caption(f'Only {n_sk} skill{"s" if n_sk > 1 else ""} named in Adzuna\'s short description: too few '
                           'for a reliable match %. Open the full posting to see all requirements.')
            else:
                st.caption('No skills named in Adzuna\'s short description. Open the full posting to see the requirements.')
            if n_sk:
                c1, c2 = st.columns(2)
                c1.markdown('**✅ You have:** ' + (', '.join(matched) or '—'))
                c2.markdown('**➕ You are missing:** ' + (', '.join(missing[:8]) or '—'))
            with st.expander('📄 Short description (from Adzuna)'):
                st.write(j['desc'])
            if j['url']:
                st.link_button('↗ View full posting and apply', j['url'])


# ---------------------------------------------------------------- page
E = load_engine()
J = E['jobs']

with st.sidebar:
    st.header('🔎 Your search')
    source = st.radio('Job source', ['Research dataset (100K jobs, 2023–24)', "Today's jobs (live, beta)"],
                      help='The research dataset is what we evaluated. Live jobs come from the Adzuna job search API.')
    live_mode = source.startswith('Today')
    uploaded = st.file_uploader('Upload your resume', type=['pdf', 'docx', 'txt'])
    example = st.selectbox('…or try an example resume', ['(none)'] + list(E['samples']))
    extra = st.text_area('Add skills or a job title (optional)', placeholder='e.g. Python SQL data analyst', height=80)
    location = st.text_input('Location contains (optional)', placeholder='e.g. Boston, MA or Remote')
    days = st.select_slider('Posted within (days)', [1, 3, 7], value=7) if live_mode else 3
    st.subheader('Eligibility filters')
    f_visa = st.checkbox('I need visa sponsorship (hide "no sponsorship" jobs)')
    f_clear = st.checkbox('Hide jobs needing security clearance or US citizenship')
    use_years = st.checkbox('Hide jobs asking for more experience than I have')
    my_years = st.slider('My years of experience', 0, 15, 1, disabled=not use_years)
    f_repost = st.checkbox('Hide jobs reposted 3+ times', disabled=live_mode)
    st.subheader('Results')
    count = st.slider('Number of jobs', 5, 30, 10)
    method = st.selectbox('Ranking method (research dataset)', disabled=live_mode,
                          options=['Hybrid (BM25 + dense)', 'ResumeMatch (hybrid + skills)', 'BM25 (keywords)', 'Dense (meaning)'],
                          help='Hybrid ranked best in our test (nDCG@5 0.613 vs 0.515 for LinkedIn-style keyword search). '
                               'Every option still shows matched and missing skills.')
    run = st.button('✨ Find matching jobs', type='primary', use_container_width=True)

if not live_mode:
    m1, m2, m3 = st.columns(3)
    m1.metric('Unique jobs searched', f'{len(J):,}')
    m2.metric('Postings checked', f"{int(J['repost_count'].fillna(1).sum()):,}")
    m3.metric('Reposts merged', f"{int(J['repost_count'].fillna(1).sum()) - len(J):,}")
    st.caption('📅 **Data:** 123,782 LinkedIn job postings from 2023–2024 (public Kaggle dataset, used for this course project). '
               'These are past postings, so most are already closed: the original LinkedIn links will show "posted 2 years ago". '
               'The same search would work on a live job feed.')
else:
    st.caption("🟢 **Today's jobs (live, beta):** type a job title in the sidebar (for example: data analyst), then Find matching jobs.")

text = extract_text(uploaded)
if not text and example != '(none)':
    text = E['samples'][example]
query = (text + '\n' + extra).strip()

if run:
    st.session_state['searched'] = True
if not st.session_state.get('searched'):
    st.info('Upload a resume (or pick an example) in the sidebar, choose your filters, then **Find matching jobs**.', icon='💡')
    st.markdown('**What you get for every job:** a match % with the skills you have and are missing, '
                'flags for *no visa sponsorship*, *security clearance / US citizens only* and *years of experience* '
                '(with the sentence from the posting as proof), and a warning when the same job was posted many times.')
    st.stop()
if not query:
    st.error('Please upload a resume, pick an example, or type some skills.')
    st.stop()

if live_mode:
    my_skills = resume_skills(query)
    st.markdown('**Skills found in your resume:** ' +
                (''.join(f'<span class="chip">{s}</span>' for s in my_skills) or 'none detected'), unsafe_allow_html=True)
    show_live(E, query, my_skills, extra, location, days, count, f_visa, f_clear, use_years, my_years)
    st.stop()

with st.spinner('Searching 100K jobs…'):
    loc_mask = np.ones(len(J), bool)
    if location.strip():
        loc_mask = np.char.find(E['loc'], location.strip().lower()) >= 0
    elig = np.ones(len(J), bool)
    if f_visa:
        elig &= ~J['no_sponsorship'].values
    if f_clear:
        elig &= ~(J['needs_clearance'].values | J['us_citizen_only'].values)
    if use_years:
        y = J['min_years'].values
        elig &= np.isnan(y) | (y <= my_years)
    if f_repost:
        elig &= ~(J['repost_count'].fillna(1).values >= 3)
    ids, scores = rank(E, query, loc_mask & elig, method)
    my_skills = resume_skills(query)

if location.strip() and not loc_mask.any():
    st.warning('No jobs found with that location. Try a city name like "Boston" or a state like "MA".')
    st.stop()

if any([f_visa, f_clear, use_years, f_repost]):
    plain, _ = rank(E, query, loc_mask, method, n=60)
    hidden = int((~elig[plain]).sum())
    st.success(f'Your filters removed **{hidden} of the top {len(plain)}** jobs you would otherwise have had to read.', icon='🛂')

st.markdown('**Skills found in your resume:** ' +
            (''.join(f'<span class="chip">{s}</span>' for s in my_skills) or 'none detected'),
            unsafe_allow_html=True)

tab_jobs, tab_gap = st.tabs([f'🎯 Top {count} jobs', '📈 Skill-gap advisor'])

with tab_jobs:
    st.caption('Ranking shows how well the text matches, not your chance of being hired.')
    if len(ids) == 0:
        st.info('No jobs left after your filters. Try turning one off.')
    for r, i in enumerate(ids[:count], start=1):
        j = J.iloc[i]
        pct, matched, missing = explain_match(my_skills, j['skills'])
        n_sk = len(j['skills'])
        with st.container(border=True):
            st.markdown(f"#### {r}. {j['title']}")
            loc_txt = str(j['location'] or '')
            if j['n_locations'] > 1:
                loc_txt += f" (+{int(j['n_locations']) - 1} more locations)"
            st.caption(f"{j['company_name']} · {loc_txt}")
            b = []
            if j['no_sponsorship']: b.append(('b-bad', '🚫 No visa sponsorship'))
            if j['offers_sponsorship']: b.append(('b-ok', '✅ Sponsors visas'))
            if j['needs_clearance']: b.append(('b-bad', '🔒 Security clearance'))
            if j['us_citizen_only']: b.append(('b-bad', '🇺🇸 US citizens only'))
            if j['min_years'] == j['min_years']: b.append(('b-warn', f"🕒 {int(j['min_years'])}+ years"))
            rc_ = int(j['repost_count']) if j['repost_count'] == j['repost_count'] else 1
            if rc_ > 1: b.append(('b-warn' if rc_ >= 3 else 'b-info', f'🔁 Posted {rc_}x'))
            if j['normalized_salary'] == j['normalized_salary']: b.append(('b-info', f"💲 ${j['normalized_salary'] / 1000:,.0f}K/yr"))
            if b:
                st.markdown(''.join(f'<span class="badge {c}">{t}</span>' for c, t in b), unsafe_allow_html=True)
            if n_sk:
                st.progress(pct / 100, text=f'Skill match: {pct}% ({len(matched)} of {n_sk} skills this job lists)')
            c1, c2 = st.columns(2)
            c1.markdown('**✅ You have:** ' + (', '.join(matched) or '—'))
            c2.markdown('**➕ You are missing:** ' + (', '.join(missing[:8]) or '—'))
            proofs = [(lbl, j[col]) for lbl, col in [('Visa sponsorship', 'sponsorship_evidence'),
                                                    ('Clearance / citizenship', 'clearance_evidence'),
                                                    ('Experience', 'years_evidence')] if isinstance(j[col], str)]
            if proofs:
                with st.expander('🛡️ Why these flags? (sentences from the posting)'):
                    for lbl, txt in proofs:
                        st.markdown(f'**{lbl}:** “{txt}”')
                    st.caption('Automated text detection, not legal advice. No flag does not guarantee eligibility.')
            with st.expander('📄 Job description'):
                st.write(str(j['description']) + ('…' if len(str(j['description'])) >= 3000 else ''))
            if isinstance(j['job_posting_url'], str) and j['job_posting_url'].startswith('http'):
                st.link_button('↗ Original posting (2023–24, may be closed)', j['job_posting_url'])

with tab_gap:
    if not my_skills:
        st.info('No skills found in your input, so the skill-gap advisor has nothing to compare.')
    else:
        base, n_jobs, gap = skill_gap(E, ids[:200], my_skills)
        st.markdown(f'You are a **50%+ skill match for {base} of your top {n_jobs} jobs.** '
                    'Learning one of these skills would raise that number the most:')
        if len(gap):
            st.dataframe(gap, hide_index=True, use_container_width=True)
            st.caption('Pay compares jobs that ask for the skill with jobs that don\'t, among your top matches. '
                       'It shows a correlation, not a promise that the skill raises your pay.')
        else:
            st.info('No missing skills found among your top jobs.')
