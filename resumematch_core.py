"""ResumeMatch core: everything built so far in one file.

In Colab:
    import sys; sys.path.append('/content/drive/MyDrive/IR_PROJECT')
    from resumematch_core import *
    load('/content/drive/MyDrive/IR_PROJECT')     # ~2 minutes: loads data, BM25, embeddings, model
    show_explained(resumematch, resume_text)
"""
import os
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

jobs = None      # set by load()
resumes = None
model = None
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '

# ============================================================== BM25
STOP = set("""a about above after again all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have
having he her here him his how i if in into is it its just me more most my no nor not now of off on once
only or other our out over own same she should so some such than that the their them then there these they
this those through to too under until up very was we were what when where which while who whom why will
with would you your within across per via""".split())


def tokenize(text):
    words = re.findall(r"[a-z0-9][a-z0-9+#.]*[a-z0-9+#]|[a-z0-9]", text.lower())
    return [w for w in words if w not in STOP and (len(w) > 1 or w in ('c', 'r'))]


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, texts):
        self.vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, min_df=2)
        tf = self.vec.fit_transform(texts).tocsr().astype(np.float32)
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        norm = self.k1 * (1 - self.b + self.b * doc_len / doc_len.mean())
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        tf.data = (tf.data * (self.k1 + 1) / (tf.data + norm[rows]) * idf[tf.indices]).astype(np.float32)
        self.W = tf
        print(f"BM25 ready: {n_docs:,} jobs, {tf.shape[1]:,} words")
        return self

    def search(self, query, k=10):
        q = self.vec.transform([query]).astype(np.float32)
        q.data = q.data * 9 / (8 + q.data)
        scores = np.asarray((self.W @ q.T).todense()).ravel()
        top = np.argsort(-scores)[:k * 5]
        return top[scores[top] > 0], scores


# ============================================================== Dense (embeddings + FAISS, max-sim)
def job_text(row, max_words=350):
    return ' '.join((row['title'] + '. ' + row['description']).split()[:max_words])


def embed_jobs(path, chunk=10000):
    """Embeds all jobs in chunks saved to Drive; loads chunks that already exist."""
    os.makedirs(path, exist_ok=True)
    texts = None
    parts = []
    for start in range(0, len(jobs), chunk):
        f = f'{path}/emb_{start:06d}.npy'
        if os.path.exists(f):
            parts.append(np.load(f)); continue
        if texts is None:
            texts = jobs.apply(job_text, axis=1).tolist()
        t = time.time()
        e = model.encode(texts[start:start + chunk], batch_size=128, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        np.save(f, e); parts.append(e)
        print(f'  jobs {start:,}-{start + len(e):,} done in {time.time() - t:.0f}s')
    return np.vstack(parts)


class DenseMax:
    """Each ~200-word piece of the resume searches separately; each job keeps its best score."""
    def __init__(self, emb):
        import faiss
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)
        print(f'FAISS ready: {self.index.ntotal:,} jobs')

    def search(self, query, k=10, words=200, per_piece=100):
        w = query.split()
        pieces = [' '.join(w[i:i + words]) for i in range(0, max(len(w), 1), words)]
        q = model.encode([QUERY_PREFIX + p for p in pieces], normalize_embeddings=True).astype(np.float32)
        scores, ids = self.index.search(q, max(per_piece, k * 5))
        best = {}
        for row_s, row_i in zip(scores, ids):
            for s, i in zip(row_s, row_i):
                if s > best.get(i, -1):
                    best[i] = s
        top = np.array(sorted(best, key=best.get, reverse=True)[:k * 5])
        full = np.zeros(self.index.ntotal, dtype=np.float32)
        full[top] = [best[i] for i in top]
        return top, full


# ============================================================== Hybrid (Reciprocal Rank Fusion)
class Hybrid:
    def __init__(self, bm25, dense, depth=100, c=60):
        self.bm25, self.dense, self.depth, self.c = bm25, dense, depth, c

    def search(self, query, k=10):
        depth = max(self.depth, k * 5)
        b_ids, _ = self.bm25.search(query, depth // 5)
        d_ids, _ = self.dense.search(query, depth // 5)
        fused = {}
        for ids in (b_ids, d_ids):
            for rank, i in enumerate(ids):
                fused[i] = fused.get(i, 0) + 1 / (self.c + rank + 1)
        top = np.array(sorted(fused, key=fused.get, reverse=True)[:k * 5])
        full = np.zeros(len(jobs), dtype=np.float32)
        full[top] = [fused[i] * 1000 for i in top]
        return top, full


# ============================================================== Skills
SKILLS = {
    'python': [], 'java': [], 'javascript': ['js'], 'typescript': [], 'c++': [], 'c#': ['c sharp'],
    'sql': [], 'r programming': ['r language', 'rstudio'], 'scala': [], 'golang': [], 'php': [], 'ruby': [],
    'kotlin': [], 'matlab': [], 'sas': [], 'spss': [], 'stata': [], 'vba': [], 'bash': ['shell scripting'],
    'html': [], 'css': [], 'react': ['react.js', 'reactjs', 'react native'], 'angular': [], 'vue': ['vue.js'], 'node.js': ['nodejs'],
    'django': [], 'flask': [], 'spring boot': [], '.net': ['dotnet', 'asp.net'], 'rest api': ['rest apis', 'restful'],
    'graphql': [], 'microservices': [], 'git': ['github', 'gitlab'], 'linux': ['unix', 'red hat', 'rhel'],
    'windows server': [], 'aws': ['amazon web services'], 'azure': ['microsoft azure'], 'gcp': ['google cloud'],
    'docker': [], 'kubernetes': ['k8s'], 'terraform': [], 'ansible': [], 'jenkins': [], 'ci/cd': ['continuous integration'],
    'devops': [], 'mysql': [], 'postgresql': ['postgres'], 'oracle': [], 'mongodb': [], 'nosql': [], 'redis': [],
    'snowflake': [], 'databricks': [], 'spark': ['pyspark', 'apache spark'], 'hadoop': [], 'kafka': [], 'airflow': [],
    'etl': [], 'data warehouse': ['data warehousing'], 'data modeling': ['data modelling'], 'machine learning': [],
    'deep learning': [], 'nlp': ['natural language processing'], 'computer vision': [], 'tensorflow': [], 'pytorch': [],
    'scikit-learn': ['sklearn'], 'pandas': [], 'numpy': [], 'statistics': ['statistical analysis'], 'data analysis': ['data analytics'],
    'data visualization': [], 'tableau': [], 'power bi': ['powerbi'], 'looker': [], 'excel': ['ms excel', 'microsoft excel', 'advanced excel'],
    'a/b testing': [], 'generative ai': ['llm', 'large language models'],
    'cybersecurity': ['cyber security', 'information security'], 'information assurance': [], 'nist': [],
    'risk assessment': ['risk management'], 'siem': [], 'splunk': [], 'firewalls': ['firewall'], 'vpn': [],
    'penetration testing': [], 'vulnerability management': ['vulnerability assessment'], 'incident response': [],
    'active directory': [], 'networking': ['network administration'], 'tcp/ip': [], 'cisco': [], 'vmware': ['virtualization'],
    'help desk': ['helpdesk', 'technical support', 'desktop support'], 'itil': [], 'servicenow': [], 'sharepoint': [],
    'office 365': ['microsoft 365', 'o365'], 'security clearance': ['secret clearance', 'top secret', 'ts/sci'],
    'qa testing': ['quality assurance testing', 'test automation'], 'selenium': [], 'agile': [], 'scrum': [], 'jira': [],
    'sap': [], 'salesforce': [], 'peoplesoft': [], 'workday': [], 'erp': [],
    'adobe photoshop': ['photoshop'], 'adobe illustrator': ['illustrator'], 'indesign': [], 'figma': [], 'adobe xd': [],
    'ui/ux design': ['ux design', 'ui design', 'user experience'], 'graphic design': [], 'video editing': [],
    'autocad': [], 'solidworks': [], 'revit': [], 'cad': [], 'social media': ['social media marketing'],
    'seo': ['search engine optimization'], 'sem': ['google ads', 'ppc'], 'google analytics': [], 'content marketing': [],
    'copywriting': [], 'email marketing': [], 'digital marketing': [], 'brand management': ['branding'],
    'public relations': ['media relations'], 'market research': [], 'hubspot': [], 'wordpress': [],
    'accounting': [], 'gaap': [], 'ifrs': [], 'accounts payable': [], 'accounts receivable': [], 'general ledger': [],
    'reconciliation': ['reconciliations', 'account reconciliation'], 'financial reporting': [], 'financial analysis': [],
    'financial modeling': ['financial modelling'], 'budgeting': ['budget management'], 'forecasting': [], 'auditing': ['audits'],
    'tax preparation': ['tax returns', 'tax compliance'], 'payroll': [], 'quickbooks': [], 'cpa': [], 'cfa': [], 'bookkeeping': [],
    'banking': [], 'lending': ['loan processing', 'underwriting'], 'credit analysis': [],
    'investment analysis': ['investment management', 'portfolio management', 'equity research'],
    'regulatory compliance': ['compliance monitoring', 'compliance audits', 'compliance reporting'],
    'anti-money laundering': ['aml', 'kyc'], 'project management': [], 'pmp': [], 'program management': [],
    'business analysis': [], 'stakeholder management': [], 'process improvement': ['lean six sigma', 'six sigma'],
    'supply chain': [], 'procurement': ['purchasing'], 'inventory management': ['inventory'], 'logistics': [],
    'vendor management': [], 'contract management': ['contract negotiation'], 'operations management': [],
    'strategic planning': [], 'business development': [], 'consulting': [],
    'sales': [], 'b2b sales': [], 'lead generation': [], 'account management': [], 'crm': [], 'negotiation': [],
    'cold calling': [], 'customer service': ['customer support'], 'retail': [], 'merchandising': [], 'cash handling': ['pos'],
    'talent acquisition': ['full-cycle recruiting', 'full cycle recruiting', 'candidate sourcing', 'sourcing candidates',
                           'recruiting experience', 'recruitment experience'],
    'onboarding': [], 'employee relations': [], 'hris': [], 'benefits administration': [],
    'compensation analysis': ['compensation and benefits', 'compensation planning', 'compensation programs'],
    'performance management': [], 'training and development': [], 'labor law': ['employment law', 'flsa'], 'adp': [],
    'patient care': [], 'nursing': [], 'registered nurse': ['rn', 'rn license'], 'cna': ['certified nursing assistant'],
    'bls': ['basic life support'], 'acls': [], 'cpr': [], 'emr': ['ehr', 'electronic health records', 'epic systems', 'epic emr'],
    'medication administration': [], 'phlebotomy': [], 'vital signs': [], 'medical terminology': [], 'hipaa': [],
    'medical billing': ['medical coding', 'icd-10'], 'pharmacy': [], 'physical therapy': [], 'mental health': ['behavioral health'],
    'case management': [], 'home health': [],
    'teaching': ['classroom management'], 'curriculum development': ['lesson planning'], 'special education': [],
    'tutoring': [], 'early childhood education': [],
    'legal research': [], 'litigation': [], 'contract drafting': [], 'paralegal': [], 'case law': [],
    'food preparation': ['food prep'], 'food safety': ['servsafe'], 'menu planning': [], 'catering': [], 'baking': [],
    'culinary arts': ['culinary'], 'kitchen management': [], 'hospitality': [], 'front desk': [], 'event planning': [],
    'construction management': [], 'blueprint reading': ['blueprints'], 'osha': [], 'carpentry': [], 'electrical': [],
    'plumbing': [], 'hvac': [], 'welding': [], 'mechanical engineering': [], 'electrical engineering': [],
    'civil engineering': [], 'plc': [], 'quality control': ['quality assurance'], 'manufacturing': [],
    'forklift': [], 'cdl': ["commercial driver's license"], 'preventive maintenance': [],
    'faa regulations': ['faa'], 'aircraft maintenance': [], 'agronomy': [], 'personal training': [],
    'automotive repair': ['ase certified'],
    'spanish': [], 'bilingual': [], 'french': [], 'mandarin': [],
}
# industries, not skills: never suggested as "learn next"
NOT_LEARNABLE = {'manufacturing', 'retail', 'hospitality', 'banking', 'consulting', 'sales', 'customer service',
                 'electrical', 'nursing', 'teaching', 'bilingual', 'security clearance'}

_alias = {a: c for c, alts in SKILLS.items() for a in [c] + alts}
CASE_SENSITIVE = {'Excel': 'excel', 'EXCEL': 'excel', 'React': 'react', 'Spark': 'spark',
                  'Oracle': 'oracle', 'ORACLE': 'oracle', 'POS': 'cash handling'}
for _w in CASE_SENSITIVE:
    _alias.pop(_w.lower(), None)
SKILL_RE = re.compile(r'(?<![a-z0-9])(' + '|'.join(re.escape(a) for a in sorted(_alias, key=len, reverse=True))
                      + r')(?![a-z0-9+#])')
CASE_RE = re.compile(r'(?<![A-Za-z0-9])(' + '|'.join(CASE_SENSITIVE) + r')(?![A-Za-z0-9])')


def extract_skills(text):
    found = {_alias[m] for m in SKILL_RE.findall(text.lower())}
    found |= {CASE_SENSITIVE[m] for m in CASE_RE.findall(text)}
    return sorted(found)


# "emr" is also Amazon EMR (big data): only count the medical-records meaning in healthcare text
_HEALTH = re.compile(r'\b(?:patients?|clinical|clinics?|hospitals?|medical|health\s?care|nurs\w*|physicians?|ehr|epic|charting)\b', re.I)
# knowing the left skill means you can do the right one (used for resumes only)
IMPLIED = {'tableau': 'data visualization', 'power bi': 'data visualization', 'looker': 'data visualization',
           'pytorch': 'deep learning', 'tensorflow': 'deep learning', 'deep learning': 'machine learning',
           'scikit-learn': 'machine learning', 'nlp': 'machine learning', 'computer vision': 'machine learning',
           'mysql': 'sql', 'postgresql': 'sql', 'pandas': 'python', 'numpy': 'python', 'django': 'python',
           'flask': 'python', 'spring boot': 'java', 'react': 'javascript', 'angular': 'javascript',
           'vue': 'javascript', 'node.js': 'javascript', 'typescript': 'javascript',
           'registered nurse': 'nursing', 'quickbooks': 'bookkeeping'}


def refine_skills(skills, text, resume=False):
    """Fixes ambiguous matches; for a resume also adds skills implied by the ones found."""
    s = set(skills)
    if 'emr' in s and not _HEALTH.search(text):
        s.discard('emr')
    if resume:
        for _ in range(2):
            s |= {IMPLIED[k] for k in list(s) if k in IMPLIED}
    return sorted(s)


def resume_skills(text):
    return refine_skills(extract_skills(text), text, resume=True)


def explain_match(resume_skills, job_skills):
    r, j = set(resume_skills), set(job_skills)
    matched, missing = sorted(j & r), sorted(j - r)
    pct = round(100 * len(matched) / len(j)) if j else 0
    return pct, matched, missing


# ============================================================== Our method: skill-aware re-ranking
class SkillRerank:
    def __init__(self, base, w=0.3, candidates=100, smooth=2):
        self.base, self.w, self.candidates, self.smooth = base, w, candidates, smooth

    def search(self, query, k=10):
        top, full = self.base.search(query, max(self.candidates, k * 5) // 5)
        rs = set(resume_skills(query))
        best = full[top].max() or 1
        new = {}
        for i in top:
            js = set(jobs.at[i, 'skills'])
            new[i] = full[i] / best + self.w * len(js & rs) / (len(js) + self.smooth)
        order = np.array(sorted(new, key=new.get, reverse=True))
        out = np.zeros(len(jobs), dtype=np.float32)
        out[order] = [new[i] for i in order]
        return order, out


# ============================================================== Eligibility detectors
def _rx(*parts):
    return re.compile('|'.join(parts), re.IGNORECASE)


NO_SPONSOR = _rx(
    r"\b(?:not|unable to|cannot|can't|won't|will not|do not|does not|don't|is not able to)\s+(?:\w+\s+){0,4}?sponsor",
    r"\bno\s+(?:\w+\s+){0,2}?(?:visa\s+|h-?1b\s+|employment\s+)?sponsorship",
    r"\bsponsorship\s+(?:is\s+|will\s+)?(?:not|un)\s*(?:available|offered|provided|possible|be\s+provided)",
    r"\bwithout\s+(?:the\s+)?(?:need\s+for\s+|requiring\s+)?(?:\w+\s+){0,4}?sponsorship",
    r"\bnot\s+(?:\w+\s+){0,2}?(?:accepting|considering)\s+(?:\w+\s+){0,3}?(?:h-?1b|visa|opt|cpt)",
    r"\b(?:h-?1b|opt|cpt|ead)\s+(?:\w+\s+){0,3}?(?:not|cannot|unable)\b",
)
YES_SPONSOR = _rx(
    r"\b(?:will|can|may|able to|happy to|willing to)\s+(?:\w+\s+){0,2}?sponsor",
    r"\b(?:visa|h-?1b)\s+sponsorship\s+(?:is\s+)?(?:available|offered|provided)",
    r"\bsponsorship\s+(?:is\s+)?(?:available|offered|provided)",
)
CLEARANCE = _rx(
    r"\b(?:top\s+secret|ts\s*/\s*sci|ts-sci|secret|public\s+trust|security|government|dod|doe|q|l)\s+clearance\b",
    r"\bclearance\s+(?:is\s+)?required\b",
    r"\b(?:active|current|existing|obtain|maintain)\s+(?:\w+\s+){0,3}?clearance\b",
)
CITIZEN = _rx(
    r"\b(?:must\s+be|requires?|required\s+to\s+be|only)\s+(?:a\s+)?(?:us|u\.s\.|united\s+states)\s+citizens?\b",
    r"\b(?:us|u\.s\.|united\s+states)\s+citizen(?:ship)?\s+(?:is\s+)?(?:required|only|needed|mandatory)",
    r"\b(?:us|u\.s\.)\s+persons?\s+only\b",
    r"\bcitizenship\s+(?:is\s+)?required\b",
    r"\bitar\b",
)
WORDNUM = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
           'nine': 9, 'ten': 10, 'twelve': 12, 'fifteen': 15}
_N = r"(\d{1,2}|" + '|'.join(WORDNUM) + r")"
YEARS = re.compile(
    r"\b(?:minimum\s+(?:of\s+)?|at\s+least\s+|over\s+|more\s+than\s+)?" + _N +
    r"\s*\+?\s*(?:\(\w+\)\s*)?(?:(?:-|–|to)\s*" + _N + r"\s*\+?\s*)?(?:plus\s+)?years?['’]?\s*(?:of\s+)?(?:[\w-]+\s+){0,5}?experience",
    re.IGNORECASE)
_SENT = re.compile(r'(?<![A-Z]\.[A-Z]\.)(?<=[.!?;])\s+|\s*•\s*')


def _snippet(pattern, sentences, reject=None):
    """Short text around the first match that is not rejected (rejected = negated or not a real requirement)."""
    for s in sentences:
        for m in pattern.finditer(s):
            if reject and reject(s, m):
                continue
            start, end = max(0, m.start() - 70), min(len(s), m.end() + 70)
            return ('…' if start > 0 else '') + s[start:end].strip() + ('…' if end < len(s) else '')
    return None


# form fields like "Visa Sponsorship Available: Yes" (the "No" before it belongs to the previous field)
_SPONSOR_FIELD_YES = re.compile(r'\s*available\s*:?\s*yes\b', re.I)
YES_SPONSOR = re.compile(YES_SPONSOR.pattern + r'|\bsponsorship\s+available\s*:?\s*yes\b', re.I)
# "Clearance Required: None", "Security Clearance Required: N/A", "Minimum Clearance Required to Start: None"
_CLEAR_NONE_AFTER = re.compile(r'\s*(?:(?:is\s+)?required)?(?:\s+to\s+start)?\s*:?\s*(?:none|n/a|not\s+(?:required|applicable))', re.I)
_NEG_BEFORE = re.compile(r'(?:\bno\s+$|\b(?:not|do\s+not|does\s+not|don\'t|without|never)\s+(?:\w+\s+){0,3}$)', re.I)
_NOT_SECURITY = re.compile(r'fingerprint|medical|tb\b|health|credit|clearance\s+card', re.I)


def _reject_sponsor_no(s, m):
    return bool(_SPONSOR_FIELD_YES.match(s, m.end()))


def _reject_clearance(s, m):
    after = s[m.end():m.end() + 45]
    before = s[max(0, m.start() - 40):m.start()]
    return bool(_CLEAR_NONE_AFTER.match(after) or _NEG_BEFORE.search(before)
                or _NOT_SECURITY.search(s[max(0, m.start() - 20):m.end() + 6]))


def detect_eligibility(text):
    sents = [s for s in _SENT.split(text) if s]
    out = {}
    no_s = _snippet(NO_SPONSOR, sents, _reject_sponsor_no)
    yes_s = _snippet(YES_SPONSOR, sents)
    out['no_sponsorship'] = no_s is not None
    out['offers_sponsorship'] = yes_s is not None and no_s is None
    out['sponsorship_evidence'] = no_s or yes_s
    clr = _snippet(CLEARANCE, sents, _reject_clearance)
    cit = _snippet(CITIZEN, sents, lambda s, m: bool(_NEG_BEFORE.search(s[max(0, m.start() - 40):m.start()])))
    out['needs_clearance'] = clr is not None
    out['us_citizen_only'] = cit is not None
    out['clearance_evidence'] = clr or cit
    best, ev = None, None
    for s in sents:
        if re.search(r'not\s+required|in\s+lieu\s+of', s, re.I):
            continue                                   # "1+ year preferred but not required", education substitutes
        for m in YEARS.finditer(s):
            n = m.group(1).lower()
            n = WORDNUM.get(n, None) or int(n)
            if 0 < n <= 20 and (best is None or n > best):
                best, ev = n, _snippet(YEARS, [s])     # evidence = the sentence that gave the number
    out['min_years'] = best
    out['years_evidence'] = ev
    return out


# ============================================================== Repost / near-duplicate detection
_WORD = re.compile(r'[a-z0-9]+')
_NPERM, _BANDS = 128, 32                     # 32 bands x 4 rows: pairs above ~0.5 similarity get checked
_rng = np.random.default_rng(42)
_A = (_rng.integers(1, 2**63, _NPERM, dtype=np.uint64) | np.uint64(1))
_B = _rng.integers(0, 2**63, _NPERM, dtype=np.uint64)
_MIX = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
                 0x27D4EB2F165667C5, 0xFF51AFD7ED558CCD], dtype=np.uint64)


def _signature(text, vocab, n=5):
    """MinHash signature of a description: 128 numbers that summarise its set of 5-word shingles."""
    ids = np.fromiter((vocab.setdefault(w, len(vocab) + 1) for w in _WORD.findall(text.lower())), dtype=np.uint64)
    if len(ids) < n:
        ids = np.concatenate([ids, np.zeros(n - len(ids), dtype=np.uint64)])
    k = len(ids) - n + 1
    with np.errstate(over='ignore'):
        sh = sum(ids[i:i + k] * _MIX[i] for i in range(n))             # one number per 5-word shingle
        sh = np.unique(sh)
        return ((sh[:, None] * _A + _B) >> np.uint64(16)).min(axis=0)  # 128 random "orderings", keep the min


def find_reposts(df, threshold=0.7):
    """Groups postings with the SAME company and the SAME title (ignoring case/punctuation)
    whose descriptions are >= threshold similar (estimated Jaccard of 5-word shingles).
    Same job in many cities counts as reposted; different titles never merge."""
    t0 = time.time()
    vocab = {}
    sigs = np.vstack([_signature(d, vocab) for d in df['description'].fillna('')])
    comp = (df['company_name'].fillna('?').str.lower() + '|' +
            df['title'].fillna('').map(lambda t: ' '.join(_WORD.findall(t.lower()))) + '|').values
    parent = np.arange(len(df))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rows = _NPERM // _BANDS
    n_checked = 0
    for b in range(_BANDS):
        band = sigs[:, b * rows:(b + 1) * rows]
        keys = pd.Series([c + band[i].tobytes().hex() for i, c in enumerate(comp)])
        for idx in keys.groupby(keys).indices.values():
            if len(idx) < 2:
                continue
            reps = []                             # compare each posting only to the group leaders in this bucket
            for i in idx:
                if reps:
                    r = np.array(reps)
                    n_checked += len(r)
                    sim = (sigs[r] == sigs[i]).mean(axis=1)
                    ok = r[sim >= threshold]
                    if len(ok):
                        parent[root(i)] = root(ok[0])
                        continue
                reps.append(i)
    groups = np.array([root(i) for i in range(len(df))])
    print(f"Repost check: {len(df):,} postings in {time.time() - t0:.0f}s, {n_checked:,} pairs compared")
    return groups


def add_repost_columns(df, groups, times=None):
    """repost_group, repost_count (how many times the same job appears), days_open (first to last listing)."""
    df = df.copy()
    df['repost_group'] = groups
    df['repost_count'] = df.groupby('repost_group')['job_id'].transform('count')
    if times is not None:
        t = df[['job_id']].merge(times, on='job_id', how='left')
        first = t['original_listed_time'].fillna(t['listed_time'])
        df['first_listed'] = pd.to_datetime(first.values, unit='ms')
        df['last_listed'] = pd.to_datetime(t['listed_time'].values, unit='ms')
        g = df.groupby('repost_group')
        df['days_open'] = (g['last_listed'].transform('max') - g['first_listed'].transform('min')).dt.days
    return df

def build_reposts(data_dir):
    """Run ONCE: finds reposted jobs and saves data_dir/reposts.parquet (about 2-4 minutes)."""
    groups = find_reposts(jobs)
    times = pd.read_csv(data_dir + '/postings.csv',
                        usecols=lambda c: c in ('job_id', 'original_listed_time', 'listed_time'))
    if 'original_listed_time' not in times:
        times['original_listed_time'] = times['listed_time']
    out = add_repost_columns(jobs[['job_id', 'company_name', 'location']], groups, times)
    out['n_locations'] = out.groupby('repost_group')['location'].transform('nunique')
    out = out.drop(columns=['company_name', 'location'])
    out.to_parquet(data_dir + '/reposts.parquet', index=False)
    _attach_reposts(out)
    return repost_report()


def _attach_reposts(rep):
    global jobs
    cols = [c for c in rep.columns if c != 'job_id']
    jobs = jobs.drop(columns=[c for c in cols if c in jobs]).merge(rep, on='job_id', how='left')
    globals()['jobs'] = jobs


def repost_report(top=10):
    """Summary numbers for the report/slides."""
    g = jobs.groupby('repost_group')
    sizes = g.size()
    multi = sizes[sizes > 1]
    print(f"{len(jobs):,} postings -> {len(sizes):,} unique jobs")
    print(f"{multi.sum():,} postings ({100 * multi.sum() / len(jobs):.1f}%) belong to {len(multi):,} jobs posted more than once")
    print(f"posted 3+ times: {(sizes >= 3).sum():,} jobs | largest group: {sizes.max()} postings")
    if 'days_open' in jobs:
        d = jobs.drop_duplicates('repost_group')['days_open'].dropna()
        print(f"jobs open 30+ days: {(d >= 30).sum():,} ({100 * (d >= 30).mean():.1f}%) | median days open: {d.median():.0f}")
    top_c = jobs[jobs['repost_count'] > 1].drop_duplicates('repost_group')['company_name'].value_counts().head(top)
    print("\nCompanies with the most reposted jobs:")
    return top_c.rename('reposted jobs').to_frame()


def repost_pairs_for_labeling(n=50, seed=0):
    """n random pairs the detector called 'same job', for hand-checking precision (fill is_repost with y/n)."""
    multi = jobs[jobs['repost_count'] > 1]
    groups = multi['repost_group'].drop_duplicates().sample(min(n, multi['repost_group'].nunique()), random_state=seed)
    rows = []
    for gid in groups:
        a, b = multi[multi['repost_group'] == gid].sample(2, random_state=seed).to_dict('records')
        rows.append({'job_a': a['job_id'], 'job_b': b['job_id'], 'company': a['company_name'],
                     'title_a': a['title'], 'title_b': b['title'], 'location_a': a['location'], 'location_b': b['location'],
                     'desc_a': a['description'][:300], 'desc_b': b['description'][:300], 'is_repost (y/n)': ''})
    return pd.DataFrame(rows)


def _posted_label(j):
    n = j.get('repost_count', j.get('times_posted', 1))
    n = 1 if n != n else int(n)
    days = j.get('days_open', None)
    parts = []
    if n > 1:
        parts.append(f"{n}x")
    if days == days and days is not None and days >= 30:
        parts.append(f"open {int(days)}d")
    return ', '.join(parts)


# ============================================================== Output tables
def _unique(res):
    key = 'repost_group' if 'repost_group' in res else 'dup_key'
    res = res.drop_duplicates(key).copy()
    res['n_loc'] = res.groupby(['company_name', 'title'])['location'].transform('nunique')
    if 'n_locations' in res:
        res['n_loc'] = np.maximum(res['n_loc'], res['n_locations'].fillna(1)).astype(int)
    return res.drop_duplicates(['company_name', 'title'])


def search(model_, resume_text, k=10, need_sponsorship=False, no_clearance=False, my_years=None):
    """Main search: ranked jobs with match explanation and eligibility flags (filters optional)."""
    filtering = need_sponsorship or no_clearance or my_years is not None
    top, _ = model_.search(resume_text, 60 if filtering else k * 2)
    res = jobs.iloc[top]
    n_before = len(res)
    if need_sponsorship:
        res = res[~res['no_sponsorship']]
    if no_clearance:
        res = res[~res['needs_clearance'] & ~res['us_citizen_only']]
    if my_years is not None:
        res = res[res['min_years'].isna() | (res['min_years'] <= my_years)]
    hidden = n_before - len(res)
    rs = resume_skills(resume_text)
    rows = []
    for _, j in _unique(res).head(k).iterrows():
        pct, matched, missing = explain_match(rs, j['skills'])
        n = len(j['skills'])
        flags = []
        if j['no_sponsorship']: flags.append('no sponsorship')
        if j['offers_sponsorship']: flags.append('sponsors visas')
        if j['needs_clearance']: flags.append('clearance')
        if j['us_citizen_only']: flags.append('US citizens only')
        if j['min_years'] == j['min_years']: flags.append(f"{int(j['min_years'])}+ yrs")
        if j.get('repost_count', 1) >= 3 or j.get('days_open', 0) >= 30: flags.append('reposted / old')
        loc = j['location'] + (f" (+{j['n_loc'] - 1} more)" if j['n_loc'] > 1 else '')
        rows.append({'title': j['title'][:40], 'company': j['company_name'][:22], 'location': loc[:28],
                     'match': f"{pct}%" if n >= 3 else f"{pct}% ({n} skill{'s' if n != 1 else ''})",
                     'flags': ', '.join(flags), 'you have': ', '.join(matched),
                     'you are missing': ', '.join(missing[:5]), 'posted': _posted_label(j)})
    if filtering:
        print(f"Hidden by your filters: {hidden} of the top {n_before} jobs")
    return pd.DataFrame(rows)


def show_explained(model_, resume_text, k=10):
    print("Skills found in resume:", ', '.join(resume_skills(resume_text)), "\n")
    return search(model_, resume_text, k)


def skill_gap(model_, resume_text, n_jobs=200, top=5, good_match=50, min_salary_jobs=5):
    rs = set(resume_skills(resume_text))
    ids, _ = model_.search(resume_text, n_jobs // 5)
    cand = jobs.iloc[ids].drop_duplicates('repost_group' if 'repost_group' in jobs else 'dup_key')
    skill_sets = [set(s) for s in cand['skills']]

    def n_good(have):
        return sum(1 for js in skill_sets if js and 100 * len(js & have) / len(js) >= good_match)

    base = n_good(rs)
    missing = Counter(s for js in skill_sets for s in js - rs if s not in NOT_LEARNABLE)
    rows = []
    for skill, n_ask in missing.most_common(15):
        has = cand['skills'].apply(lambda s: skill in s)
        with_s, without = cand[has]['normalized_salary'].dropna(), cand[~has]['normalized_salary'].dropna()
        if len(with_s) >= min_salary_jobs and len(without) >= min_salary_jobs:
            diff = with_s.median() - without.median()
            salary = f"{'+' if diff >= 0 else '-'}${abs(diff) / 1000:.0f}K"
        else:
            salary = 'not enough data'
        rows.append({'skill to learn': skill, f'asked by (of top {len(cand)})': n_ask,
                     f'new {good_match}%+ matches': n_good(rs | {skill}) - base,
                     'jobs asking for it pay (median)': salary})
    out = pd.DataFrame(rows).sort_values(f'new {good_match}%+ matches', ascending=False).head(top)
    print(f"You are a {good_match}%+ skill match for {base} of your top {len(cand)} jobs.")
    return out.reset_index(drop=True)


# ============================================================== Load everything
def load(data_dir, device=None):
    """Loads clean data, builds BM25, loads saved embeddings and the model. Returns the search objects."""
    global jobs, resumes, model
    import torch
    from sentence_transformers import SentenceTransformer
    t = time.time()
    jobs = pd.read_parquet(data_dir + '/jobs_clean.parquet')
    resumes = pd.read_parquet(data_dir + '/resumes_clean.parquet')
    print(f"{len(jobs):,} jobs | {len(resumes):,} resumes")
    if 'skills' not in jobs:
        jobs['skills'] = jobs['search_text'].apply(extract_skills)
        resumes['skills'] = resumes['text'].apply(extract_skills)
    jobs['skills'] = [refine_skills(sk, d) for sk, d in zip(jobs['skills'], jobs['description'].fillna(''))]
    if 'no_sponsorship' not in jobs:
        flags = pd.DataFrame(jobs['description'].apply(detect_eligibility).tolist())
        for c in flags.columns:
            jobs[c] = flags[c].values
    if os.path.exists(data_dir + '/reposts.parquet'):
        rep = pd.read_parquet(data_dir + '/reposts.parquet')
        cols = [c for c in rep.columns if c != 'job_id']
        jobs = jobs.drop(columns=[c for c in cols if c in jobs]).merge(rep, on='job_id', how='left')
        print(f"Repost info loaded ({jobs['repost_group'].nunique():,} unique jobs)")
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = SentenceTransformer('BAAI/bge-small-en-v1.5', device=device)
    model.max_seq_length = 512
    bm25 = BM25().fit(jobs['search_text'].tolist())
    dense = DenseMax(embed_jobs(data_dir + '/embeddings'))
    hybrid = Hybrid(bm25, dense)
    resumematch = SkillRerank(hybrid, w=0.3)
    globals().update(bm25=bm25, dense=dense, hybrid=hybrid, resumematch=resumematch)
    print(f"Everything loaded in {time.time() - t:.0f}s (running on {device})")
    return bm25, dense, hybrid, resumematch
