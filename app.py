import streamlit as st
import numpy as np
import re
import string
import io
import os
import tempfile
from PIL import Image, ImageChops, ImageEnhance
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Multimodal Fake News & Deepfake Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Sans:wght@300;400;500&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #080810; color: #e0e0f0; }

    .hero {
        text-align: center;
        padding: 2.5rem 0 0.5rem 0;
        background: radial-gradient(ellipse at 50% 0%, rgba(124,106,247,0.12) 0%, transparent 70%);
    }
    .hero h1 {
        font-family: 'Syne', sans-serif;
        font-weight: 800;
        font-size: 2.6rem;
        letter-spacing: -1.5px;
        background: linear-gradient(135deg, #ffffff 0%, #a89cf7 40%, #7c6af7 70%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.4rem;
    }
    .hero p { color: #5a5a7a; font-size: 0.95rem; font-weight: 300; }

    .pill-row { text-align: center; margin: 0.7rem 0 1.5rem 0; }
    .pill {
        display: inline-flex; align-items: center; gap: 5px;
        background: rgba(124,106,247,0.08);
        border: 1px solid rgba(124,106,247,0.22);
        border-radius: 20px; padding: 3px 12px;
        font-size: 0.73rem; color: #9a8cef; margin: 0 3px;
        font-weight: 500; letter-spacing: 0.3px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: transparent;
        border-bottom: 1px solid #1a1a2e;
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background: #0f0f1a;
        border: 1px solid #1e1e32;
        border-bottom: none;
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1.2rem;
        color: #5a5a7a;
        font-family: 'Syne', sans-serif;
        font-weight: 700;
        font-size: 0.82rem;
        letter-spacing: 0.5px;
    }
    .stTabs [aria-selected="true"] {
        background: #13132a !important;
        border-color: #7c6af7 !important;
        color: #a89cf7 !important;
    }
    .stTabs [data-baseweb="tab-panel"] {
        background: #0d0d1e;
        border: 1px solid #1a1a30;
        border-top: none;
        border-radius: 0 8px 8px 8px;
        padding: 1.8rem;
    }

    div[data-testid="stTextArea"] label, div[data-testid="stFileUploader"] label {
        font-family: 'Syne', sans-serif; font-weight: 700;
        font-size: 0.78rem; color: #7070a0;
        letter-spacing: 1.8px; text-transform: uppercase;
    }
    div[data-testid="stTextArea"] textarea {
        background: #0a0a16 !important; border: 1px solid #1e1e34 !important;
        border-radius: 10px !important; color: #e0e0f0 !important;
        font-size: 0.92rem !important; line-height: 1.7 !important;
        padding: 14px !important;
    }
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #7c6af7 !important;
        box-shadow: 0 0 0 2px rgba(124,106,247,0.12) !important;
    }
    div[data-testid="stFileUploader"] {
        background: #0a0a16;
        border: 1px dashed #2a2a44;
        border-radius: 10px;
        padding: 0.8rem;
    }

    .stButton > button {
        background: linear-gradient(135deg, #7c6af7, #5a4cd4);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 1.8rem;
        font-family: 'Syne', sans-serif; font-weight: 700;
        font-size: 0.88rem; letter-spacing: 0.8px;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #8f7ef9, #6b5de8);
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(124,106,247,0.3);
    }

    .result-card { border-radius: 14px; padding: 1.8rem; text-align: center; margin-top: 1rem; }
    .result-fake {
        background: linear-gradient(135deg,rgba(239,68,68,0.07),rgba(220,38,38,0.03));
        border: 1px solid rgba(239,68,68,0.22);
    }
    .result-real {
        background: linear-gradient(135deg,rgba(52,211,153,0.07),rgba(16,185,129,0.03));
        border: 1px solid rgba(52,211,153,0.22);
    }
    .result-warning {
        background: linear-gradient(135deg,rgba(251,191,36,0.07),rgba(245,158,11,0.03));
        border: 1px solid rgba(251,191,36,0.22);
    }
    .result-neutral {
        background: rgba(124,106,247,0.05);
        border: 1px solid rgba(124,106,247,0.18);
    }

    .verdict-label {
        font-family: 'Syne', sans-serif; font-size: 0.72rem;
        font-weight: 700; letter-spacing: 2.5px;
        text-transform: uppercase; margin-bottom: 0.4rem;
    }
    .verdict-text {
        font-family: 'Syne', sans-serif; font-weight: 800;
        font-size: 2.4rem; letter-spacing: -1px;
        line-height: 1; margin-bottom: 0.2rem;
    }
    .verdict-emoji { font-size: 2rem; margin-bottom: 0.8rem; }

    .confidence-section {
        margin-top: 1rem; padding-top: 1rem;
        border-top: 1px solid rgba(255,255,255,0.05);
    }
    .confidence-label {
        font-size: 0.7rem; letter-spacing: 2px;
        text-transform: uppercase; color: #5a5a7a; margin-bottom: 0.4rem;
    }
    .confidence-value {
        font-family: 'Syne', sans-serif; font-size: 1.8rem;
        font-weight: 800; color: #e0e0f0;
    }
    .progress-bar-bg {
        background: rgba(255,255,255,0.05); border-radius: 100px;
        height: 5px; margin-top: 0.5rem; overflow: hidden;
    }
    .bar-fake { height:100%; border-radius:100px; background:linear-gradient(90deg,#ef4444,#f97316); }
    .bar-real { height:100%; border-radius:100px; background:linear-gradient(90deg,#34d399,#06b6d4); }
    .bar-warn { height:100%; border-radius:100px; background:linear-gradient(90deg,#fbbf24,#f59e0b); }
    .bar-purple { height:100%; border-radius:100px; background:linear-gradient(90deg,#7c6af7,#06b6d4); }

    .metric-row {
        display: flex; gap: 0.8rem; margin-top: 0.8rem; flex-wrap: wrap;
    }
    .metric-chip {
        background: #0f0f1e; border: 1px solid #1e1e34;
        border-radius: 8px; padding: 0.5rem 0.8rem;
        font-family: 'DM Mono', monospace; font-size: 0.72rem; color: #8080b0;
        flex: 1; min-width: 120px; text-align: center;
    }
    .metric-chip strong { color: #c0c0e0; display: block; font-size: 0.88rem; }

    .anomaly-chip {
        display: inline-block; background: rgba(124,106,247,0.08);
        border: 1px solid rgba(124,106,247,0.18);
        border-radius: 20px; padding: 2px 10px;
        font-size: 0.73rem; color: #9a8cef; margin-top: 0.6rem;
    }

    .section-header {
        font-family: 'Syne', sans-serif; font-weight: 700;
        font-size: 0.78rem; letter-spacing: 1.8px;
        text-transform: uppercase; color: #5a5a8a;
        margin: 1.2rem 0 0.6rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid #1a1a2e;
    }

    .combined-card {
        background: linear-gradient(135deg, rgba(124,106,247,0.06), rgba(6,182,212,0.04));
        border: 1px solid rgba(124,106,247,0.2);
        border-radius: 16px; padding: 2rem; margin-top: 2rem;
    }
    .combined-title {
        font-family: 'Syne', sans-serif; font-weight: 800;
        font-size: 1.1rem; color: #a89cf7; margin-bottom: 1.2rem;
        letter-spacing: -0.5px;
    }
    .modal-row {
        display: grid; grid-template-columns: 1fr 1fr 1fr;
        gap: 0.8rem; margin-bottom: 1rem;
    }
    .modal-tile {
        background: #0a0a16; border: 1px solid #1e1e34;
        border-radius: 10px; padding: 0.9rem; text-align: center;
    }
    .modal-tile-label {
        font-size: 0.68rem; letter-spacing: 1.5px;
        text-transform: uppercase; color: #44447a; margin-bottom: 0.4rem;
    }
    .modal-tile-score {
        font-family: 'Syne', sans-serif; font-weight: 800;
        font-size: 1.5rem; margin-bottom: 0.1rem;
    }
    .modal-tile-verdict { font-size: 0.72rem; color: #6a6a9a; }

    .info-box {
        background: rgba(6,182,212,0.05); border: 1px solid rgba(6,182,212,0.18);
        border-radius: 10px; padding: 1rem 1.2rem;
        font-size: 0.84rem; color: #67e8f9; margin-top: 0.8rem;
        line-height: 1.6;
    }
    .warn-box {
        background: rgba(251,191,36,0.05); border: 1px solid rgba(251,191,36,0.18);
        border-radius: 10px; padding: 1rem 1.2rem;
        font-size: 0.84rem; color: #fcd34d; margin-top: 0.8rem;
        line-height: 1.6;
    }
    .error-box {
        background: rgba(239,68,68,0.05); border: 1px solid rgba(239,68,68,0.18);
        border-radius: 10px; padding: 1rem 1.2rem;
        font-size: 0.84rem; color: #fca5a5; margin-top: 0.8rem;
    }

    .divider { border: none; border-top: 1px solid #14142a; margin: 1.8rem 0; }
    .frame-grid { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.6rem; }
    .clip-box {
        background: linear-gradient(135deg,rgba(6,182,212,0.06),rgba(124,106,247,0.04));
        border: 1px solid rgba(6,182,212,0.2);
        border-radius: 12px; padding: 1.4rem;
        font-size: 0.86rem; color: #a0d0e0; line-height: 1.7;
    }
    footer{visibility:hidden;} #MainMenu{visibility:hidden;} header{visibility:hidden;}
</style>
""", unsafe_allow_html=True)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_fallback_training_data():
    real_samples = [
        "The Federal Reserve raised interest rates by a quarter point on Wednesday, citing continued progress on inflation and a resilient labor market. Fed Chair Jerome Powell said the committee would remain data-dependent in future meetings.",
        "Scientists at NASA announced the successful launch of the Artemis mission, marking a significant step toward returning humans to the Moon. The rocket lifted off from Kennedy Space Center in Florida after two previous delays due to weather.",
        "The World Health Organization declared an end to the COVID-19 global health emergency, though officials warned that the virus remains a persistent public health threat requiring ongoing surveillance and vaccination efforts.",
        "Google unveiled its latest artificial intelligence model at its annual developer conference, demonstrating new capabilities in multimodal reasoning, code generation, and real-time language translation across more than 100 languages.",
        "The United Nations Security Council passed a resolution calling for an immediate humanitarian ceasefire, with 14 members voting in favor after weeks of diplomatic negotiations among world powers.",
        "Apple reported record quarterly earnings on Tuesday, driven by strong iPhone sales in emerging markets and continued growth in its services division, which now accounts for nearly a quarter of total company revenue.",
        "Researchers at Johns Hopkins University published findings showing a new drug compound significantly reduced tumor growth in patients with advanced pancreatic cancer, offering hope for one of the deadliest forms of the disease.",
        "The European Parliament voted to approve the landmark AI Act, the world's first comprehensive legal framework for artificial intelligence, which classifies AI systems by risk level and imposes strict requirements on high-risk applications.",
        "India successfully landed the Chandrayaan-3 spacecraft near the lunar south pole, becoming the first country to achieve a soft landing in that region, which scientists believe may contain significant water ice deposits.",
        "The International Monetary Fund revised its global growth forecast upward, citing stronger-than-expected economic performance in the United States, India, and several emerging market economies.",
        "Senate lawmakers reached a bipartisan agreement on a supplemental funding package after months of difficult negotiations that threatened to stall support for key government programs.",
        "A new study published in the journal Nature found that global sea levels rose at an accelerated rate last year, driven primarily by melting ice sheets in Greenland and Antarctica.",
        "Microsoft completed its acquisition of a major gaming company after receiving regulatory approval from authorities in the United Kingdom, concluding one of the largest mergers in technology history.",
        "Thousands of workers at major automobile manufacturers went on strike after contract negotiations broke down over wages, benefits, and the transition to electric vehicle production.",
        "Amazon announced a multi-billion dollar investment in an artificial intelligence safety company as part of a strategic partnership to develop and deploy advanced AI systems across its cloud computing platform.",
        "The Bank of England held interest rates steady at its latest meeting, signaling that policymakers believe monetary tightening is beginning to cool inflation without triggering a severe economic downturn.",
        "A bipartisan group of senators introduced legislation to strengthen data privacy protections for American consumers, requiring companies to obtain explicit consent before collecting sensitive personal information.",
        "Tesla reported its quarterly delivery numbers fell short of analyst expectations as investors expressed concern about demand softening amid increased competition from domestic and foreign electric vehicle manufacturers.",
        "Wildfires burning across parts of western North America forced the evacuation of thousands of residents and caused air quality to deteriorate to hazardous levels in major cities across the region.",
        "Harvard University announced a new financial aid policy that will make tuition free for undergraduate students whose families earn below a certain income threshold, improving economic diversity on campus.",
        "Congress passed a bipartisan infrastructure bill allocating over one trillion dollars for roads, bridges, broadband internet expansion, and public transit improvements over the next eight years.",
        "The Securities and Exchange Commission charged several cryptocurrency exchanges with operating as unregistered securities dealers, marking a significant escalation in federal regulatory scrutiny of digital assets.",
        "A federal judge blocked a major administration policy, ruling that the executive branch exceeded its authority in attempting to implement the measure without proper congressional authorization.",
        "The World Trade Organization ruled against a major economy in a trade dispute, finding that certain tariff measures violated international trade rules and calling for their removal.",
        "New satellite data confirms that Arctic sea ice reached one of its lowest extents on record this summer, consistent with long-term trends attributed to rising global temperatures.",
        "The pharmaceutical company announced positive results from its phase three clinical trial for a new treatment targeting drug-resistant tuberculosis, showing a high success rate across thousands of patients.",
        "Economists published a report finding that remote work has significantly altered commuting patterns in major American cities, with downtown office occupancy still well below pre-pandemic levels.",
        "The Department of Justice filed an antitrust lawsuit against a major technology company alleging it illegally monopolized the smartphone market by restricting third-party app developers.",
        "A new peer-reviewed study found that regular moderate exercise reduces the risk of developing type two diabetes by nearly forty percent, even among individuals with a genetic predisposition.",
        "State election officials confirmed that all voting machines passed pre-election logic and accuracy tests and that results were verified through a mandatory post-election audit process required under state law.",
    ]
    fake_samples = [
        "BREAKING: Scientists confirm that drinking bleach mixed with lemon juice can cure any disease instantly! The government has been hiding this miracle cure for decades to protect pharmaceutical profits. Share before they delete this!",
        "EXCLUSIVE: The moon landing was staged in a Hollywood studio by Stanley Kubrick under orders from NASA. Newly leaked documents from a whistleblower prove the entire Apollo program was an elaborate hoax.",
        "URGENT: Bill Gates has been secretly microchipping millions of people through COVID vaccines. The chips activate when exposed to 5G signals and allow global elites to control your thoughts and monitor your every movement.",
        "SHOCKING: A former president was born in a foreign country and is not a United States citizen. A classified CIA document has confirmed this massive cover-up that the mainstream media refuses to report.",
        "ALERT: The government is putting fluoride in the water supply to make people docile and easy to control. An anonymous insider leaked evidence proving this is a decades-long mind control program.",
        "MIRACLE CURE: A simple mixture of apple cider vinegar and baking soda taken daily will completely cure cancer, diabetes, and heart disease. Big Pharma is suppressing this information to protect their profits.",
        "EXPOSED: Top politicians run a child trafficking ring out of the basement of a Washington DC restaurant. Coded emails contain irrefutable proof of this satanic operation involving powerful officials.",
        "PROOF: The Earth is actually flat and space agencies have been lying to everyone for centuries. Leaked internal documents show astronauts are paid actors who use green screens and advanced CGI.",
        "BOMBSHELL: A recent election was stolen by millions of fraudulent ballots. Forensic audits have uncovered the true vote count which is being suppressed by the corrupt mainstream media establishment.",
        "REVEALED: Chemtrails sprayed by military aircraft contain mind-altering chemicals and heavy metals making the population sick. A retired pilot has come forward with photographic proof of this secret.",
        "WARNING: The COVID-19 vaccine contains nanoparticles that cause infertility and destroy the immune system. Thousands of doctors are being silenced and censored for trying to warn the public.",
        "CONFIRMED: A billionaire is personally funding a migrant invasion by paying people thousands of dollars to cross the border illegally and vote for specific political candidates in elections.",
        "SHOCKING DISCOVERY: Ancient pyramids were built by aliens using advanced technology that modern humans cannot replicate. Mainstream archaeologists have been hiding this evidence for decades.",
        "EXPLOSIVE: A secret elite group is planning to reduce the global population by ninety percent using engineered pandemics, chemtrails, and tainted water supplies within the next decade.",
        "WATCH: A top health official was caught on camera admitting a virus was created in a laboratory and intentionally released for political purposes. The clip has been banned from all platforms.",
        "UNBELIEVABLE: Scientists discover that the human body contains a secret organ that the medical establishment has been deliberately hiding because treating it would eliminate expensive procedures.",
        "LEAKED: Internal documents confirm that a major vaccine was never tested for safety and causes permanent DNA damage in the vast majority of recipients, but regulators were bribed to approve it.",
        "ALERT: The deep state is planning to cancel the next presidential election and install a permanent authoritarian regime. Patriotic insiders have leaked the timeline showing it begins very soon.",
        "STUNNING: Doctors are now admitting that cell phones cause brain tumors in nearly all users within five years but the telecommunications industry has paid billions to suppress studies proving this.",
        "BREAKING EXCLUSIVE: The real unemployment rate is actually over seventy percent, but government statistics agencies have been falsifying data for twenty years under orders from both parties.",
        "URGENT WARNING: A deadly new disease engineered in a foreign laboratory is spreading rapidly and will kill anyone who has received a COVID-19 vaccine. Only natural immunity offers protection.",
        "EXPOSED: The real reason for inflation is not economic policy but a secret coordinated effort by billionaires to impoverish the middle class and force them into permanent debt and dependence.",
        "SHOCKING PROOF: Recent satellite imagery confirms massive underground cities built by the government to house elites during a planned catastrophic event targeting ordinary citizens.",
        "BOMBSHELL VIDEO: Leaked footage from inside a global economic forum shows world leaders laughing about deliberately destroying national economies to implement their depopulation agenda.",
        "CONFIRMED BY INSIDERS: Major elections are controlled by a supercomputer algorithm that switches votes in real time during counting. This explains why official results always differ from exit polls.",
        "JUST IN: Scientists secretly admit that evolution is completely false and that humans were genetically engineered by extraterrestrial beings thousands of years ago according to classified documents.",
        "SHOCKING: Medical workers have come forward to reveal that hospitals are deliberately harming patients to inflate death counts and receive additional government funding for specific diagnoses.",
        "PROOF REVEALED: Major historical attacks were carried out by the government itself using controlled demolition and crisis actors. An insider has come forward with blueprints proving the cover-up.",
        "BREAKING: Time travel technology has been secretly operational for decades and is being used by the government to manipulate major historical events and maintain control over global power.",
        "ALERT: Tap water across the country has been laced with a chemical that causes permanent sterilization as part of a global depopulation agenda being secretly executed by powerful elites right now.",
    ]
    return real_samples + fake_samples, [1]*len(real_samples) + [0]*len(fake_samples)


@st.cache_resource(show_spinner=False)
def load_or_train_model():
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.ensemble import IsolationForest, RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    model_dir  = "model_artifacts"
    paths = {
        'tfidf': os.path.join(model_dir, "tfidf_vectorizer.pkl"),
        'iso':   os.path.join(model_dir, "isolation_forest.pkl"),
        'rf':    os.path.join(model_dir, "rf_classifier.pkl"),
        'meta':  os.path.join(model_dir, "meta.pkl"),
    }

    if all(os.path.exists(p) for p in paths.values()):
        return (
            joblib.load(paths['tfidf']),
            joblib.load(paths['iso']),
            joblib.load(paths['rf']),
            joblib.load(paths['meta']),
        )

    texts, labels = get_fallback_training_data()
    cleaned = [clean_text(t) for t in texts]

    tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    X_tfidf = tfidf.fit_transform(cleaned)

    iso = IsolationForest(n_estimators=50, contamination=0.15, random_state=42)
    iso.fit(X_tfidf)
    anomaly = iso.decision_function(X_tfidf).reshape(-1, 1)

    X_hybrid = np.hstack([X_tfidf.toarray(), anomaly])
    y = np.array(labels)
    X_tr, X_te, y_tr, y_te = train_test_split(X_hybrid, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
    rf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, rf.predict(X_te))

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(tfidf, paths['tfidf'])
    joblib.dump(iso,   paths['iso'])
    joblib.dump(rf,    paths['rf'])
    meta = {"accuracy": float(acc), "train_size": len(X_tr), "n_features": X_hybrid.shape[1], "source": "built-in"}
    joblib.dump(meta, paths['meta'])
    return tfidf, iso, rf, meta


def predict_text(text, tfidf, iso, rf):
    cleaned   = clean_text(text)
    vec       = tfidf.transform([cleaned])
    anomaly   = iso.decision_function(vec).reshape(-1, 1)
    hybrid    = np.hstack([vec.toarray(), anomaly])
    pred      = rf.predict(hybrid)[0]
    probas    = rf.predict_proba(hybrid)[0]
    label     = "REAL" if pred == 1 else "FAKE"
    return label, float(probas[pred]), float(anomaly[0][0]), probas


def resize_for_analysis(img_pil, max_dim=900):
    w, h = img_pil.size
    if max(w, h) > max_dim:
        ratio = max_dim / max(w, h)
        return img_pil.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
    return img_pil


def perform_ela(img_pil, quality=75, amplify=18):
    img_rgb = img_pil.convert('RGB')
    buf = io.BytesIO()
    img_rgb.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    recomp  = Image.open(buf).convert('RGB')
    diff    = ImageChops.difference(img_rgb, recomp)
    arr     = np.array(diff, dtype=np.float32)
    mean_e  = float(np.mean(arr))
    std_e   = float(np.std(arr))
    max_e   = float(np.max(arr))
    susp_pct = float(np.mean(arr > (mean_e + 2.5 * std_e)) * 100)
    amplified = np.clip(arr * amplify, 0, 255).astype(np.uint8)
    return {
        'ela_array':    amplified,
        'mean_error':   mean_e,
        'std_error':    std_e,
        'max_error':    max_e,
        'suspicious_pct': susp_pct,
    }


def analyze_noise_consistency(img_pil, block_size=32):
    gray = np.array(img_pil.convert('L'), dtype=np.uint8)
    h, w = gray.shape
    lap  = cv2.Laplacian(gray, cv2.CV_64F)
    variances = []
    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            variances.append(float(np.var(lap[y:y+block_size, x:x+block_size])))
    if not variances:
        return {'inconsistency': 0.0, 'cv': 0.0}
    arr    = np.array(variances)
    mean_v = float(np.mean(arr))
    std_v  = float(np.std(arr))
    cv     = std_v / (mean_v + 1e-10)
    return {'inconsistency': float(min(cv / 4.0, 1.0)), 'cv': float(cv)}


def extract_exif_flags(img_pil):
    editing_kw = ['photoshop', 'gimp', 'lightroom', 'affinity', 'canva',
                  'midjourney', 'dall', 'stable diffusion', 'firefly', 'adobe']
    try:
        exif = img_pil._getexif()
        if exif is None:
            return {'has_editing_software': False, 'software': 'No EXIF'}
        software = str(exif.get(305, '')).lower()
        has_edit = any(kw in software for kw in editing_kw)
        return {'has_editing_software': has_edit, 'software': exif.get(305, 'Unknown')}
    except Exception:
        return {'has_editing_software': False, 'software': 'EXIF unreadable'}


def compute_image_forgery_score(ela, noise, exif):
    s  = min(ela['mean_error'] * 6.5, 33)
    s += min(ela['suspicious_pct'] * 0.55, 24)
    s += min(noise['inconsistency'] * 28, 28)
    s += 15 if exif['has_editing_software'] else 0
    return round(min(s, 100), 1)


def build_ela_figure(ela_array, original_pil):
    gray_ela = np.mean(ela_array, axis=2) if ela_array.ndim == 3 else ela_array
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    fig.patch.set_facecolor('#0d0d1e')

    axes[0].imshow(original_pil)
    axes[0].set_title('Original Image', color='#c0c0e0', fontsize=9, pad=6)
    axes[0].axis('off')

    im = axes[1].imshow(gray_ela, cmap='inferno', vmin=0, vmax=255)
    axes[1].set_title('ELA Heatmap  (bright = high error = likely manipulated)',
                      color='#c0c0e0', fontsize=9, pad=6)
    axes[1].axis('off')

    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.ax.tick_params(colors='#8080b0', labelsize=7)
    cbar.set_label('Compression Error Intensity', color='#8080b0', fontsize=7)

    fig.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='#0d0d1e', bbox_inches='tight', dpi=110)
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)


def extract_video_frames(video_bytes, max_frames=12):
    suffix = '.mp4'
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    frames, meta = [], {}
    try:
        cap        = cv2.VideoCapture(tmp_path)
        total      = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps        = cap.get(cv2.CAP_PROP_FPS)
        duration   = total / fps if fps > 0 else 0
        meta       = {'total_frames': total, 'fps': round(fps, 2), 'duration_s': round(duration, 2)}

        if total <= 0:
            cap.release()
            return frames, meta

        indices = np.linspace(0, total - 1, min(max_frames, total), dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (480, 270))
                frames.append(frame)
        cap.release()
    except Exception:
        pass
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
    return frames, meta


@st.cache_data(show_spinner=False)
def get_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def detect_faces(frame_bgr):
    cascade = get_face_cascade()
    gray    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces   = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(28, 28))
    results = []
    for (x, y, w, h) in faces:
        results.append({'bbox': (x, y, w, h)})
    return results


def frame_ela_score(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    ela = perform_ela(pil, quality=75, amplify=18)
    return ela['mean_error'], ela['suspicious_pct']


def temporal_inconsistency(frames):
    if len(frames) < 2:
        return 0.0, []
    diffs = []
    for i in range(1, len(frames)):
        g1 = cv2.cvtColor(frames[i-1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(frames[i],   cv2.COLOR_BGR2GRAY).astype(np.float32)
        diffs.append(float(np.mean(np.abs(g1 - g2))))
    arr      = np.array(diffs)
    mean_d   = float(np.mean(arr))
    std_d    = float(np.std(arr))
    spikes   = int(np.sum(arr > mean_d + 2.2 * std_d))
    score    = float(min(spikes / max(len(diffs), 1) * 0.6 + std_d / (mean_d + 1e-8) * 0.08, 1.0))
    return score, diffs


def skin_tone_consistency(frames, face_data_list):
    hues = []
    for frame, faces in zip(frames, face_data_list):
        for face in faces:
            x, y, w, h = face['bbox']
            roi = frame[y:y+h, x:x+w]
            if roi.size == 0:
                continue
            hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, np.array([0, 28, 55]), np.array([25, 185, 255]))
            skin = hsv[mask > 0]
            if len(skin) > 15:
                hues.append(float(np.mean(skin[:, 0])))
    if len(hues) < 2:
        return 0.4
    cv = float(np.std(hues)) / (float(np.mean(hues)) + 1e-8)
    return float(min(cv * 2.8, 1.0))


def compute_deepfake_score(ela_scores, temp_score, skin_score, total_faces):
    mean_ela  = float(np.mean([s[0] for s in ela_scores])) if ela_scores else 0
    ela_comp  = min(mean_ela * 4.8, 30)
    temp_comp = min(temp_score * 38, 38)
    skin_comp = min(skin_score * 22, 22)
    face_comp = 10 if total_faces == 0 else 0
    return round(min(ela_comp + temp_comp + skin_comp + face_comp, 100), 1)


def annotate_frame(frame_bgr, faces):
    out = frame_bgr.copy()
    for face in faces:
        x, y, w, h = face['bbox']
        cv2.rectangle(out, (x, y), (x+w, y+h), (80, 220, 140), 2)
        cv2.putText(out, 'Face', (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (80, 220, 140), 1)
    return out


def build_frame_figure(frames, face_data_list, ela_scores, max_show=6):
    show_frames = frames[:max_show]
    show_faces  = face_data_list[:max_show]
    n    = len(show_frames)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.8, rows * 2.4))
    fig.patch.set_facecolor('#0d0d1e')
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for i, (frame, faces) in enumerate(zip(show_frames, show_faces)):
        annotated = annotate_frame(frame, faces)
        rgb       = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        axes[i].imshow(rgb)
        ela_val = f"ELA: {ela_scores[i][0]:.2f}" if i < len(ela_scores) else ""
        face_n  = f"  Faces: {len(faces)}"
        axes[i].set_title(f"Frame {i+1} — {ela_val}{face_n}", color='#a0a0d0', fontsize=7.5, pad=4)
        axes[i].axis('off')

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='#0d0d1e', bbox_inches='tight', dpi=100)
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)


def build_temporal_figure(diffs):
    fig, ax = plt.subplots(figsize=(7, 2.4))
    fig.patch.set_facecolor('#0d0d1e')
    ax.set_facecolor('#09091a')

    x = list(range(1, len(diffs) + 1))
    ax.plot(x, diffs, color='#7c6af7', linewidth=1.8, marker='o', markersize=4, zorder=3)
    ax.fill_between(x, diffs, alpha=0.18, color='#7c6af7')

    if len(diffs) > 1:
        mean_d = float(np.mean(diffs))
        std_d  = float(np.std(diffs))
        thresh = mean_d + 2.2 * std_d
        ax.axhline(thresh, color='#ef4444', linewidth=1, linestyle='--', alpha=0.6, label=f'Spike threshold')
        ax.axhline(mean_d, color='#34d399', linewidth=1, linestyle='--', alpha=0.5, label=f'Mean')
        ax.legend(fontsize=7, facecolor='#0d0d1e', edgecolor='#2a2a44', labelcolor='#a0a0d0')

    ax.set_title('Inter-Frame Pixel Difference  (spikes = inconsistent transitions)', color='#b0b0d0', fontsize=8, pad=6)
    ax.set_xlabel('Frame Pair', color='#7070a0', fontsize=7)
    ax.set_ylabel('Mean Pixel Diff', color='#7070a0', fontsize=7)
    ax.tick_params(colors='#5a5a8a', labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor('#1e1e34')

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor='#0d0d1e', bbox_inches='tight', dpi=100)
    buf.seek(0)
    plt.close(fig)
    return Image.open(buf)


def semantic_mismatch_heuristic(text, img_pil):
    txt = text.lower()
    violence_kw  = ['war','attack','bomb','kill','shoot','crash','dead','death','fire','explosion','riot','protest','conflict','terror']
    positive_kw  = ['peace','award','celebration','happy','success','win','joy','festival','victory','achievement','launch','record']
    negative_kw  = ['fraud','scam','fake','lie','false','hoax','mislead','manipulate','deceive','conspiracy']

    v_hits = sum(1 for w in violence_kw  if w in txt)
    p_hits = sum(1 for w in positive_kw  if w in txt)
    n_hits = sum(1 for w in negative_kw  if w in txt)

    arr          = np.array(img_pil.convert('RGB'), dtype=np.float32)
    brightness   = float(np.mean(arr))
    hsv          = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV)
    saturation   = float(np.mean(hsv[:, :, 1]))
    red_dom      = float(np.mean(arr[:, :, 0]) - np.mean(arr[:, :, 1]))

    score = 0
    flags = []

    if v_hits >= 2 and brightness > 185:
        score += 28
        flags.append("Violent text vs bright/cheerful image")
    if v_hits >= 1 and saturation > 160:
        score += 18
        flags.append("Violent/conflict text vs high-saturation image")
    if p_hits >= 2 and brightness < 70:
        score += 22
        flags.append("Positive/celebratory text vs very dark image")
    if red_dom > 45 and p_hits >= 2:
        score += 14
        flags.append("Red-dominant image vs positive text tone")
    if n_hits >= 2:
        score += 20
        flags.append("Text contains misinformation signal words")

    return {
        'mismatch_score': round(min(score, 100), 1),
        'flags': flags,
        'violence_signals': v_hits,
        'positive_signals': p_hits,
        'negative_signals': n_hits,
        'img_brightness':   round(brightness, 1),
        'img_saturation':   round(saturation, 1),
    }


def score_to_verdict(score, thresholds=(35, 65)):
    if score >= thresholds[1]:
        return "HIGH RISK", "#ef4444", "🔴"
    if score >= thresholds[0]:
        return "MODERATE", "#fbbf24", "🟡"
    return "LOW RISK", "#34d399", "🟢"


def render_score_bar(score, bar_class):
    return f"""
    <div class="progress-bar-bg">
        <div class="{bar_class}" style="width:{int(score)}%"></div>
    </div>"""


st.markdown("""
<div class="hero">
    <h1>🛡️ Multimodal Fake News &amp; Deepfake Detector</h1>
    <p>Text · Image Forensics · Video Deepfake · Cross-Modal Semantic Check</p>
</div>
<div class="pill-row">
    <span class="pill">📝 TF-IDF + Random Forest</span>
    <span class="pill">🖼️ Error Level Analysis</span>
    <span class="pill">🎥 Haar Cascade + Temporal Analysis</span>
    <span class="pill">🔗 Semantic Coherence</span>
</div>
""", unsafe_allow_html=True)

with st.spinner("Initializing text analysis pipeline…"):
    tfidf_model, iso_model, rf_model, meta = load_or_train_model()

acc_str   = f"{meta.get('accuracy', 0)*100:.2f}%"
train_str = f"{meta.get('train_size', 0):,}"
src_str   = "fake_or_real_news.csv" if meta.get('source') != 'built-in' else "Built-in Corpus"

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f'<div class="metric-chip"><span>Text Model Accuracy</span><strong>{acc_str}</strong></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-chip"><span>Trained On</span><strong>{train_str} articles</strong></div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-chip"><span>Dataset</span><strong>{src_str}</strong></div>', unsafe_allow_html=True)

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

if 'text_result'  not in st.session_state: st.session_state['text_result']  = None
if 'image_result' not in st.session_state: st.session_state['image_result'] = None
if 'video_result' not in st.session_state: st.session_state['video_result'] = None
if 'cross_result' not in st.session_state: st.session_state['cross_result'] = None

tab_text, tab_img, tab_vid, tab_cross = st.tabs([
    "📝  Text Analysis",
    "🖼️  Image Forensics",
    "🎥  Video Deepfake",
    "🔗  Cross-Modal Check",
])


with tab_text:
    news_input = st.text_area(
        "NEWS ARTICLE / HEADLINE",
        placeholder="Paste any news article, headline, or social media post here…",
        height=200, key="text_input"
    )
    if st.button("ANALYZE TEXT →", key="btn_text"):
        if not news_input or len(news_input.strip().split()) < 5:
            st.markdown('<div class="error-box">✕  Please provide at least a few sentences of text.</div>', unsafe_allow_html=True)
        else:
            with st.spinner("Running hybrid NLP pipeline…"):
                label, confidence, anomaly_score, probas = predict_text(
                    news_input, tfidf_model, iso_model, rf_model
                )
            st.session_state['text_result'] = {
                'label': label, 'confidence': confidence,
                'anomaly': anomaly_score, 'probas': probas,
            }

    r = st.session_state['text_result']
    if r:
        lbl  = r['label']
        conf = r['confidence'] * 100
        card = "result-fake" if lbl == "FAKE" else "result-real"
        vcls = "verdict-fake" if lbl == "FAKE" else "verdict-real"
        bar  = "bar-fake" if lbl == "FAKE" else "bar-real"
        emoji = "🚨" if lbl == "FAKE" else "✅"
        vcolor = "#ef4444" if lbl == "FAKE" else "#34d399"

        st.markdown(f"""
        <div class="result-card {card}">
            <div class="{vcls}">
                <div class="verdict-emoji">{emoji}</div>
                <div class="verdict-label">Text Verdict</div>
                <div class="verdict-text" style="color:{vcolor};">{lbl}</div>
            </div>
            <div class="confidence-section">
                <div class="confidence-label">Confidence</div>
                <div class="confidence-value">{conf:.1f}%</div>
                {render_score_bar(conf, bar)}
            </div>
            <div class="metric-row" style="margin-top:1rem;justify-content:center;">
                <div class="metric-chip">🔴 Fake probability<strong>{r['probas'][0]*100:.1f}%</strong></div>
                <div class="metric-chip">🟢 Real probability<strong>{r['probas'][1]*100:.1f}%</strong></div>
                <div class="metric-chip">🔬 Isolation Forest score<strong>{r['anomaly']:.4f}</strong></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


with tab_img:
    uploaded_img = st.file_uploader(
        "UPLOAD IMAGE (JPG / PNG / WEBP)",
        type=['jpg', 'jpeg', 'png', 'webp'], key="img_uploader"
    )
    if uploaded_img and st.button("ANALYZE IMAGE →", key="btn_img"):
        with st.spinner("Running Error Level Analysis and noise forensics…"):
            try:
                raw_pil   = Image.open(uploaded_img)
                small_pil = resize_for_analysis(raw_pil, max_dim=900)
                ela       = perform_ela(small_pil)
                noise     = analyze_noise_consistency(small_pil)
                exif      = extract_exif_flags(raw_pil)
                score     = compute_image_forgery_score(ela, noise, exif)
                verdict, vcolor, vcircle = score_to_verdict(score)
                heatmap   = build_ela_figure(ela['ela_array'], small_pil)
                st.session_state['image_result'] = {
                    'score': score, 'verdict': verdict, 'vcolor': vcolor, 'vcircle': vcircle,
                    'ela': ela, 'noise': noise, 'exif': exif, 'heatmap': heatmap,
                    'size': raw_pil.size, 'mode': raw_pil.mode,
                }
            except Exception as e:
                st.markdown(f'<div class="error-box">✕  Image analysis failed: {e}</div>', unsafe_allow_html=True)

    ir = st.session_state['image_result']
    if ir:
        card_cls = "result-fake" if ir['score'] >= 65 else ("result-warning" if ir['score'] >= 35 else "result-real")
        bar_cls  = "bar-fake"    if ir['score'] >= 65 else ("bar-warn"        if ir['score'] >= 35 else "bar-real")

        st.markdown(f"""
        <div class="result-card {card_cls}">
            <div class="verdict-emoji">{ir['vcircle']}</div>
            <div class="verdict-label">Image Forgery Risk</div>
            <div class="verdict-text" style="color:{ir['vcolor']};">{ir['verdict']}</div>
            <div class="confidence-section">
                <div class="confidence-label">Forgery Score</div>
                <div class="confidence-value">{ir['score']}%</div>
                {render_score_bar(ir['score'], bar_cls)}
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">ELA FORENSIC HEATMAP</div>', unsafe_allow_html=True)
        st.image(ir['heatmap'], use_container_width=True)

        st.markdown('<div class="section-header">FORENSIC METRICS</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-chip">ELA Mean Error<strong>{ir['ela']['mean_error']:.3f}</strong></div>
            <div class="metric-chip">ELA Std Dev<strong>{ir['ela']['std_error']:.3f}</strong></div>
            <div class="metric-chip">Suspicious Pixels<strong>{ir['ela']['suspicious_pct']:.2f}%</strong></div>
            <div class="metric-chip">Noise Inconsistency<strong>{ir['noise']['inconsistency']:.3f}</strong></div>
            <div class="metric-chip">Block CV<strong>{ir['noise']['cv']:.3f}</strong></div>
            <div class="metric-chip">EXIF Software<strong>{str(ir['exif']['software'])[:18]}</strong></div>
        </div>
        """, unsafe_allow_html=True)

        if ir['exif']['has_editing_software']:
            st.markdown('<div class="warn-box">⚠️  EXIF metadata indicates this image was processed by photo-editing software, which is a strong forgery signal.</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box" style="margin-top:1rem;">
            <strong>How ELA works:</strong> The image is re-saved at a lower JPEG quality (75%). 
            Authentic regions compress consistently and show low error (dark in heatmap). 
            Spliced, cloned, or AI-generated regions — which were saved at a different quality 
            or generated by a neural network — produce higher compression artifacts (bright in heatmap).
        </div>
        """, unsafe_allow_html=True)


with tab_vid:
    st.markdown('<div class="warn-box">⚠️  Recommended video size: under 40 MB and under 2 minutes for best performance on the free cloud tier (1 GB RAM).</div>', unsafe_allow_html=True)

    uploaded_vid = st.file_uploader(
        "UPLOAD VIDEO (MP4 / AVI / MOV)",
        type=['mp4', 'avi', 'mov', 'mkv'], key="vid_uploader"
    )
    if uploaded_vid and st.button("ANALYZE VIDEO →", key="btn_vid"):
        with st.spinner("Extracting frames, detecting faces, running ELA forensics…"):
            try:
                vid_bytes = uploaded_vid.read()
                frames, vmeta = extract_video_frames(vid_bytes, max_frames=12)

                if not frames:
                    st.markdown('<div class="error-box">✕  Could not extract frames. Check that the video file is not corrupted.</div>', unsafe_allow_html=True)
                else:
                    face_data_list = [detect_faces(f) for f in frames]
                    ela_scores     = [frame_ela_score(f) for f in frames]
                    temp_score, diffs = temporal_inconsistency(frames)
                    total_faces    = sum(len(fd) for fd in face_data_list)
                    skin_score     = skin_tone_consistency(frames, face_data_list) if total_faces > 0 else 0.4
                    df_score       = compute_deepfake_score(ela_scores, temp_score, skin_score, total_faces)
                    verdict, vcolor, vcircle = score_to_verdict(df_score)
                    frame_fig      = build_frame_figure(frames, face_data_list, ela_scores)
                    temp_fig       = build_temporal_figure(diffs) if len(diffs) > 1 else None

                    st.session_state['video_result'] = {
                        'score': df_score, 'verdict': verdict, 'vcolor': vcolor, 'vcircle': vcircle,
                        'vmeta': vmeta, 'n_frames': len(frames), 'total_faces': total_faces,
                        'temp_score': temp_score, 'skin_score': skin_score,
                        'ela_mean': float(np.mean([s[0] for s in ela_scores])),
                        'frame_fig': frame_fig, 'temp_fig': temp_fig,
                    }
            except Exception as e:
                st.markdown(f'<div class="error-box">✕  Video analysis failed: {e}</div>', unsafe_allow_html=True)

    vr = st.session_state['video_result']
    if vr:
        card_cls = "result-fake" if vr['score'] >= 65 else ("result-warning" if vr['score'] >= 35 else "result-real")
        bar_cls  = "bar-fake"    if vr['score'] >= 65 else ("bar-warn"        if vr['score'] >= 35 else "bar-real")

        st.markdown(f"""
        <div class="result-card {card_cls}">
            <div class="verdict-emoji">{vr['vcircle']}</div>
            <div class="verdict-label">Deepfake Risk Assessment</div>
            <div class="verdict-text" style="color:{vr['vcolor']};">{vr['verdict']}</div>
            <div class="confidence-section">
                <div class="confidence-label">Deepfake Score</div>
                <div class="confidence-value">{vr['score']}%</div>
                {render_score_bar(vr['score'], bar_cls)}
            </div>
            <div class="metric-row" style="margin-top:1rem;justify-content:center;">
                <div class="metric-chip">Frames Analyzed<strong>{vr['n_frames']}</strong></div>
                <div class="metric-chip">Faces Detected<strong>{vr['total_faces']}</strong></div>
                <div class="metric-chip">Duration<strong>{vr['vmeta'].get('duration_s','?')}s</strong></div>
                <div class="metric-chip">FPS<strong>{vr['vmeta'].get('fps','?')}</strong></div>
                <div class="metric-chip">Mean Frame ELA<strong>{vr['ela_mean']:.3f}</strong></div>
                <div class="metric-chip">Temporal Inconsistency<strong>{vr['temp_score']:.3f}</strong></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">EXTRACTED FRAMES WITH FACE DETECTION</div>', unsafe_allow_html=True)
        st.image(vr['frame_fig'], use_container_width=True)

        if vr['temp_fig']:
            st.markdown('<div class="section-header">INTER-FRAME TEMPORAL CONSISTENCY</div>', unsafe_allow_html=True)
            st.image(vr['temp_fig'], use_container_width=True)

        if vr['total_faces'] == 0:
            st.markdown('<div class="warn-box">⚠️  No faces detected. Face-swap and lip-sync anomaly analysis requires visible human faces in the video.</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="info-box" style="margin-top:1rem;">
            <strong>Detection signals used:</strong><br>
            • <strong>Frame-level ELA</strong> — Measures compression inconsistency per frame; deepfake 
            generators often leave distinct re-encoding artifacts.<br>
            • <strong>Haar Cascade Face Detection</strong> — Locates face regions for targeted forensic analysis (no model download required — bundled with OpenCV).<br>
            • <strong>Temporal Inconsistency</strong> — Spikes in inter-frame pixel difference indicate 
            abrupt transitions typical of face-swap stitching.<br>
            • <strong>Skin Tone Consistency</strong> — Colour variance in detected face regions across frames; 
            deepfake compositing often introduces subtle hue shifts.
        </div>
        """, unsafe_allow_html=True)


with tab_cross:
    st.markdown('<div class="section-header">TEXT — IMAGE SEMANTIC COHERENCE CHECK</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="clip-box">
        <strong>🔬 Full CLIP Integration (Research Note)</strong><br><br>
        OpenAI's CLIP model can compute a cosine similarity score between a news headline embedding and 
        an image embedding in a shared multimodal vector space. A low similarity score indicates the image 
        does not match the text — a common disinformation tactic (e.g., attaching a protest photo from 2015 
        to a 2024 headline). However, CLIP's smallest variant (<code>ViT-B/32</code>) requires ~340 MB of 
        weights and ~700 MB RAM at inference — too close to Streamlit Cloud's 1 GB limit for safe production use.<br><br>
        <strong>Implemented below:</strong> A lightweight heuristic that uses text sentiment/keyword signals 
        and image colour/brightness statistics to flag obvious tone mismatches. For your live demo this is 
        sufficient; for production, host CLIP on a GPU endpoint (HuggingFace Inference API, Replicate, etc.) 
        and call it via REST.
    </div>
    """, unsafe_allow_html=True)

    cross_text = st.text_input("NEWS HEADLINE / CLAIM", placeholder="e.g. 'Massive explosion kills dozens at city centre'", key="cross_text")
    cross_img  = st.file_uploader("UPLOAD ACCOMPANYING IMAGE", type=['jpg','jpeg','png','webp'], key="cross_img")

    if cross_text and cross_img and st.button("CHECK COHERENCE →", key="btn_cross"):
        with st.spinner("Running semantic coherence analysis…"):
            try:
                pil = Image.open(cross_img)
                pil_small = resize_for_analysis(pil, max_dim=600)
                result = semantic_mismatch_heuristic(cross_text, pil_small)
                verdict, vcolor, vcircle = score_to_verdict(result['mismatch_score'])
                st.session_state['cross_result'] = {**result, 'verdict': verdict, 'vcolor': vcolor, 'vcircle': vcircle}
            except Exception as e:
                st.markdown(f'<div class="error-box">✕  Analysis failed: {e}</div>', unsafe_allow_html=True)

    cr = st.session_state['cross_result']
    if cr:
        card_cls = "result-fake" if cr['mismatch_score'] >= 65 else ("result-warning" if cr['mismatch_score'] >= 35 else "result-real")
        bar_cls  = "bar-fake"    if cr['mismatch_score'] >= 65 else ("bar-warn"        if cr['mismatch_score'] >= 35 else "bar-real")

        st.markdown(f"""
        <div class="result-card {card_cls}" style="margin-top:1.2rem;">
            <div class="verdict-emoji">{cr['vcircle']}</div>
            <div class="verdict-label">Text–Image Mismatch Risk</div>
            <div class="verdict-text" style="color:{cr['vcolor']};">{cr['verdict']}</div>
            <div class="confidence-section">
                <div class="confidence-label">Mismatch Score</div>
                <div class="confidence-value">{cr['mismatch_score']}%</div>
                {render_score_bar(cr['mismatch_score'], bar_cls)}
            </div>
            <div class="metric-row" style="margin-top:1rem;justify-content:center;">
                <div class="metric-chip">Violence signals<strong>{cr['violence_signals']}</strong></div>
                <div class="metric-chip">Positive signals<strong>{cr['positive_signals']}</strong></div>
                <div class="metric-chip">Disinfo signals<strong>{cr['negative_signals']}</strong></div>
                <div class="metric-chip">Image brightness<strong>{cr['img_brightness']}</strong></div>
                <div class="metric-chip">Image saturation<strong>{cr['img_saturation']}</strong></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if cr['flags']:
            flags_html = "".join(f"<li>{f}</li>" for f in cr['flags'])
            st.markdown(f'<div class="warn-box" style="margin-top:0.8rem;"><strong>⚠️  Mismatch signals detected:</strong><ul style="margin:0.4rem 0 0 1rem;padding:0;">{flags_html}</ul></div>', unsafe_allow_html=True)


any_result = any([
    st.session_state['text_result'],
    st.session_state['image_result'],
    st.session_state['video_result'],
    st.session_state['cross_result'],
])

if any_result:
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown('<div class="section-header" style="margin-top:0;">MULTIMODAL RISK SUMMARY</div>', unsafe_allow_html=True)

    tr = st.session_state['text_result']
    ir = st.session_state['image_result']
    vr = st.session_state['video_result']
    cr = st.session_state['cross_result']

    text_score  = ((1 - tr['probas'][1]) * 100) if tr else None
    image_score = ir['score']  if ir else None
    video_score = vr['score']  if vr else None
    cross_score = cr['mismatch_score'] if cr else None

    active_scores = [s for s in [text_score, image_score, video_score, cross_score] if s is not None]
    overall = round(sum(active_scores) / len(active_scores), 1) if active_scores else 0
    ov_verdict, ov_color, ov_circle = score_to_verdict(overall)
    ov_bar = "bar-fake" if overall >= 65 else ("bar-warn" if overall >= 35 else "bar-real")

    def modal_tile(label, score, na=False):
        if na or score is None:
            return f'<div class="modal-tile"><div class="modal-tile-label">{label}</div><div class="modal-tile-score" style="color:#3a3a5a;font-size:1rem;">— N/A —</div></div>'
        v, vc, _ = score_to_verdict(score)
        return f'<div class="modal-tile"><div class="modal-tile-label">{label}</div><div class="modal-tile-score" style="color:{vc};">{score}%</div><div class="modal-tile-verdict">{v}</div></div>'

    st.markdown(f"""
    <div class="combined-card">
        <div class="combined-title">🛡️ Overall Multimodal Risk Assessment</div>
        <div class="modal-row">
            {modal_tile("TEXT ANALYSIS",   round(text_score,  1) if text_score  is not None else None, text_score  is None)}
            {modal_tile("IMAGE FORGERY",   image_score, image_score is None)}
            {modal_tile("VIDEO DEEPFAKE",  video_score, video_score is None)}
            {modal_tile("TEXT-IMG MATCH",  cross_score, cross_score is None)}
        </div>
        <div style="text-align:center;margin-top:1rem;">
            <div class="verdict-label">COMBINED RISK SCORE</div>
            <div class="verdict-text" style="color:{ov_color};font-size:3.2rem;">{overall}%</div>
            <div style="font-family:'Syne',sans-serif;font-size:1.1rem;color:{ov_color};margin-bottom:0.8rem;">{ov_circle} {ov_verdict}</div>
            <div class="progress-bar-bg" style="max-width:400px;margin:0 auto;">
                <div class="{ov_bar}" style="width:{int(overall)}%;height:8px;border-radius:100px;"></div>
            </div>
            <div style="font-size:0.72rem;color:#3a3a6a;margin-top:0.5rem;">
                Average across {len(active_scores)} active analysis module{"s" if len(active_scores)!=1 else ""}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<hr class="divider">
<p style="text-align:center;color:#1e1e3a;font-size:0.72rem;letter-spacing:1px;">
MULTIMODAL FAKE NEWS &amp; DEEPFAKE DETECTION SYSTEM &nbsp;·&nbsp;
ELA · HAAR CASCADE · TEMPORAL ANALYSIS · RANDOM FOREST · ISOLATION FOREST · TF-IDF
</p>
""", unsafe_allow_html=True)
