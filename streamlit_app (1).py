"""Loan Approval Studio: an interactive loan checker with a face that reacts to the customer's chances."""
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Loan Approval Studio", page_icon="🙂", layout="wide")

INK, TEAL, SUN, SKY, ROSE = "#14213D", "#1B998B", "#FFC83D", "#BFD9F2", "#D1495B"

# ----------------------------------------------------------------------------- styling
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600&family=DM+Sans:wght@400;500;700&display=swap');
html, body, [class*="st-"] {{ font-family: 'DM Sans', sans-serif; }}
h1, h2, h3, .big-number {{ font-family: 'Fredoka', sans-serif !important; letter-spacing: 0; }}
h1 {{ font-size: 2.3rem !important; }}
.face-card {{ background: #fff; border: 1px solid #D5E5E8; border-radius: 28px; padding: 18px 18px 22px; text-align: center; }}
.face-wrap {{ width: 230px; max-width: 70%; margin: 0 auto; }}
.face-wrap svg {{ width: 100%; height: auto; overflow: visible; transform-origin: 50% 60%; }}
.big-number {{ font-size: 3.4rem; line-height: 1; color: {INK}; margin-top: 6px; }}
.big-label {{ color: #55627A; margin-bottom: 14px; }}
.meter {{ height: 12px; background: #E4F1F3; border-radius: 99px; overflow: hidden; margin: 0 8px 14px; }}
.meter > div {{ height: 100%; border-radius: 99px; transition: width .4s ease; }}
.mood-line {{ font-size: 1.05rem; font-weight: 500; }}
.bounce svg {{ animation: bounce 1.3s ease-in-out infinite; }}
.droop svg {{ animation: sway 3.2s ease-in-out infinite; }}
.twinkle {{ animation: twinkle 1.4s ease-in-out infinite; }}
.tear {{ animation: tear 1.8s ease-in infinite; }}
@keyframes bounce {{ 0%,100% {{ transform: translateY(0); }} 50% {{ transform: translateY(-10px); }} }}
@keyframes sway {{ 0%,100% {{ transform: rotate(-2deg); }} 50% {{ transform: rotate(2deg); }} }}
@keyframes twinkle {{ 0%,100% {{ opacity: .25; }} 50% {{ opacity: 1; }} }}
@keyframes tear {{ 0% {{ transform: translateY(0); opacity: 1; }} 100% {{ transform: translateY(26px); opacity: 0; }} }}
@media (prefers-reduced-motion: reduce) {{
  .bounce svg, .droop svg, .twinkle, .tear {{ animation: none; }}
}}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- data + model
CATS = {"Gender": ["Male", "Female"], "Married": ["Yes", "No"], "Education": ["Graduate", "Not Graduate"],
        "Self_Employed": ["No", "Yes"], "Property_Area": ["Semiurban", "Urban", "Rural"]}


def make_data(n, seed=42):
    """Same synthetic generator as the big-data notebook (without missing values)."""
    rng = np.random.default_rng(seed)
    gender = rng.choice(["Male", "Female"], n, p=[.81, .19])
    married = rng.choice(["Yes", "No"], n, p=[.65, .35])
    deps = rng.choice([0, 1, 2, 3], n, p=[.58, .17, .17, .08])
    edu = rng.choice(["Graduate", "Not Graduate"], n, p=[.78, .22])
    selfemp = rng.choice(["No", "Yes"], n, p=[.86, .14])
    area = rng.choice(["Semiurban", "Urban", "Rural"], n, p=[.38, .33, .29])
    app = np.exp(rng.normal(8.3, 0.65, n)) * np.where(edu == "Graduate", 1.25, 1.0) * np.where(selfemp == "Yes", 1.2, 1.0)
    co = np.where(rng.random(n) < 0.42, 0.0, np.exp(rng.normal(7.6, 0.7, n)))
    app, co = np.round(app), np.round(co)
    total = app + co
    loan = np.clip(total / 45 * rng.lognormal(0, 0.4, n), 9, 700).round()
    term = rng.choice([360, 180, 480, 300, 240, 120, 84, 60, 36, 12], n,
                      p=[.82, .07, .03, .025, .01, .015, .01, .01, .005, .005]).astype(float)
    credit = (rng.random(n) < 0.84).astype(float)
    burden = (loan / term) / total * 1000
    score = (-2.2 + 3.3 * credit + 0.5 * (area == "Semiurban") + 0.3 * (edu == "Graduate") + 0.25 * (married == "Yes")
             - 30 * (burden - 0.062) + 0.7 * (np.log(total) - 8.7) + rng.logistic(0, 0.6, n))
    return pd.DataFrame({"Gender": gender, "Married": married, "Dependents": deps, "Education": edu,
                         "Self_Employed": selfemp, "ApplicantIncome": app, "CoapplicantIncome": co,
                         "LoanAmount": loan, "Loan_Amount_Term": term, "Credit_History": credit,
                         "Property_Area": area, "Loan_Status": np.where(score > 0, "Y", "N")})


def featurize(df):
    total = df["ApplicantIncome"] + df["CoapplicantIncome"]
    X = pd.DataFrame({"Dependents": df["Dependents"].astype(float), "Loan_Amount_Term": df["Loan_Amount_Term"],
                      "Credit_History": df["Credit_History"], "LogTotalIncome": np.log1p(total),
                      "LogLoanAmount": np.log1p(df["LoanAmount"]), "LoanToIncome": df["LoanAmount"] / total,
                      "EMI": df["LoanAmount"] / df["Loan_Amount_Term"]})
    for c, cats in CATS.items():
        for k in cats[:-1]:
            X[f"{c}={k}"] = (df[c] == k).astype(float)
    return X


@st.cache_data(show_spinner="Preparing the data...")
def load_data():
    d = make_data(60_000)
    d["Outcome"] = d["Loan_Status"].map({"Y": "Approved", "N": "Rejected"})
    d["TotalIncome"] = d["ApplicantIncome"] + d["CoapplicantIncome"]
    d["LoanToIncome"] = d["LoanAmount"] / d["TotalIncome"]
    d["EMI"] = d["LoanAmount"] / d["Loan_Amount_Term"]
    return d


@st.cache_resource(show_spinner="Training the models (about 20 seconds the first time)...")
def train_models():
    d = load_data()
    X, y = featurize(d), (d["Loan_Status"] == "Y").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=150, random_state=42),
    }
    rows, rocs = [], []
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        pred = (p >= 0.5).astype(int)
        rows.append({"Model": name, "Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred),
                     "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred), "AUC": roc_auc_score(yte, p)})
        fpr, tpr, _ = roc_curve(yte, p)
        idx = np.linspace(0, len(fpr) - 1, 200).astype(int)
        rocs.append(pd.DataFrame({"Model": name, "False positive rate": fpr[idx], "True positive rate": tpr[idx]}))
    best = models["Gradient Boosting"]
    cm = confusion_matrix(yte, (best.predict_proba(Xte)[:, 1] >= 0.5).astype(int))
    imp = pd.Series(models["Random Forest"].feature_importances_, index=X.columns).sort_values(ascending=False)
    return {"best": best, "metrics": pd.DataFrame(rows).set_index("Model"), "roc": pd.concat(rocs),
            "cm": cm, "importance": imp, "n_train": len(Xtr), "n_test": len(Xte)}


def approval_chance(model, applicant):
    return float(model.predict_proba(featurize(pd.DataFrame([applicant])))[0, 1])


# ----------------------------------------------------------------------------- the face
def lerp(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def mood(p):
    if p >= 0.85: return "delighted", "Looking great. Your details match applications that are usually approved."
    if p >= 0.65: return "happy", "Good chances. A few changes could make it even stronger."
    if p >= 0.40: return "unsure", "It could go either way. Try the changes below."
    return "worried", "Approval is unlikely with these details. The changes below help most."


def face_html(p):
    face = lerp(SKY, SUN, min(max(p, 0), 1))
    cy = 130 + (p - 0.5) * 110                        # mouth curve: frown ... big smile
    label, _ = mood(p)
    parts = [f'<circle cx="100" cy="100" r="88" fill="{face}" stroke="{INK}" stroke-width="4"/>']
    if p >= 0.75:   # happy closed eyes
        parts += [f'<path d="M56 92 Q70 74 84 92" stroke="{INK}" stroke-width="6" fill="none" stroke-linecap="round"/>',
                  f'<path d="M116 92 Q130 74 144 92" stroke="{INK}" stroke-width="6" fill="none" stroke-linecap="round"/>']
    else:
        for x in (70, 130):
            parts += [f'<circle cx="{x}" cy="88" r="8.5" fill="{INK}"/>', f'<circle cx="{x + 2.5}" cy="85" r="2.6" fill="#fff"/>']
    if p < 0.40:    # worried brows
        parts += [f'<path d="M54 70 L84 60" stroke="{INK}" stroke-width="5" stroke-linecap="round"/>',
                  f'<path d="M116 60 L146 70" stroke="{INK}" stroke-width="5" stroke-linecap="round"/>']
    if p < 0.22:    # tear
        parts.append('<path class="tear" d="M70 104 q-7 11 0 15 q7 -4 0 -15" fill="#6EC1F5"/>')
    if p >= 0.60:   # blush
        parts += ['<circle cx="46" cy="116" r="11" fill="#FF8FA3" opacity=".55"/>',
                  '<circle cx="154" cy="116" r="11" fill="#FF8FA3" opacity=".55"/>']
    if p >= 0.85:   # open smile
        parts.append(f'<path d="M60 120 Q100 {cy + 12:.0f} 140 120 Z" fill="#7A1F2B" stroke="{INK}" stroke-width="4" stroke-linejoin="round"/>')
        parts.append('<path d="M78 148 Q100 160 122 148 Q100 140 78 148 Z" fill="#FF8FA3"/>')
        parts += [f'<path class="twinkle" transform="translate({x} {y})" fill="#F2A900" '
                  f'd="M0 -11 Q2 -2 11 0 Q2 2 0 11 Q-2 2 -11 0 Q-2 -2 0 -11 Z"/>'
                  for x, y in ((14, 42), (184, 36), (190, 158))]
    else:
        parts.append(f'<path d="M62 130 Q100 {cy:.0f} 138 130" stroke="{INK}" stroke-width="6" fill="none" stroke-linecap="round"/>')
    anim = "bounce" if p >= 0.65 else ("droop" if p < 0.40 else "")
    return (f'<div class="face-wrap {anim}"><svg viewBox="0 0 200 200" role="img" '
            f'aria-label="A {label} face">{"".join(parts)}</svg></div>')


# ----------------------------------------------------------------------------- page
st.title("Loan Approval Studio")
tab_check, tab_data, tab_model = st.tabs(["Check my loan", "Explore the data", "How good is the model"])
bundle = train_models()
model = bundle["best"]

# ---- tab 1: interactive checker
with tab_check:
    st.markdown("#### Move the sliders and watch the face. It reacts as your chances change.")
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        app_inc = st.slider("Your monthly income", 500, 25_000, 4_500, 100)
        co_inc = st.slider("Co-applicant monthly income", 0, 15_000, 1_000, 100)
        loan_amt = st.slider("Loan amount (in thousands)", 10, 700, 220, 5)
        term = st.select_slider("Repayment period", options=[12, 36, 60, 84, 120, 180, 240, 300, 360, 480], value=360,
                                format_func=lambda m: f"{m // 12} yr")
        credit = st.radio("Credit history", ["Good: I repaid earlier loans", "None or poor"], horizontal=True)
        with st.expander("More about you"):
            c1, c2 = st.columns(2)
            gender = c1.selectbox("Gender", CATS["Gender"])
            married = c2.selectbox("Married", CATS["Married"])
            edu = c1.selectbox("Education", CATS["Education"])
            selfemp = c2.selectbox("Self-employed", CATS["Self_Employed"])
            area = c1.selectbox("Property area", CATS["Property_Area"])
            deps = c2.selectbox("Dependents", [0, 1, 2, 3])

    applicant = {"Gender": gender, "Married": married, "Dependents": deps, "Education": edu, "Self_Employed": selfemp,
                 "ApplicantIncome": app_inc, "CoapplicantIncome": co_inc, "LoanAmount": loan_amt,
                 "Loan_Amount_Term": float(term), "Credit_History": 1.0 if credit.startswith("Good") else 0.0,
                 "Property_Area": area}
    p = approval_chance(model, applicant)
    _, message = mood(p)

    with right:
        bar_col = lerp(SKY, TEAL, p)
        st.markdown(f"""
        <div class="face-card">
          {face_html(p)}
          <div class="big-number">{p:.0%}</div>
          <div class="big-label">chance of approval</div>
          <div class="meter"><div style="width:{p * 100:.0f}%; background:{bar_col};"></div></div>
          <div class="mood-line">{message}</div>
        </div>""", unsafe_allow_html=True)

        st.write("")
        if st.button("Submit application", type="primary", width="stretch"):
            if p >= 0.5:
                st.balloons()
                st.toast("Congratulations, you're likely approved!", icon="🎉")
            else:
                st.toast("Not approved this time. Try the changes below.", icon="💪")

    # what-if suggestions
    ideas = []
    if applicant["Credit_History"] == 0: ideas.append(("Build a good credit history", {"Credit_History": 1.0}))
    if term < 360: ideas.append(("Choose a 30-year period", {"Loan_Amount_Term": 360.0}))
    ideas.append(("Borrow 20% less", {"LoanAmount": round(loan_amt * 0.8)}))
    ideas.append(("Add 2,000 co-applicant income", {"CoapplicantIncome": co_inc + 2000}))
    scored = sorted(((t, approval_chance(model, {**applicant, **o}) - p) for t, o in ideas), key=lambda x: -x[1])
    scored = [s for s in scored if s[1] >= 0.01][:3]
    st.markdown("##### What would improve your chances?")
    if scored:
        cols = st.columns(len(scored))
        for col, (t, d) in zip(cols, scored):
            col.metric(t, f"{min(p + d, 1):.0%}", f"+{d * 100:.0f} points")
    else:
        st.success("You're already in a strong position. Nothing here would raise your chances much.")

    st.markdown("##### How was this experience?")
    fb = st.feedback("faces", key="fb")
    if fb is not None:
        st.write(["Sorry about that. Tell us what to fix.", "Thanks. We'll keep improving.", "Thanks for the feedback.",
                  "Glad you liked it!", "Wonderful, we're glad you enjoyed it!"][fb])
    st.caption("This is an estimate from a demo model trained on generated data. It is not a real lending decision.")

# ---- tab 2: data features
data = load_data()
with tab_data:
    st.markdown(f"#### {len(data):,} applications in this demo. The full notebook analyses 1,000,000 with Spark.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Applications", f"{len(data):,}")
    m2.metric("Approved", f"{(data.Loan_Status == 'Y').mean():.1%}")
    m3.metric("Average loan", f"{data.LoanAmount.mean():,.0f}k")
    m4.metric("Average total income", f"{data.TotalIncome.mean():,.0f}")

    colors = alt.Scale(domain=["Approved", "Rejected"], range=[TEAL, ROSE])
    a, b = st.columns([1, 1.4], gap="large")
    with a:
        bal = data["Outcome"].value_counts().rename_axis("Outcome").reset_index(name="count")
        st.altair_chart(alt.Chart(bal).mark_arc(innerRadius=60).encode(
            theta="count:Q", color=alt.Color("Outcome:N", scale=colors),
            tooltip=["Outcome", alt.Tooltip("count:Q", format=",")]).properties(title="Approved vs rejected", height=280),
            width="stretch")
    with b:
        cols = ["Credit_History", "Dependents", "Loan_Amount_Term", "ApplicantIncome", "CoapplicantIncome",
                "LoanAmount", "EMI", "LoanToIncome"]
        corr = data.assign(Approved=(data.Loan_Status == "Y").astype(int))[cols + ["Approved"]].corr().round(2)
        long = corr.reset_index().melt("index", var_name="other", value_name="corr")
        base = alt.Chart(long).encode(x=alt.X("other:N", title=None), y=alt.Y("index:N", title=None))
        st.altair_chart((base.mark_rect().encode(color=alt.Color("corr:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                                                                 legend=None)) +
                         base.mark_text(fontSize=10).encode(text=alt.Text("corr:Q", format=".2f"))
                         ).properties(title="Correlation between features", height=280), width="stretch")

    st.markdown("##### Explore one feature")
    cat_features = ["Credit_History", "Property_Area", "Education", "Married", "Gender", "Self_Employed", "Dependents"]
    num_features = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "TotalIncome", "LoanToIncome", "EMI"]
    feature = st.selectbox("Feature", cat_features + num_features)
    y01 = (data.Loan_Status == "Y").astype(int)
    if feature in cat_features:
        r = data.assign(y=y01).groupby(feature)["y"].agg(rate="mean", n="size").reset_index()
        r[feature] = r[feature].astype(str)
        st.altair_chart(alt.Chart(r).mark_bar(color=TEAL, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X(f"{feature}:N", title=feature, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("rate:Q", title="Approval rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            tooltip=[feature, alt.Tooltip("rate:Q", format=".1%"), alt.Tooltip("n:Q", format=",")]).properties(height=300),
            width="stretch")
    else:
        s = data[feature].clip(upper=data[feature].quantile(0.99))
        bins = pd.cut(s, 30)
        g = data.assign(bin=bins.apply(lambda i: i.mid), y=y01).groupby(["bin", "Outcome"], observed=True).size() \
                .reset_index(name="count")
        r = data.assign(bin=bins.apply(lambda i: i.mid), y=y01).groupby("bin", observed=True)["y"].mean().reset_index()
        d1, d2 = st.columns(2)
        d1.altair_chart(alt.Chart(g).mark_bar().encode(
            x=alt.X("bin:Q", title=feature), y=alt.Y("count:Q", title="Applicants"),
            color=alt.Color("Outcome:N", scale=colors), tooltip=["bin", "Outcome", "count"]
        ).properties(title=f"Distribution of {feature}", height=300), width="stretch")
        d2.altair_chart(alt.Chart(r).mark_line(point=True, color=TEAL).encode(
            x=alt.X("bin:Q", title=feature), y=alt.Y("y:Q", title="Approval rate", scale=alt.Scale(domain=[0, 1]),
                                                     axis=alt.Axis(format="%")),
            tooltip=["bin", alt.Tooltip("y:Q", format=".1%")]).properties(title="Approval rate across the range",
                                                                          height=300), width="stretch")

# ---- tab 3: model quality
with tab_model:
    st.markdown(f"#### Trained on {bundle['n_train']:,} applications and tested on {bundle['n_test']:,} unseen ones")
    st.dataframe(bundle["metrics"].style.format("{:.3f}").highlight_max(color="#CDEEE9"), width="stretch")
    e, f = st.columns(2, gap="large")
    with e:
        st.altair_chart(alt.Chart(bundle["roc"]).mark_line().encode(
            x="False positive rate:Q", y="True positive rate:Q", color="Model:N",
            tooltip=["Model", alt.Tooltip("False positive rate:Q", format=".2f"),
                     alt.Tooltip("True positive rate:Q", format=".2f")]).properties(title="ROC curves", height=320),
            width="stretch")
    with f:
        imp = bundle["importance"].head(10).rename_axis("Feature").reset_index(name="Importance")
        st.altair_chart(alt.Chart(imp).mark_bar(color=TEAL).encode(
            x=alt.X("Importance:Q"), y=alt.Y("Feature:N", sort="-x", title=None),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".3f")]).properties(
            title="What drives the decision (Random Forest)", height=320), width="stretch")
    cm = bundle["cm"]
    cmdf = pd.DataFrame({"Actual": ["Rejected", "Rejected", "Approved", "Approved"],
                         "Predicted": ["Rejected", "Approved", "Rejected", "Approved"],
                         "count": [cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]]})
    base = alt.Chart(cmdf).encode(x="Predicted:N", y="Actual:N")
    st.altair_chart((base.mark_rect().encode(color=alt.Color("count:Q", scale=alt.Scale(scheme="tealblues"), legend=None)) +
                     base.mark_text(fontSize=18).encode(text=alt.Text("count:Q", format=","))
                     ).properties(title="Confusion matrix (Gradient Boosting)", height=240, width=360))
