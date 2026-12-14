import os, pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Staff Turnover Predictor", page_icon="👥", layout="centered")
HERE = os.path.dirname(os.path.abspath(__file__))

st.markdown("""
<style>
.stApp {background: linear-gradient(180deg,#f5f7ff 0%,#ffffff 60%);}
.block-container {max-width: 820px; padding-top: 2rem;}
.hero {background: linear-gradient(135deg,#4f46e5,#7c3aed); color:#fff; padding:28px 30px;
       border-radius:20px; box-shadow:0 10px 30px rgba(79,70,229,.25); margin-bottom:22px;}
.hero h1 {color:#fff; margin:0 0 6px 0; font-size:2rem;}
.hero p {margin:0; opacity:.92; font-size:1.05rem;}
.card {background:#fff; border-radius:16px; padding:20px 22px; box-shadow:0 4px 18px rgba(0,0,0,.06);
       border:1px solid #eceefb; margin-bottom:16px;}
.card h3 {margin-top:0; color:#3730a3;}
.result {text-align:center; padding:28px; border-radius:20px; color:#fff; margin-top:10px;}
.result .big {font-size:3.4rem; font-weight:800; line-height:1.1;}
.result .lbl {font-size:1.05rem; opacity:.95;}
.bar {background:#e5e7eb; border-radius:99px; height:14px; overflow:hidden; margin:8px 0 4px;}
.bar > div {height:100%; border-radius:99px;}
.small {color:#6b7280; font-size:.9rem;}
div.stButton > button {background:linear-gradient(135deg,#4f46e5,#7c3aed); color:#fff; border:0;
       border-radius:12px; padding:.75rem 1rem; font-size:1.1rem; font-weight:600; width:100%;}
div.stButton > button:hover {filter:brightness(1.08); color:#fff;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    with open(os.path.join(HERE, "company_model.pkl"), "rb") as f:
        return pickle.load(f)

@st.cache_data
def typical_rate():
    d = pd.read_csv(os.path.join(HERE, "messy_company_job_dataset_500_rows.csv"))
    emp = pd.to_numeric(d["No. of Current Employees"].astype(str).str.replace(",", ""), errors="coerce")
    return float((d["Employee Left Count"] / emp).median())

bundle = load_model()
model, features = bundle["model"], bundle["features"]
avg_rate = typical_rate()

st.markdown("""<div class="hero"><h1>👥 Staff Turnover Predictor</h1>
<p>Estimate how many employees a company may lose, just by answering a few simple questions.</p></div>""",
            unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔮 Predict", "ℹ️ How it works"])

with tab1:
    st.markdown('<div class="card"><h3>🏢 About the company</h3>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    employees = c1.number_input("Total employees now", 100, 100000, 10000, step=100,
                                help="How many people work at the company today.")
    branches = c2.number_input("Number of branches", 1, 60, 10, help="Offices or locations.")
    age = c1.number_input("Company age (years)", 0, 80, 15, help="Years since the company started.")
    rating = c2.slider("Company rating (1–5 stars)", 1.0, 5.0, 3.5, 0.1,
                       help="How employees or the public rate the company.")
    st.markdown('</div><div class="card"><h3>💼 About the job</h3>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    salary = c3.number_input("Yearly salary (₹ lakhs)", 0.5, 30.0, 6.0, step=0.5,
                             help="Example: 6 means ₹6,00,000 per year.")
    emp_type = c4.selectbox("Job type", ["full time", "contract", "internship"],
                            format_func=lambda x: x.title())
    work_mode = c3.selectbox("Where do they work?", ["office", "hybrid", "wfh"],
                             format_func=lambda x: {"office": "🏢 Office", "hybrid": "🔀 Hybrid", "wfh": "🏠 Work from home"}[x])
    exp = c4.selectbox("Experience needed", ["Fresher", "Entry level", "Internship", "0-1 years", "0–2 yrs"])
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("✨ Show my prediction"):
        row = dict.fromkeys(features, 0)
        row.update(employees=employees, branches=branches, rating=rating, salary_lpa=salary, company_age=age)
        for k in (f"work_mode_{work_mode}", f"exp_{exp}", f"emp_type_{emp_type}"):
            if k in row:
                row[k] = 1
        pred = max(0.0, float(model.predict(pd.DataFrame([row])[features])[0]))
        rate = pred / employees
        ratio = rate / avg_rate if avg_rate else 1
        if ratio < 0.8:
            level, color, msg = "Low turnover", "#10b981", "Fewer people are expected to leave than at a typical company."
        elif ratio <= 1.25:
            level, color, msg = "Normal turnover", "#f59e0b", "About the same number of people are expected to leave as at a typical company."
        else:
            level, color, msg = "High turnover", "#ef4444", "More people are expected to leave than at a typical company."

        st.markdown(f"""<div class="result" style="background:{color}">
            <div class="lbl">Employees likely to leave</div>
            <div class="big">{pred:,.0f}</div>
            <div class="lbl">{level} · about {rate:.0%} of the team</div></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="card" style="margin-top:16px">
            <b>What this means:</b> {msg}
            <div class="small" style="margin-top:10px">This company</div>
            <div class="bar"><div style="width:{min(rate*100,100):.0f}%;background:{color}"></div></div>
            <div class="small">Typical company: about {avg_rate:.0%} of the team</div>
            <div class="bar"><div style="width:{min(avg_rate*100,100):.0f}%;background:#6366f1"></div></div>
            </div>""", unsafe_allow_html=True)
        st.caption("⚠️ This is a rough estimate to help you compare companies, not an exact number.")

with tab2:
    st.markdown("""<div class="card"><h3>How does it work?</h3>
    <p>The model learned from a list of <b>500 company job postings</b> (cleaned and fixed first).
    It looked at how many employees each company has, its rating, salary, age and job type,
    and how many people left.</p>
    <p>Now you tell it about a company, and it gives its best guess of how many people may leave.</p></div>
    <div class="card"><h3>What matters most?</h3>
    <p>👉 <b>Company size</b> matters the most. Bigger companies simply have more people leaving.
    Branches, company age, salary and rating matter a little.</p></div>
    <div class="card"><h3>How accurate is it?</h3>
    <p>It is a <b>rough guide</b>, not a promise. It explains a bit under half of the differences
    between companies, so please use it for comparing, not for big decisions.</p></div>""",
    unsafe_allow_html=True)
