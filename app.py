"""Biparametric MRI and PSA calculator for preoperative EPE research."""
from io import BytesIO
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from scipy.special import expit, logit

intercept = -1.859
coef = {
    "f/tPSA": -0.368,
    "fPSA": 0.377,
    "mCCL": 1.054,
    "Capsular Bulge": 1.095,
    "Capsular loss": 1.107,
    "Capsular retraction": 0.701
}
mu_fpsa = 0.6659
sigma_fpsa = 0.9259
mu_ftpsa = -2.0339
sigma_ftpsa = 0.7558
mu_cc = 34.566
sigma_cc = 35.530
ranges = {
    "f/tPSA": (0.04, 0.77),
    "fPSA": (0.49, 21.88),
    "mCCL": (0.0, 105.0),
    "Capsular Bulge": (0, 1),
    "Capsular loss": (0, 1),
    "Capsular retraction": (0, 1)
}
binary_vars = ["Capsular Bulge", "Capsular loss", "Capsular retraction"]
var_display_names = {
    "f/tPSA": "Free/Total PSA",
    "fPSA": "Free PSA",
    "mCCL": "mCCL",
    "Capsular Bulge": "Capsular Bulge", # 原 Capsular Bulging
    "Capsular loss": "Capsular Loss",
    "Capsular retraction": "Capsular Retraction"
}

# ----- 分数计算函数（不变，仅修改判断变量名）-----
def get_lp(var, x_raw):
    if var == "mCCL":
        return coef[var] * (x_raw - mu_cc) / sigma_cc
    elif var == "fPSA":
        x_log = np.log(x_raw) if x_raw > 0 else np.log(1e-6)
        return coef[var] * (x_log - mu_fpsa) / sigma_fpsa
    elif var == "f/tPSA":
        x_log = np.log(x_raw) if x_raw > 0 else np.log(1e-6)
        return coef[var] * (x_log - mu_ftpsa) / sigma_ftpsa
    else:
        return coef[var] * x_raw

baseline_values = {}
for var in coef:
    if var == "f/tPSA":
        baseline_values[var] = ranges[var][1]
    else:
        baseline_values[var] = ranges[var][0]

lp_all_max = sum(get_lp(v, ranges[v][1]) for v in coef)
baseline_lp = sum(get_lp(v, baseline_values[v]) for v in coef)
logit_baseline = baseline_lp + intercept
logit_max = lp_all_max + intercept
max_prob = expit(logit_max)

TARGET_PROB = 0.9
if max_prob < TARGET_PROB:
    target_logit = np.log(TARGET_PROB / (1 - TARGET_PROB))
    extra_logit = target_logit - logit_max
    scale = 100 / (lp_all_max - baseline_lp)
    MAX_POINTS = 100 + extra_logit * scale
else:
    scale = 100 / (lp_all_max - baseline_lp)
    MAX_POINTS = 100
MAX_POINTS = int(np.ceil(MAX_POINTS / 10) * 10)

def calc_points(var, x_raw):
    base_lp = get_lp(var, baseline_values[var])
    return (get_lp(var, x_raw) - base_lp) * scale

def inv_calc_points(var, points):
    base_lp = get_lp(var, baseline_values[var])
    lp_val = points / scale + base_lp
    if var == "mCCL":
        return lp_val / coef[var] * sigma_cc + mu_cc
    elif var == "fPSA":
        log_x = lp_val / coef[var] * sigma_fpsa + mu_fpsa
        return np.exp(log_x)
    elif var == "f/tPSA":
        log_x = lp_val / coef[var] * sigma_ftpsa + mu_ftpsa
        return np.exp(log_x)
    else:
        return None


CUTOFF = 0.351
TEAL = "#007D79"
NAVY = "#173951"
LABELS = ["Free / total PSA ratio", "Free PSA (ng/mL)", "mCCL (mm)",
          "Capsular bulge", "Capsular loss", "Capsular retraction"]
EXAMPLES = {
    "Case 1": (0.305, 1.333, 24.6, False, True, True),
    "Case 2": (0.100, 4.760, 30.8, False, True, False),
}

def predict(case):
    score = sum(calc_points(k, v) for k, v in case.items())
    probability = float(expit(intercept + sum(get_lp(k, v) for k, v in case.items())))
    return score, probability

def load_case(name=None):
    values = EXAMPLES[name] if name else [None] * 6
    for key, value in zip(coef, values):
        st.session_state[key] = value
    st.session_state.pop("report", None)

def plot_details(case, score, probability):
    """Extend the points axes to include every displayed value, including extrapolations."""
    fig, (ax, curve) = plt.subplots(2, 1, figsize=(10, 8.6),
                                     gridspec_kw={"height_ratios": [2.2, 1]})
    fig.subplots_adjust(left=.24, right=.95, top=.94, bottom=.08, hspace=.55)
    ax.set_title("Case nomogram", loc="left", color=NAVY, weight="bold")
    all_points = [0, MAX_POINTS, score]
    for i, (key, label) in enumerate(zip(coef, LABELS)):
        low, high = ranges[key]
        low, high = min(low, case[key]), max(high, case[key])
        points = np.linspace(calc_points(key, low), calc_points(key, high),
                             2 if key in binary_vars else 4)
        all_points.extend(points)
        y = 6 - i
        ax.hlines(y, min(points), max(points), color="#81939F", lw=1.4)
        for pt in points:
            if key in binary_vars:
                tick = "Present" if pt == points[-1] else "Absent"
            else:
                val = inv_calc_points(key, pt)
                tick = f"{val:.2f}" if key != "mCCL" else f"{val:.1f}"
            ax.vlines(pt, y-.06, y+.06, color=NAVY)
            ax.annotate(tick, (pt, y), xytext=(0, -8), textcoords="offset points",
                        ha="center", va="top", fontsize=8)
        ax.plot(calc_points(key, case[key]), y, "o", color=TEAL, ms=6)
    ax.set_yticks(list(range(6, 0, -1)), LABELS)
    ax.set_ylim(.3, 6.6)
    ax.set_xlim(min(all_points)-3, max(all_points)+3)
    ax.set_xlabel("Points")
    lo, hi = min(0, score)-3, max(MAX_POINTS, score)+3
    xs = np.linspace(lo, hi, 220)
    curve.plot(xs, 100 * expit(logit_baseline + xs/scale), color=TEAL, lw=2)
    curve.axhline(CUTOFF*100, color="#9B691F", linestyle="--", lw=1)
    curve.annotate("35.1% threshold", (hi, CUTOFF*100), xytext=(-4,4),
                   textcoords="offset points", ha="right", fontsize=8)
    curve.scatter(score, 100*probability, color=NAVY, zorder=3)
    curve.set(xlabel="Total points", ylabel="EPE probability (%)", ylim=(0,100), xlim=(lo,hi))
    for axis in (ax, curve):
        axis.spines[["top","right","left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    return fig

def make_report(case, score, probability, dpi):
    fig = plot_details(case, score, probability)
    try:
        fig.subplots_adjust(top=.78)
        group = "High" if probability >= CUTOFF else "Low"
        fig.text(.06,.965,"Preoperative EPE risk assessment", fontsize=18, weight="bold",color=NAVY)
        fig.text(.06,.925,f"EPE probability {probability:.1%}    |    {group} risk (threshold 35.1%)    |    Total points {score:.1f}")
        fig.text(.06,.89,f"Free PSA {case['fPSA']:.3f} ng/mL    |    Free / total PSA {case['f/tPSA']:.3f}    |    mCCL {case['mCCL']:.1f} mm")
        signs = [f"{k}: {'present' if case[k] else 'absent'}" for k in binary_vars]
        fig.text(.06,.855,"    ".join(signs),fontsize=10)
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white",bbox_inches="tight")
        return buf.getvalue()
    finally:
        plt.close(fig)

def main():
    st.set_page_config(page_title="EPE Risk Calculator", layout="wide")
    st.markdown("""<style>
    .block-container{max-width:1190px;padding-top:2.4rem}
    .result{background:#edf6f5;border-left:4px solid #007D79;border-radius:8px;
    padding:1.4rem 1.6rem;margin:.4rem 0 1rem;color:#173951}
    .prob{font-size:clamp(42px,5vw,70px);font-weight:650;line-height:1.2;letter-spacing:-.04em}
    .track{position:relative;height:7px;background:#cadcdb;margin:1rem 0 .4rem;border-radius:6px}
    .cut,.marker{position:absolute;transform:translateX(-50%)}.cut{height:19px;
    top:-6px;border-left:2px dashed #745b38}.marker{height:13px;width:13px;top:-3px;
    border-radius:50%;background:#173951}.ends{display:flex;justify-content:space-between;font-size:.8rem}
    </style>""",unsafe_allow_html=True)
    st.title("Extraprostatic extension risk calculator")
    st.caption("Preoperative assessment using biparametric MRI and serum PSA")
    left, right = st.columns([1.2,1],gap="large")
    with left:
        st.subheader("Patient inputs")
        buttons=st.columns(3)
        for column, name in zip(buttons, EXAMPLES):
            column.button("Load "+name.lower(),on_click=load_case,args=(name,))
        buttons[2].button("Reset",on_click=load_case)
        a,b=st.columns(2)
        a.number_input("Free PSA (ng/mL)",.1,30.,value=None,step=.001,format="%.3f",key="fPSA")
        b.number_input("Free / total PSA ratio",.01,1.,value=None,step=.001,format="%.3f",key="f/tPSA",help="Enter 0.10 for 10%.")
        st.number_input("mCCL (mm)",0.,200.,value=None,step=.1,format="%.1f",key="mCCL",
                        help="Maximum curvilinear tumor–capsule contact length across axial, sagittal and coronal T2-weighted images.")
        for key, label in zip(binary_vars,LABELS[3:]):
            st.radio(label,[False,True],index=None,format_func=lambda v:"Present" if v else "Absent",
                     horizontal=True,key=key)
    case={k:st.session_state.get(k) for k in coef}
    with right:
        st.subheader("Risk estimate")
        if any(v is None for v in case.values()):
            st.info("Complete all six inputs or load an example case.")
            return
        score,p=predict(case)
        level="High" if p>=CUTOFF else "Low"
        color="#884A13" if p>=CUTOFF else TEAL
        st.markdown(f"""<div class="result">Predicted EPE probability<div class="prob">{p:.1%}</div>
        <strong style="color:{color}">{level} risk</strong> · Study threshold 35.1%
        <div class="track"><i class="cut" style="left:35.1%"></i><i class="marker" style="left:{100*p:.5f}%"></i></div>
        <div class="ends"><span>0%</span><span>100%</span></div></div>""",unsafe_allow_html=True)
        st.markdown(f"**Nomogram total**　{score:.1f} points")
        signs=[label for key,label in zip(binary_vars,LABELS[3:]) if case[key]]
        st.caption("Capsular findings present: "+(", ".join(signs) if signs else "None"))
        if any(not ranges[k][0]<=case[k]<=ranges[k][1] for k in coef):
            st.caption("An input falls outside the original nomogram display range. The plot extends to include it.")
        dpi=st.selectbox("Report resolution", [300,600], format_func=lambda x:f"{x} DPI")
        stamp=(tuple(case.values()),dpi)
        if st.button("Prepare case report"):
            with st.spinner("Preparing the image…"):
                st.session_state.report=(stamp,make_report(case,score,p,dpi))
        report=st.session_state.get("report")
        if report and report[0]==stamp:
            st.download_button("Download case report (PNG)",report[1],"EPE_case_report.png","image/png")
    if st.toggle("Show case nomogram and score-to-probability curve"):
        fig=plot_details(case,score,p)
        try:
            st.pyplot(fig)
        finally:
            plt.close(fig)
    st.caption("Research model for prostate cancer. Risk groups use the study-defined cutoff.")

if __name__ == "__main__":
    main()

