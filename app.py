from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from analytics.ardl import run_ardl
from analytics.banking import banking_dashboard
from analytics.ml import run_tree_models
from analytics.portfolio import run_portfolio
from analytics.reporting import make_report
from analytics.trading import run_trading

st.set_page_config(page_title="FINLAB | Financial Analytics Studio", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
ROOT=Path(__file__).parent
IDFC=ROOT/"sample_data"/"IDFC Bank Group 7.xlsx"

# ---------------------------- visual identity --------------------------------
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root{--ink:#111B32;--muted:#68758B;--line:#E5EAF2;--blue:#315CFF;--navy:#101B35;--paper:#F5F7FB}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}.stApp{background:var(--paper);color:var(--ink)}
[data-testid="stMainBlockContainer"]{max-width:1440px;padding:2rem 3rem 4rem}
section[data-testid="stSidebar"]{background:var(--navy);border-right:1px solid #26334E}
section[data-testid="stSidebar"] *{color:#E8EDF8} section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#AAB7D0}
section[data-testid="stSidebar"] button{border:1px solid transparent;border-radius:12px;min-height:44px}
section[data-testid="stSidebar"] button[kind="primary"]{background:#263B70;border-color:#3B5594}
section[data-testid="stSidebar"] button[kind="secondary"]{background:transparent}
.brand{display:flex;gap:12px;align-items:center;padding:10px 8px 25px}.brandmark{width:42px;height:42px;border-radius:14px;background:#315CFF;display:grid;place-items:center;color:white;font-size:23px;font-weight:800}
.brandname{font:800 18px Manrope;color:white;letter-spacing:-.5px}.brandsub{font:500 10px 'DM Mono';color:#91A2C6;letter-spacing:1.7px}
.slabel{color:#7182A6;font:500 10px 'DM Mono';letter-spacing:1.8px;margin:18px 8px 8px}
h1,h2,h3{font-family:Manrope,sans-serif;letter-spacing:-.7px;color:var(--ink)}h1{font-size:2.4rem!important;font-weight:800!important}
.eyebrow{color:var(--blue);font:600 10px 'DM Mono';letter-spacing:2px;text-transform:uppercase;margin-bottom:8px}
.hero{background:linear-gradient(118deg,#111D39,#20396D 68%,#315CFF 140%);border-radius:24px;padding:38px 42px;color:white;margin-bottom:24px;position:relative;overflow:hidden}
.hero h1{color:white!important;font-size:2.7rem!important;line-height:1.1;margin:8px 0 12px}.hero p{color:#D4DDF1;max-width:720px;font-size:14px;line-height:1.7}.hero .eyebrow{color:#B8C9FF}
.hero-stat{display:inline-block;margin:16px 22px 0 0;color:#DDE6FA;font-size:11px}.hero-stat b{display:block;color:white;font:800 20px Manrope}
.toolcard{background:white;border:1px solid var(--line);border-radius:18px;padding:20px;min-height:200px;box-shadow:0 5px 18px #10182808}
.toolicon{width:38px;height:38px;border-radius:12px;background:#EEF2FF;color:#315CFF;display:grid;place-items:center;font-size:20px;margin-bottom:13px}
.toolcard h3{font-size:16px;margin:0 0 7px}.toolcard p{font-size:12px;line-height:1.55;color:#68758B;min-height:40px}.need{border-top:1px solid #EDF0F4;padding-top:10px;margin-top:10px;font-size:10px;color:#475467}
.panel{background:white;border:1px solid var(--line);border-radius:18px;padding:21px 23px;margin:14px 0}
.step{display:flex;gap:11px;align-items:center;margin-bottom:13px}.stepn{width:27px;height:27px;border-radius:9px;background:#EEF2FF;color:#315CFF;display:grid;place-items:center;font:700 11px 'DM Mono'}.stept{font:700 14px Manrope;color:#17233E}.stepd{font-size:11px;color:#7A8498}
.dataset{border:1px dashed #AAB7D0;background:#F8FAFF;border-radius:13px;padding:13px 15px;font-size:12px;line-height:1.6;color:#475467}.dataset b{color:#17233E}
.hint{background:#EFF4FF;border-left:3px solid #315CFF;padding:11px 14px;border-radius:0 9px 9px 0;font-size:11px;color:#344563;line-height:1.6;margin:10px 0}
.warnhint{background:#FFF8E8;border-left:3px solid #E4A72C;padding:11px 14px;border-radius:0 9px 9px 0;font-size:11px;color:#694B12;line-height:1.6;margin:10px 0}
div[data-testid="stMetric"]{background:#F8FAFC;border:1px solid #E8EDF4;padding:13px 15px;border-radius:13px}div[data-testid="stMetricLabel"]{font-size:11px;color:#68758B}div[data-testid="stMetricValue"]{font-family:Manrope;font-weight:800;color:#17233E}
.stButton>button,.stDownloadButton>button{border-radius:11px;min-height:41px;font-weight:700}.stButton>button[kind="primary"],.stDownloadButton>button[kind="primary"]{background:#315CFF;border-color:#315CFF;color:white}
.stTabs [data-baseweb="tab-list"]{gap:8px;border-bottom:1px solid #E6EAF0}.stTabs [data-baseweb="tab"]{border-radius:9px 9px 0 0;padding:9px 13px}.stTabs [aria-selected="true"]{color:#315CFF!important;border-bottom:2px solid #315CFF}
div[data-testid="stFileUploader"]{background:#F8FAFF;border:1px dashed #AAB7D0;border-radius:13px;padding:9px}footer{visibility:hidden}
</style>
""",unsafe_allow_html=True)

NAV={"Overview":"⌂","Machine Learning":"◈","Econometrics (ARDL)":"⌁","Portfolio Lab":"◉","Trading Lab":"↗","Banking Analysis":"▤","Report Studio":"▧"}
st.session_state.setdefault("page","Overview")
st.session_state.setdefault("data",{})
st.session_state.setdefault("labels",{})
st.session_state.setdefault("results",{})

def nav(page): st.session_state.page=page; st.rerun()
def step(n,title,desc=""):
    st.markdown(f'<div class="step"><div class="stepn">{n}</div><div><div class="stept">{title}</div><div class="stepd">{desc}</div></div></div>',unsafe_allow_html=True)
def intro(kicker,title,desc):
    st.markdown(f'<div class="eyebrow">{kicker}</div>',unsafe_allow_html=True);st.title(title);st.markdown(f'<p style="color:#68758B;font-size:14px;max-width:850px;margin-top:-8px">{desc}</p>',unsafe_allow_html=True)
def panel_end(): st.markdown('</div>',unsafe_allow_html=True)
def pct(x): return f"{x:.2%}"
def show(df): st.dataframe(df,use_container_width=True,hide_index=True)
def bar(df,cat,val):
    c=alt.Chart(df).mark_bar(cornerRadiusEnd=5,color="#315CFF").encode(y=alt.Y(f"{cat}:N",sort="-x",title=None,axis=alt.Axis(labelLimit=240)),x=alt.X(f"{val}:Q",title=None,axis=alt.Axis(gridColor="#EDF0F5")),tooltip=[cat,alt.Tooltip(val,format=".4f")]).properties(height=max(150,32*len(df)))
    st.altair_chart(c,use_container_width=True)

# ---------------------------- contextual examples ----------------------------
def sample_ml(n=1400,seed=17):
    r=np.random.default_rng(seed); income=r.lognormal(10.7,.48,n); credit=r.normal(680,65,n).clip(350,850); dti=r.beta(2.2,5,n)*.85; years=r.integers(0,25,n); loan=r.lognormal(11,.55,n)
    z=-3-(credit-650)/95+4*dti+.000008*loan-.018*years; p=1/(1+np.exp(-z)); y=r.binomial(1,p)
    return pd.DataFrame({"Income":income.round(0),"Credit_Score":credit.round(0),"Debt_to_Income":dti.round(3),"Employment_Years":years,"Loan_Amount":loan.round(0),"Default":y})
def sample_ardl(n=140,seed=22):
    r=np.random.default_rng(seed);g=np.zeros(n);rate=np.zeros(n);credit=np.zeros(n)
    for i in range(1,n):g[i]=.55*g[i-1]+r.normal(0,.8);rate[i]=.8*rate[i-1]+r.normal(0,.35);credit[i]=.55*credit[i-1]+.28*g[i-1]-.18*rate[i-1]+r.normal(0,.65)
    return pd.DataFrame({"Quarter":pd.period_range("1991Q1",periods=n,freq="Q").astype(str),"Credit_Growth":credit,"GDP_Growth":g,"Policy_Rate":rate})
def sample_returns(n=756,seed=9):
    r=np.random.default_rng(seed);names=["Banking","IT","Pharma","Energy","Gold","Government Bonds"];mu=np.array([.00042,.00055,.00048,.00038,.00022,.00012]);vol=np.array([.014,.017,.013,.016,.009,.0035]);corr=np.array([[1,.55,.48,.5,.05,-.08],[.55,1,.52,.4,.02,-.1],[.48,.52,1,.35,.08,0],[.5,.4,.35,1,.1,-.12],[.05,.02,.08,.1,1,.15],[-.08,-.1,0,-.12,.15,1]])
    a=r.multivariate_normal(mu,np.outer(vol,vol)*corr,n);d=pd.DataFrame(a,columns=names);d.insert(0,"Date",pd.bdate_range("2023-01-02",periods=n));return d
def sample_prices(n=900,seed=33):
    r=np.random.default_rng(seed);reg=np.r_[np.full(260,.0007),np.full(180,-.00055),np.full(260,.00085),np.full(n-700,.0001)];p=100*np.cumprod(1+reg+r.normal(0,.011,n));return pd.DataFrame({"Date":pd.bdate_range("2022-01-03",periods=n),"Close":p})

def load_data(key,description,demo=None,bank=False):
    current=st.session_state.data.get(key);st.markdown('<div class="panel">',unsafe_allow_html=True);step("1","Choose your dataset","Use the example to see how the tool works, or upload a file that matches the description.")
    st.markdown(f'<div class="dataset">{description}</div>',unsafe_allow_html=True)
    options=[]
    if bank and IDFC.exists(): options.append("IDFC First Bank sample workbook")
    if demo is not None: options.append("Built-in example dataset")
    options.append("Upload my own CSV / Excel file")
    source=st.radio("Where should the data come from?",options,horizontal=True,key=f"{key}_source")
    df=None;label=None
    if source=="Upload my own CSV / Excel file":
        f=st.file_uploader("Choose a CSV or Excel workbook",type=["csv","xlsx"],key=f"{key}_file")
        if f is not None:
            try:
                if f.name.lower().endswith(".csv"): df=pd.read_csv(f);label=f.name
                else:
                    x=pd.ExcelFile(f);sheet=st.selectbox("Select worksheet",x.sheet_names,key=f"{key}_sheet");header=st.checkbox("First row contains column headings",True,key=f"{key}_header");df=pd.read_excel(f,sheet_name=sheet,header=0 if header else None);label=f"{f.name} · {sheet}"
            except Exception as e: st.error(f"Unable to read the file: {e}")
    elif source.startswith("IDFC"):
        try:df=pd.read_excel(IDFC,header=None);label="IDFC First Bank · Bloomberg highlights"
        except Exception as e:st.error(str(e))
    elif demo is not None:df=demo.copy();label="Built-in simulated example"
    if df is not None:st.session_state.data[key]=df;st.session_state.labels[key]=label
    elif current is not None:df=current;label=st.session_state.labels.get(key,"Previously loaded dataset");st.caption(f"Still using **{label}**")
    if df is not None:
        a,b,c=st.columns(3);a.metric("Rows",f"{len(df):,}");b.metric("Columns",df.shape[1]);c.metric("Missing cells",f"{int(df.isna().sum().sum()):,}")
        with st.expander("Preview the dataset"):show(df.head(12))
        st.caption(f"Loaded: **{label}**")
    panel_end();return df,label

def save_result(name,label,result):st.session_state.results[name]={"label":label,"result":result}

# -------------------------------- sidebar ------------------------------------
with st.sidebar:
    st.markdown('<div class="brand"><div class="brandmark">◈</div><div><div class="brandname">FINLAB</div><div class="brandsub">FINANCIAL ANALYTICS</div></div></div>',unsafe_allow_html=True)
    st.markdown('<div class="slabel">WORKSPACE</div>',unsafe_allow_html=True)
    for name,icon in NAV.items():
        if st.button(f"{icon}   {name}",key=f"nav_{name}",use_container_width=True,type="primary" if st.session_state.page==name else "secondary"):nav(name)
    st.markdown(f'<div class="slabel">SESSION PROGRESS</div><div style="font-size:24px;font-weight:800;color:white">{len(st.session_state.results)} <span style="font-size:11px;color:#91A2C6;font-weight:500">analyses completed</span></div>',unsafe_allow_html=True)
    st.markdown('<div style="margin-top:25px;padding:13px;border:1px solid #344261;border-radius:13px;background:#162442;color:#AAB7D0;font-size:11px;line-height:1.6"><b style="color:white">Not sure what to upload?</b><br>Choose the built-in example inside any workbench. It is already formatted for that analysis.</div>',unsafe_allow_html=True)

page=st.session_state.page
# -------------------------------- overview -----------------------------------
if page=="Overview":
    st.markdown('<div class="hero"><div class="eyebrow">YOUR FINANCIAL ANALYTICS WORKSPACE</div><h1>From raw data to<br>clear financial insight.</h1><p>Explore predictive models, econometric relationships, Markowitz portfolio optimisation and trading strategies — in one guided workspace. Every tool tells you exactly what data it needs.</p><div class="hero-stat"><b>06</b>analysis workbenches</div><div class="hero-stat"><b>01</b>guided workflow</div><div class="hero-stat"><b>DOCX</b>report export</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">CHOOSE YOUR ANALYSIS</div>',unsafe_allow_html=True)
    cards=[("Machine Learning","◈","Compare Decision Tree, Random Forest, Extra Trees and boosting models.","One row per case · target + predictor columns"),("Econometrics (ARDL)","⌁","Estimate short- and long-run relationships between time series.","Time-ordered numeric series · one Y + X columns"),("Portfolio Lab","◉","Use Markowitz mean–variance optimisation to find efficient allocations.","Periodic asset returns · one column per asset"),("Trading Lab","↗","Backtest a moving-average and RSI strategy against buy-and-hold.","Dated market prices · date + close-price columns"),("Banking Analysis","▤","Explore bank financial highlights, growth and analyst estimates.","Bloomberg-style financial highlights workbook"),("Report Studio","▧","Collect completed analyses into a formatted Word report.","No extra dataset · uses your session")]
    for row in (cards[:3],cards[3:]):
        cols=st.columns(3,gap="medium")
        for col,(name,ico,desc,need) in zip(cols,row):
            with col:
                st.markdown(f'<div class="toolcard"><div class="toolicon">{ico}</div><h3>{name}</h3><p>{desc}</p><div class="need"><b>DATA NEEDED</b><br>{need}</div></div>',unsafe_allow_html=True)
                if st.button(f"Open {name} →",key=f"open_{name}",use_container_width=True):nav(name)
    st.markdown('<div class="panel"><b>HOW TO USE FINLAB</b><br><br>01 &nbsp; Pick a workbench &nbsp;&nbsp; → &nbsp;&nbsp; 02 &nbsp; Choose its built-in example or upload your matching data &nbsp;&nbsp; → &nbsp;&nbsp; 03 &nbsp; Run the analysis, interpret the output and export your report.</div>',unsafe_allow_html=True)

# ------------------------------- machine learning ---------------------------
elif page=="Machine Learning":
    intro("PREDICTIVE MODELLING","Machine Learning","Compare tree-based models on unseen test data. Pick an outcome, choose predictors and see which model performs best.")
    df,label=load_data("ml","<b>Upload:</b> one row per borrower, customer or company. Include one outcome column to predict (for example <i>Default</i>) and other columns describing each case. The example is a simulated retail-loan dataset with income, credit score, debt-to-income, employment and loan amount.",sample_ml())
    if df is not None:
        st.markdown('<div class="panel">',unsafe_allow_html=True);step("2","Define the prediction","Choose the target and the columns the model can learn from.")
        cols=list(df.columns);default=cols.index("Default") if "Default" in cols else len(cols)-1;a,b=st.columns(2);target=a.selectbox("What do you want to predict?",cols,index=default,key="ml_target")
        auto=not(pd.api.types.is_numeric_dtype(df[target]) and df[target].nunique()>15);task=b.radio("Prediction type",["Classification","Regression"],index=0 if auto else 1,horizontal=True,key="ml_task")
        feats=st.multiselect("Predict it using these columns",[x for x in cols if x!=target],default=[x for x in cols if x!=target],key="ml_features")
        with st.expander("Advanced settings"):test=st.slider("Rows held back for testing",.15,.4,.25,.05);seed=st.number_input("Random seed",1,9999,42)
        run=st.button("Run model comparison →",type="primary",key="ml_run");panel_end()
        if run:
            try:
                with st.spinner("Training and testing models…"):
                    r=run_tree_models(df,target,feats,task.lower(),test,int(seed));r["nobs"]=len(df.dropna(subset=[target]));save_result("Machine Learning",label,r)
            except Exception as e:st.error(str(e))
        saved=st.session_state.results.get("Machine Learning")
        if saved and saved["label"]==label:
            r=saved["result"];m=r["metrics"];pm=r["primary_metric"];best=m.set_index("Model").loc[r["best_model"]]
            st.markdown('<div class="panel">',unsafe_allow_html=True);step("3","Your results","The winner is selected using data that was held back from model training.")
            k=st.columns(4);k[0].metric("Best model",r["best_model"]);k[1].metric(pm,f"{best[pm]:.3f}");k[2].metric("Observations",f"{r['nobs']:,}");k[3].metric("Models compared",len(m))
            st.markdown("#### Model leaderboard");leader=m[["Model",pm]].sort_values(pm,ascending=pm in ["RMSE","MAE"]);bar(leader,"Model",pm)
            with st.expander("Full performance metrics"):show(m.round(4))
            if r.get("importance") is not None:
                st.markdown("#### Most influential predictors");imp=r["importance"].copy();imp["Feature"]=imp["Feature"].str.replace("num__","",regex=False).str.replace("cat__","",regex=False);bar(imp.head(12),"Feature","Importance")
            if r.get("confusion") is not None:st.markdown("#### Confusion matrix");show(r["confusion"])
            st.info(r["notes"]);panel_end()

# -------------------------------- ARDL ---------------------------------------
elif page=="Econometrics (ARDL)":
    intro("TIME-SERIES ECONOMETRICS","ARDL modelling","Estimate how a dependent series responds to its own past values and to explanatory variables, including long-run multipliers.")
    df,label=load_data("ardl","<b>Upload:</b> a time-series table with one row per month, quarter or year. Include at least two numeric columns: one dependent variable (Y) and one or more explanatory variables (X). Rows must be oldest to newest. The example uses quarterly macroeconomic series.",sample_ardl())
    if df is not None:
        nums=df.select_dtypes(include="number").columns.tolist();st.markdown('<div class="panel">',unsafe_allow_html=True);step("2","Specify your ARDL model","Choose the series you want to explain and its potential drivers.")
        if len(nums)<2:st.error("ARDL requires at least two numeric columns.")
        else:
            a,b=st.columns(2);y=a.selectbox("Dependent variable (Y)",nums,index=nums.index("Credit_Growth") if "Credit_Growth" in nums else 0);xs=b.multiselect("Explanatory variables (X)",[x for x in nums if x!=y],default=[x for x in nums if x!=y][:2]);order=st.selectbox("Time order",["Rows already oldest → newest"]+list(df.columns))
            with st.expander("Lag selection options"):
                a,b,c=st.columns(3);p=a.slider("Maximum Y lags",1,8,2);q=b.slider("Maximum X lags",0,8,2);ic=c.selectbox("Selection criterion",["aic","bic","hqic"])
            run=st.button("Estimate ARDL model →",type="primary",key="ardl_run")
        panel_end()
        if len(nums)>=2 and run:
            try:r=run_ardl(df if order.startswith("Rows") else df.sort_values(order),y,xs,p,q,ic);save_result("ARDL",label,r)
            except Exception as e:st.error(str(e))
        saved=st.session_state.results.get("ARDL")
        if saved and saved["label"]==label:
            r=saved["result"];st.markdown('<div class="panel">',unsafe_allow_html=True);step("3","Model results","Review the chosen lag structure and estimated long-run relationship.")
            a,b,c=st.columns(3);a.metric("Observations",r["nobs"]);b.metric("AIC",f"{r['aic']:.2f}");c.metric("BIC",f"{r['bic']:.2f}");st.markdown(f"**Selected lag order:** `{r['model_order']}`");st.markdown("#### Long-run multipliers");show(r["long_run"].round(4));st.caption("Long-run multipliers summarise the equilibrium association implied by the ARDL coefficients; they do not establish causality.")
            with st.expander("Full model summary"):st.code(r["summary"])
            panel_end()

# ----------------------------- Markowitz portfolio --------------------------
elif page=="Portfolio Lab":
    intro("MARKOWITZ MEAN–VARIANCE FRAMEWORK","Portfolio optimisation","Build a portfolio from historical asset returns. The Markowitz engine estimates expected returns and the covariance matrix, then solves for minimum-variance and maximum-Sharpe allocations.")
    df,label=load_data("portfolio","<b>Upload:</b> a wide matrix of periodic asset returns. Each row is a date/period; each asset has its own numeric column. Returns must be decimals (0.01 = +1%), not prices or percentage numbers. Minimum two assets and 30 observations. The example contains six simulated asset classes.",sample_returns())
    if df is not None:
        nums=df.select_dtypes(include="number").columns.tolist();st.markdown('<div class="panel">',unsafe_allow_html=True);step("2","Set your investment universe","Choose assets, return frequency and risk-free rate.")
        assets=st.multiselect("Assets to include",nums,default=nums[:min(6,len(nums))],key="pf_assets");a,b=st.columns(2);freq=a.selectbox("Return frequency",["Daily","Weekly","Monthly","Quarterly"]);periods={"Daily":252,"Weekly":52,"Monthly":12,"Quarterly":4}[freq];rf=b.number_input("Annual risk-free rate (%)",0.,30.,4.,.25)/100
        st.markdown('<div class="hint"><b>Markowitz model:</b> long-only optimisation; portfolio weights sum to 100%. The efficient frontier shows the best estimated return at each risk level.</div>',unsafe_allow_html=True);run=st.button("Optimise with Markowitz →",type="primary",key="pf_run");panel_end()
        if run:
            try:save_result("Portfolio",label,run_portfolio(df[assets],periods,rf))
            except Exception as e:st.error(str(e))
        saved=st.session_state.results.get("Portfolio")
        if saved and saved["label"]==label:
            r=saved["result"];w=r["weights"];st.markdown('<div class="panel">',unsafe_allow_html=True);step("3","Efficient portfolio results","Compare the key Markowitz solutions and inspect historical asset risk.")
            a,b,c=st.columns(3);a.metric("Maximum Sharpe ratio",f"{r['max_sharpe']:.3f}");b.metric("Minimum annual volatility",pct(r["min_volatility"]));c.metric("Assets selected",len(w));tabs=st.tabs(["Optimal allocations","Efficient frontier","Asset risk"])
            with tabs[0]:
                a,b=st.columns(2)
                with a:st.markdown("**Minimum-variance portfolio**");bar(w[w["Minimum Variance Weight"]>.001][["Asset","Minimum Variance Weight"]],"Asset","Minimum Variance Weight")
                with b:st.markdown("**Maximum-Sharpe portfolio**");bar(w[w["Maximum Sharpe Weight"]>.001][["Asset","Maximum Sharpe Weight"]],"Asset","Maximum Sharpe Weight")
                show(w.round(4))
            with tabs[1]:
                fr=r["frontier"]
                if len(fr):
                    ch=alt.Chart(fr).mark_line(color="#315CFF",strokeWidth=3).encode(x=alt.X("Volatility:Q",axis=alt.Axis(format="%",title="Annualised volatility (risk)")),y=alt.Y("Return:Q",axis=alt.Axis(format="%",title="Annualised expected return")),tooltip=[alt.Tooltip("Return:Q",format=".2%"),alt.Tooltip("Volatility:Q",format=".2%"),alt.Tooltip("Sharpe:Q",format=".3f")]).properties(height=370);st.altair_chart(ch,use_container_width=True)
                else:st.warning("No feasible efficient-frontier points were found for this selection.")
            with tabs[2]:show(r["risk"].reset_index(names="Asset").round(4));st.caption("VaR and CVaR are historical estimates from the selected sample, not forward-looking loss guarantees.")
            st.markdown('<div class="warnhint"><b>Interpretation:</b> Markowitz allocations can change substantially when expected returns or covariances change. This is an academic optimisation output, not a personal investment recommendation.</div>',unsafe_allow_html=True);panel_end()

# -------------------------------- trading ------------------------------------
elif page=="Trading Lab":
    intro("QUANTITATIVE STRATEGY TESTING","Trading strategy lab","Backtest a moving-average trend strategy with an RSI filter. Compare its performance with buy-and-hold and inspect the trading signals.")
    df,label=load_data("trading","<b>Upload:</b> historical market prices with one row per trading day, a date column and a positive close/adjusted-close price column. This tool needs prices, not returns. The example is simulated.",sample_prices())
    if df is not None:
        st.markdown('<div class="panel">',unsafe_allow_html=True);step("2","Configure the backtest","Select date and price fields, then define the moving-average rule.")
        cols=list(df.columns);dc=st.selectbox("Date column",cols,index=cols.index("Date") if "Date" in cols else 0);pc=st.selectbox("Closing price column",[x for x in cols if x!=dc]);a,b,c=st.columns(3);short=a.slider("Short moving average (days)",2,100,20);long=b.slider("Long moving average (days)",max(5,short+1),250,max(50,short+1));fee=c.number_input("Transaction cost per buy/sell (%)",0.,2.,.10,.05)/100;run=st.button("Run backtest →",type="primary",key="tr_run");panel_end()
        if run:
            try:save_result("Trading",label,run_trading(df,dc,pc,short,long,fee))
            except Exception as e:st.error(str(e))
        saved=st.session_state.results.get("Trading")
        if saved and saved["label"]==label:
            r=saved["result"];eq=r["equity"];dd=(eq["Strategy"]/eq["Strategy"].cummax()-1).min();st.markdown('<div class="panel">',unsafe_allow_html=True);step("3","Backtest results","Compare compounded performance and the strategy's drawdown.")
            a,b,c,d=st.columns(4);a.metric("Strategy return",pct(r["total_return"]));b.metric("Buy & hold",pct(r["buy_hold"]));c.metric("Maximum drawdown",pct(dd));d.metric("Trade events",len(r["trades"]));tabs=st.tabs(["Portfolio growth","Indicators","Trade log"])
            with tabs[0]:st.line_chart(eq.set_index("Date"),use_container_width=True)
            with tabs[1]:
                ind=r["indicators"].copy();ind["Price"]=pd.to_numeric(df[pc],errors="coerce").tail(len(ind)).to_numpy();st.line_chart(ind.set_index("Date")[["Price","Short MA","Long MA"]]);st.line_chart(ind.set_index("Date")[["RSI"]])
            with tabs[2]:show(r["trades"].tail(100))
            st.markdown('<div class="warnhint">Backtests are sensitive to data quality, corporate actions, slippage, liquidity and cost assumptions. Past simulated performance does not predict future results.</div>',unsafe_allow_html=True);panel_end()

# ------------------------------- banking -------------------------------------
elif page=="Banking Analysis":
    intro("BANK FINANCIAL STATEMENT ANALYSIS","Banking analysis","Explore a Bloomberg-style Financial Highlights extract. The included IDFC First Bank workbook is ready to use as your example.")
    df,label=load_data("banking","<b>Upload:</b> a Bloomberg-style Financial Highlights worksheet. Metric names are in the first column, fiscal-year labels are on row 4 and numeric values appear to the right. For your own workbook, untick “First row contains column headings”.",bank=True)
    if df is not None:
        try:
            tidy=banking_dashboard(df);st.session_state.results["Banking"]={"label":label,"result":tidy};metrics=list(dict.fromkeys(tidy["Metric"]));pref=[m for m in metrics if any(k in m.lower() for k in ["loan","deposit","income","margin","profit"])]
            st.markdown('<div class="panel">',unsafe_allow_html=True);step("2","Choose financial metrics","Select measures to compare across financial periods.");chosen=st.multiselect("Metrics",metrics,default=pref[:4] or metrics[:4]);view=tidy[tidy["Metric"].isin(chosen)];panel_end()
            st.markdown('<div class="panel">',unsafe_allow_html=True);step("3","Financial trends")
            if len(view):
                ch=alt.Chart(view).mark_line(point=True,strokeWidth=2.5).encode(x=alt.X("Period:N",title="Financial period",axis=alt.Axis(labelAngle=-30)),y=alt.Y("Value:Q",title="Reported value",scale=alt.Scale(zero=False)),color=alt.Color("Metric:N",title="Metric"),tooltip=["Metric","Period",alt.Tooltip("Value:Q",format=",.2f")]).properties(height=350);st.altair_chart(ch,use_container_width=True)
            with st.expander("Parsed financial data"):show(tidy)
            panel_end()
        except Exception as e:st.error(f"This worksheet doesn't match the expected Bloomberg financial-highlights layout. {e}. Check the worksheet and header-row setting.")

# -------------------------------- reports ------------------------------------
elif page=="Report Studio":
    intro("EXPORT & DOCUMENTATION","Report studio","Collect completed analyses from this session into a formatted Word document. No additional dataset is needed.")
    if not st.session_state.results:
        st.markdown('<div class="panel"><h3>Your report is waiting for its first analysis</h3><p>Run any workbench first. Its results will appear here automatically.</p></div>',unsafe_allow_html=True)
        if st.button("Back to overview →",type="primary"):nav("Overview")
    else:
        st.markdown('<div class="panel">',unsafe_allow_html=True);step("1","Analyses included","These completed analyses will be bundled into your report.")
        for name,item in st.session_state.results.items():st.markdown(f"**✓ {name}** &nbsp; <span style='color:#8792A5;font-size:11px'>· {item['label']}</span>",unsafe_allow_html=True)
        title=st.text_input("Report title","Financial Analytics Results")
        try:
            payload={name:item["result"] for name,item in st.session_state.results.items()};doc=make_report(title,payload)
            st.download_button("Download Word report (.docx)",doc,"Financial_Analytics_Report.docx","application/vnd.openxmlformats-officedocument.wordprocessingml.document",type="primary")
        except Exception as e:st.error(f"Could not generate report: {e}")
        panel_end()

st.markdown('<div style="text-align:center;color:#98A2B3;font-size:10px;padding:25px 0 0">FINLAB · FINANCIAL ANALYTICS STUDIO · ACADEMIC USE</div>',unsafe_allow_html=True)
