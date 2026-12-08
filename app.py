import io
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="中国数字贸易智能预测平台", page_icon="📊", layout="wide")
st.title("中国数字贸易智能预测平台")
st.caption("真实数据版｜中国年度数据｜随机森林回归")

st.warning(
    "研究限制：年度样本数量有限。数字服务出口数据目前按WTO年度口径整理，"
    "商品贸易数据来自UN Comtrade。随机森林结果仅用于课堂演示和探索性分析，"
    "不能视为可靠的长期预测或因果结论。"
)

WTO_SOURCE = "https://www.wto.org/english/res_e/statis_e/gstdh_digital_services_e.htm"
COMTRADE_API = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
WB_API = "https://api.worldbank.org/v2/country/CHN/indicator/"

@st.cache_data(ttl=86400, show_spinner=False)
def get_comtrade(year):
    params = {
        "reporterCode": 156, "period": int(year), "partnerCode": 0,
        "cmdCode": "TOTAL", "flowCode": "X,M"
    }
    r = requests.get(COMTRADE_API, params=params, timeout=45)
    r.raise_for_status()
    payload = r.json()
    rows = payload.get("data", [])
    if not rows:
        return None, None
    df = pd.DataFrame(rows)
    if "flowCode" not in df or "primaryValue" not in df:
        return None, None
    exp = df.loc[df["flowCode"].eq("X"), "primaryValue"]
    imp = df.loc[df["flowCode"].eq("M"), "primaryValue"]
    return (float(exp.iloc[0]) if len(exp) else None,
            float(imp.iloc[0]) if len(imp) else None)

@st.cache_data(ttl=86400, show_spinner=False)
def get_world_bank(indicator):
    url = WB_API + indicator
    r = requests.get(url, params={"format":"json", "per_page":100}, timeout=45)
    r.raise_for_status()
    js = r.json()
    if not isinstance(js, list) or len(js) < 2 or not js[1]:
        return pd.DataFrame(columns=["year", indicator])
    out = []
    for x in js[1]:
        if x.get("value") is not None:
            out.append({"year": int(x["date"]), indicator: float(x["value"])})
    return pd.DataFrame(out)

def load_goods(start_year, end_year, progress=None):
    records = []
    years = list(range(start_year, end_year + 1))
    for i, year in enumerate(years):
        try:
            ex, im = get_comtrade(year)
            if ex is not None and im is not None:
                records.append({"year": year, "商品出口额_USD": ex, "商品进口额_USD": im})
        except Exception:
            pass
        if progress:
            progress.progress((i + 1) / len(years), text=f"正在获取UN Comtrade数据：{year}")
        time.sleep(0.08)
    return pd.DataFrame(records)

def parse_wto_upload(file):
    raw = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    # 标准化长表字段：year, economy, flow, value；或已整理好的 year,digital_service_export_usd
    if {"year", "digital_service_export_usd"}.issubset(raw.columns):
        out = raw[["year", "digital_service_export_usd"]].copy()
    else:
        year_col = next((c for c in raw.columns if c in ["year", "time_period", "period"]), None)
        val_col = next((c for c in raw.columns if c in ["value", "obs_value", "trade_value", "usd_value"]), None)
        flow_col = next((c for c in raw.columns if c in ["flow", "trade_flow"]), None)
        economy_col = next((c for c in raw.columns if c in ["economy", "reporter", "country", "reporting_economy"]), None)
        if not year_col or not val_col:
            raise ValueError("无法识别WTO文件列。请先整理为 year,digital_service_export_usd 两列。")
        tmp = raw.copy()
        if economy_col:
            tmp = tmp[tmp[economy_col].astype(str).str.contains("China|中国|CHN", case=False, na=False)]
        if flow_col:
            tmp = tmp[tmp[flow_col].astype(str).str.contains("export|exports|出口", case=False, na=False)]
        out = tmp[[year_col, val_col]].rename(columns={year_col:"year", val_col:"digital_service_export_usd"})
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out["digital_service_export_usd"] = pd.to_numeric(out["digital_service_export_usd"], errors="coerce")
    out = out.dropna().groupby("year", as_index=False)["digital_service_export_usd"].sum()
    out["year"] = out["year"].astype(int)
    return out

st.subheader("1. 数据来源与获取")
st.markdown(
    f"- 商品出口额、商品进口额：UN Comtrade，中国（报告国代码156），年度、世界伙伴、全部商品。 [数据说明]({ 'https://comtrade.un.org/en/api-docs' })\n"
    f"- 数字服务出口额：WTO数字交付服务贸易数据库，年度、出口口径、现价美元。 [WTO数据页面]({WTO_SOURCE})\n"
    "- 宏观特征：世界银行WDI，包括GDP、互联网使用率、固定宽带订阅量、官方汇率。"
)
st.info("数字服务出口数据需从WTO页面下载后上传。请上传WTO下载文件，或上传已整理成指定格式的CSV。程序不会用模拟数值替代缺失的真实数据。")

wto_file = st.file_uploader("上传WTO数字交付服务贸易数据（XLSX/CSV）", type=["xlsx","xls","csv"])
st.caption("若原始WTO文件无法自动识别，请整理为两列：year、digital_service_export_usd。金额单位必须为美元。")

with st.expander("查看WTO CSV整理模板"):
    st.code("year,digital_service_export_usd\n2005,填写WTO中国出口额（美元）\n2006,填写WTO中国出口额（美元）", language="csv")
    st.download_button("下载CSV模板", data="year,digital_service_export_usd\n2005,\n2006,\n2007,\n2008,\n2009,\n2010,\n2011,\n2012,\n2013,\n2014,\n2015,\n2016,\n2017,\n2018,\n2019,\n2020,\n2021,\n2022,\n2023,\n2024,\n2025,\n", file_name="WTO数字服务出口数据模板.csv", mime="text/csv")

col1, col2 = st.columns(2)
with col1:
    start_year = st.number_input("起始年份", min_value=2005, max_value=2025, value=2005, step=1)
with col2:
    end_year = st.number_input("结束年份", min_value=2005, max_value=2025, value=2024, step=1)
if start_year > end_year:
    st.error("起始年份不能晚于结束年份。")
    st.stop()

if st.button("获取真实数据并构建数据集", type="primary", disabled=(wto_file is None or start_year > end_year)):
    try:
        digital = parse_wto_upload(wto_file)
        digital = digital[digital["year"].between(int(start_year), int(end_year))]
        if digital.empty:
            st.error("上传文件中没有所选年份的中国数字服务出口数据，请检查国家、出口流向和年份。")
            st.stop()
        prog = st.progress(0, text="开始获取商品贸易数据")
        goods = load_goods(int(start_year), int(end_year), prog)
        prog.empty()
        if goods.empty:
            st.error("UN Comtrade公开接口未返回商品贸易数据。稍后重试，或检查网络访问。")
            st.stop()
        data = goods.merge(digital, on="year", how="inner")
        if data.empty:
            st.error("商品贸易与数字服务数据没有重叠年份。")
            st.stop()
        indicators = {
            "NY.GDP.MKTP.CD":"GDP_USD",
            "IT.NET.USER.ZS":"互联网使用率_pct",
            "IT.NET.BBND.P2":"固定宽带订阅_每百人",
            "PA.NUS.FCRF":"官方汇率_本币兑美元"
        }
        for code, name in indicators.items():
            try:
                w = get_world_bank(code).rename(columns={code:name})
                data = data.merge(w, on="year", how="left")
            except Exception:
                data[name] = np.nan
        data = data.sort_values("year").reset_index(drop=True)
        st.session_state["real_data"] = data
        st.success(f"真实数据集构建完成：{len(data)}个年度观测值。")
    except Exception as e:
        st.error(f"数据处理失败：{e}")

if "real_data" in st.session_state:
    data = st.session_state["real_data"].copy()
    st.subheader("2. 数据预览")
    st.caption("所有金额均为当年现价美元；WTO数字服务数据和UN Comtrade商品贸易数据属于不同统计口径。")
    st.dataframe(data, use_container_width=True)
    st.download_button("下载合并后的真实数据CSV", data=data.to_csv(index=False).encode("utf-8-sig"),
                       file_name="中国数字贸易真实数据.csv", mime="text/csv")

    st.subheader("3. 随机森林模型")
    st.write("输入特征采用年份、宏观指标及各贸易指标的一期滞后值。按时间顺序切分训练集和测试集，避免随机打乱年份造成未来信息泄漏。")
    target_map = {
        "商品出口额_USD":"商品出口额",
        "商品进口额_USD":"商品进口额",
        "digital_service_export_usd":"数字服务出口额"
    }
    target = st.selectbox("选择预测目标", list(target_map.keys()), format_func=lambda x: target_map[x])
    test_n = st.slider("测试集年度数量", min_value=2, max_value=max(2, min(5, len(data)-5)), value=min(3, max(2, len(data)-5)))
    n_estimators = st.slider("随机森林树的数量", 50, 500, 200, 50)
    max_depth = st.slider("树的最大深度", 2, 10, 3)
    if st.button("训练并评估模型"):
        model_data = data.copy()
        lag_cols = ["商品出口额_USD","商品进口额_USD","digital_service_export_usd"]
        for c in lag_cols:
            model_data[c + "_lag1"] = model_data[c].shift(1)
        features = ["year","GDP_USD","互联网使用率_pct","固定宽带订阅_每百人","官方汇率_本币兑美元"] + [c+"_lag1" for c in lag_cols]
        model_data = model_data.dropna(subset=[target] + features).sort_values("year")
        if len(model_data) < 10 or test_n >= len(model_data):
            st.error("可用于建模的完整年度样本不足。请补齐WTO数字服务数据或宏观指标，或缩小测试集。")
            st.stop()
        X, y = model_data[features], model_data[target]
        split = len(model_data) - int(test_n)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                      min_samples_leaf=2, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("训练样本", len(X_train))
        c2.metric("测试样本", len(X_test))
        c3.metric("MAE", f"{mean_absolute_error(y_test,pred):,.2f}")
        c4.metric("RMSE", f"{rmse:,.2f}")
        if len(y_test) > 1:
            st.metric("R²", f"{r2_score(y_test,pred):.4f}")
        else:
            st.caption("测试集仅一个年度，R²无统计解释意义。")
        result = pd.DataFrame({"年份":model_data["year"].iloc[split:].values,
                               "实际值_USD":y_test.values, "预测值_USD":pred})
        st.dataframe(result, use_container_width=True)
        st.download_button("下载测试集预测结果", data=result.to_csv(index=False).encode("utf-8-sig"),
                           file_name="随机森林预测结果.csv", mime="text/csv")
        fig, ax = plt.subplots(figsize=(9,4))
        ax.plot(result["年份"], result["实际值_USD"], marker="o", label="实际值")
        ax.plot(result["年份"], result["预测值_USD"], marker="s", label="预测值")
        ax.set_title(f"{target_map[target]}：实际值与预测值")
        ax.set_xlabel("年份"); ax.set_ylabel("美元（USD）"); ax.legend(); ax.grid(alpha=.25)
        st.pyplot(fig)
        imp = pd.Series(model.feature_importances_, index=features).sort_values()
        fig2, ax2 = plt.subplots(figsize=(8,4))
        imp.plot(kind="barh", ax=ax2)
        ax2.set_title("随机森林特征重要性")
        st.pyplot(fig2)
        st.session_state["trained_model"] = model
        st.session_state["trained_features"] = features
        st.session_state["last_target"] = target
        st.caption("特征重要性表示模型在当前样本中的相对使用程度，不代表因果影响。")
else:
    st.info("请先上传WTO数字服务出口数据，再点击“获取真实数据并构建数据集”。")

st.divider()
st.caption("数据来源：UN Comtrade、WTO Digitally Delivered Services Trade Dataset、World Bank WDI。建议课堂展示时说明数据年份、币种、统计口径和小样本限制。")
