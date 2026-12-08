import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="中国数字贸易智能预测平台", page_icon="📊", layout="wide")
st.title("中国数字贸易智能预测平台")
st.caption("真实数据版｜中国年度数据｜随机森林回归")

st.warning(
    "重要说明：本项目使用中国年度数据。2005—2024年最多只有20个年度观测值，"
    "加入一期滞后变量后还会减少1条。当前模型适合课堂演示机器学习流程，"
    "不适合据此声称具有稳定的预测能力。"
)

COMTRADE_API = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
WB_API = "https://api.worldbank.org/v2/country/CHN/indicator/"

@st.cache_data(ttl=86400, show_spinner=False)
def get_comtrade(year):
    params = {
        "reporterCode": 156,
        "period": int(year),
        "partnerCode": 0,
        "cmdCode": "TOTAL",
        "flowCode": "X,M"
    }
    response = requests.get(COMTRADE_API, params=params, timeout=45)
    response.raise_for_status()
    rows = response.json().get("data", [])
    if not rows:
        return None, None
    frame = pd.DataFrame(rows)
    if not {"flowCode", "primaryValue"}.issubset(frame.columns):
        return None, None
    exports = frame.loc[frame["flowCode"].eq("X"), "primaryValue"]
    imports = frame.loc[frame["flowCode"].eq("M"), "primaryValue"]
    export_value = float(exports.iloc[0]) if not exports.empty else None
    import_value = float(imports.iloc[0]) if not imports.empty else None
    return export_value, import_value

@st.cache_data(ttl=86400, show_spinner=False)
def get_world_bank(indicator):
    url = WB_API + indicator
    response = requests.get(
        url, params={"format": "json", "per_page": 100}, timeout=45
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list) or len(payload) < 2 or not payload[1]:
        return pd.DataFrame(columns=["year", indicator])
    rows = [
        {"year": int(item["date"]), indicator: float(item["value"])}
        for item in payload[1] if item.get("value") is not None
    ]
    return pd.DataFrame(rows)

def load_wto_local_or_upload(uploaded_file):
    """优先读取上传文件；未上传时读取项目目录中的WTO原始批量数据。"""
    if uploaded_file is not None:
        if uploaded_file.name.lower().endswith(".csv"):
            raw = pd.read_csv(uploaded_file)
        else:
            raw = pd.read_excel(uploaded_file)
        raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]

        if {"year", "digital_service_export_usd"}.issubset(raw.columns):
            out = raw[["year", "digital_service_export_usd"]].copy()
            out["year"] = pd.to_numeric(out["year"], errors="coerce")
            out["digital_service_export_usd"] = pd.to_numeric(
                out["digital_service_export_usd"], errors="coerce"
            )
            return out.dropna().groupby("year", as_index=False)[
                "digital_service_export_usd"
            ].sum()

        required = {"flow", "reporter_code", "partner", "year", "indicator", "value"}
        if required.issubset(raw.columns):
            raw = raw[
                raw["reporter_code"].astype(str).str.upper().eq("CN")
                & raw["flow"].astype(str).str.upper().eq("X")
                & raw["partner"].astype(str).str.lower().eq("world")
                & raw["indicator"].astype(str).str.upper().eq("DDS")
            ]
            out = raw[["year", "value"]].rename(
                columns={"value": "value_million_usd"}
            )
            out["year"] = pd.to_numeric(out["year"], errors="coerce")
            out["digital_service_export_usd"] = (
                pd.to_numeric(out["value_million_usd"], errors="coerce") * 1_000_000
            )
            return out.dropna()[["year", "digital_service_export_usd"]].groupby(
                "year", as_index=False
            )["digital_service_export_usd"].sum()

        raise ValueError(
            "无法识别上传文件。请上传WTO原始批量CSV，或包含 "
            "year、digital_service_export_usd 两列的整理文件。"
        )

    local_path = "DDS_bulk_download.csv"
    try:
        raw = pd.read_csv(local_path)
    except FileNotFoundError:
        raise FileNotFoundError(
            "未找到 DDS_bulk_download.csv。请把WTO原始数据CSV与app.py放在同一文件夹，"
            "并一并上传到Streamlit Cloud。"
        )

    raw = raw[
        raw["REPORTER_CODE"].astype(str).str.upper().eq("CN")
        & raw["FLOW"].astype(str).str.upper().eq("X")
        & raw["PARTNER"].astype(str).str.lower().eq("world")
        & raw["INDICATOR"].astype(str).str.upper().eq("DDS")
    ].copy()
    raw["YEAR"] = pd.to_numeric(raw["YEAR"], errors="coerce")
    raw["VALUE"] = pd.to_numeric(raw["VALUE"], errors="coerce")
    raw["digital_service_export_usd"] = raw["VALUE"] * 1_000_000
    return raw.dropna(subset=["YEAR", "digital_service_export_usd"]).groupby(
        "YEAR", as_index=False
    )["digital_service_export_usd"].sum().rename(columns={"YEAR": "year"})

def load_goods(start_year, end_year, progress_bar):
    rows = []
    years = list(range(start_year, end_year + 1))
    for index, year in enumerate(years):
        try:
            exports, imports = get_comtrade(year)
            if exports is not None and imports is not None:
                rows.append({
                    "year": year,
                    "商品出口额_USD": exports,
                    "商品进口额_USD": imports
                })
        except Exception as exc:
            st.warning(f"{year}年UN Comtrade数据获取失败：{exc}")
        progress_bar.progress(
            (index + 1) / len(years), text=f"正在获取UN Comtrade数据：{year}"
        )
        time.sleep(0.08)
    return pd.DataFrame(rows)

st.subheader("1. 数据来源")
st.markdown(
    "- 商品出口额、商品进口额：UN Comtrade，中国报告国，世界伙伴，全部商品。\n"
    "- 数字服务出口额：WTO Digitally Delivered Services Trade Dataset，"
    "中国、出口、全球伙伴、DDS总项。原始单位为百万美元，程序转换为美元。\n"
    "- 宏观变量：世界银行WDI，包括GDP、互联网使用率、固定宽带订阅量和官方汇率。"
)
st.info(
    "程序会优先读取与app.py同目录的DDS_bulk_download.csv。"
    "如果文件不存在，也可以在下方上传WTO原始CSV或整理后的中国年度数据。"
)
wto_file = st.file_uploader(
    "可选：上传WTO数据文件（CSV/XLSX）", type=["csv", "xlsx", "xls"]
)

c1, c2 = st.columns(2)
with c1:
    start_year = st.number_input("起始年份", min_value=2005, max_value=2025, value=2005)
with c2:
    end_year = st.number_input("结束年份", min_value=2005, max_value=2025, value=2024)

if start_year > end_year:
    st.error("起始年份不能晚于结束年份。")
    st.stop()

if st.button("获取真实数据并构建数据集", type="primary"):
    try:
        digital = load_wto_local_or_upload(wto_file)
        digital = digital[digital["year"].between(int(start_year), int(end_year))]
        if digital.empty:
            st.error("WTO文件中没有所选年份的中国数字服务出口数据。")
            st.stop()

        progress = st.progress(0, text="开始获取UN Comtrade数据")
        goods = load_goods(int(start_year), int(end_year), progress)
        progress.empty()
        if goods.empty:
            st.error("没有获取到商品贸易数据。请稍后重试，或检查UN Comtrade接口状态。")
            st.stop()

        data = goods.merge(digital, on="year", how="inner")
        indicators = {
            "NY.GDP.MKTP.CD": "GDP_USD",
            "IT.NET.USER.ZS": "互联网使用率_pct",
            "IT.NET.BBND.P2": "固定宽带订阅_每百人",
            "PA.NUS.FCRF": "官方汇率_本币兑美元"
        }
        for code, name in indicators.items():
            try:
                macro = get_world_bank(code).rename(columns={code: name})
                data = data.merge(macro, on="year", how="left")
            except Exception as exc:
                st.warning(f"世界银行指标{name}获取失败：{exc}")
                data[name] = np.nan

        data = data.sort_values("year").reset_index(drop=True)
        st.session_state["real_data"] = data
        st.success(f"真实数据集构建完成：{len(data)}个年度观测值。")
    except Exception as exc:
        st.error(f"数据处理失败：{exc}")

if "real_data" in st.session_state:
    data = st.session_state["real_data"].copy()
    st.subheader("2. 数据预览")
    st.caption(
        "WTO数字服务与UN Comtrade商品贸易采用不同统计口径；金额统一显示为现价美元。"
    )
    st.dataframe(data, use_container_width=True)
    st.download_button(
        "下载合并后的真实数据CSV",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name="中国数字贸易真实数据.csv",
        mime="text/csv"
    )

    st.subheader("3. 随机森林模型")
    st.write(
        "为降低小样本过拟合风险，模型只使用年份、GDP、互联网使用率和预测目标自身的一期滞后值。"
        "测试集按年份放在最后，避免把未来年份随机分到训练集。"
    )
    target_map = {
        "商品出口额_USD": "商品出口额",
        "商品进口额_USD": "商品进口额",
        "digital_service_export_usd": "数字服务出口额"
    }
    target = st.selectbox(
        "选择预测目标", list(target_map.keys()),
        format_func=lambda key: target_map[key]
    )
    max_test = min(4, max(2, len(data) - 8))
    test_n = st.slider(
        "测试集年度数量", min_value=2, max_value=max_test,
        value=min(3, max_test)
    )
    n_estimators = st.slider("随机森林树的数量", 50, 500, 200, 50)
    max_depth = st.slider("树的最大深度", 2, 6, 3)

    if st.button("训练并评估模型"):
        model_data = data.copy().sort_values("year")
        lag_col = f"{target}_lag1"
        model_data[lag_col] = model_data[target].shift(1)

        candidate_features = [
            "year", "GDP_USD", "互联网使用率_pct", lag_col
        ]
        available_features = [
            col for col in candidate_features if col in model_data.columns
        ]
        model_data[available_features] = model_data[available_features].apply(
            pd.to_numeric, errors="coerce"
        )
        # 宏观指标偶有缺失时按年份插值，并在界面说明；不填补目标变量。
        macro_cols = [
            col for col in ["GDP_USD", "互联网使用率_pct"]
            if col in model_data.columns
        ]
        if macro_cols:
            model_data[macro_cols] = model_data[macro_cols].interpolate(
                limit_direction="both"
            )
        model_data = model_data.dropna(
            subset=[target] + available_features
        ).sort_values("year").reset_index(drop=True)

        if len(model_data) < 10 or test_n >= len(model_data) - 2:
            st.error(
                f"可用于建模的完整样本只有{len(model_data)}条，数量不足。"
                "请检查数据年份和宏观变量缺失情况。"
            )
            st.stop()

        X = model_data[available_features]
        y = model_data[target].astype(float)
        split = len(model_data) - int(test_n)
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        # 金额跨越多个数量级，使用log1p训练，再还原为美元。
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, np.log1p(y_train.clip(lower=0)))
        prediction = np.expm1(model.predict(X_test)).clip(min=0)

        mae = mean_absolute_error(y_test, prediction)
        rmse = np.sqrt(mean_squared_error(y_test, prediction))
        r2 = r2_score(y_test, prediction) if len(y_test) >= 2 else np.nan

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("训练样本", len(X_train))
        m2.metric("测试样本", len(X_test))
        m3.metric("MAE（美元）", f"{mae:,.0f}")
        m4.metric("RMSE（美元）", f"{rmse:,.0f}")
        if np.isfinite(r2):
            st.metric("R²", f"{r2:.4f}")
        st.caption(
            "注意：测试集只有少数年份，R²可能大幅波动；负R²表示本次测试预测效果较差，"
            "不能通过调参把它解释成模型有效。"
        )

        result = pd.DataFrame({
            "年份": model_data["year"].iloc[split:].values,
            "实际值_USD": y_test.values,
            "预测值_USD": prediction
        })
        st.dataframe(result, use_container_width=True)
        st.download_button(
            "下载测试集预测结果",
            data=result.to_csv(index=False).encode("utf-8-sig"),
            file_name="随机森林预测结果.csv",
            mime="text/csv"
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=result["年份"], y=result["实际值_USD"],
            mode="lines+markers", name="实际值"
        ))
        fig.add_trace(go.Scatter(
            x=result["年份"], y=result["预测值_USD"],
            mode="lines+markers", name="预测值"
        ))
        fig.update_layout(
            title=f"{target_map[target]}：实际值与预测值",
            xaxis_title="年份", yaxis_title="金额（美元）",
            legend_title="指标", template="plotly_white",
            font={"family": "Arial, Microsoft YaHei, sans-serif"}
        )
        st.plotly_chart(fig, use_container_width=True)

        importance = pd.DataFrame({
            "特征": available_features,
            "重要性": model.feature_importances_
        }).sort_values("重要性", ascending=True)
        fig2 = px.bar(
            importance, x="重要性", y="特征", orientation="h",
            title="随机森林特征重要性",
            labels={"重要性": "特征重要性", "特征": "输入变量"}
        )
        fig2.update_layout(
            template="plotly_white",
            font={"family": "Arial, Microsoft YaHei, sans-serif"}
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("特征重要性表示模型对变量的相对使用程度，不代表因果关系。")

st.divider()
st.caption(
    "数据来源：UN Comtrade、WTO Digitally Delivered Services Trade Dataset、World Bank WDI。"
    "课堂展示时请说明样本量、年份范围、美元口径及小样本局限。"
)
