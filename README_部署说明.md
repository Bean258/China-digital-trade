# 中国数字贸易智能预测平台（真实数据版）

## 文件
- `app.py`：Streamlit应用
- `requirements.txt`：依赖
- `WTO数字服务出口数据模板.csv`：WTO数据整理模板

## 数据口径
1. 商品出口额、商品进口额：UN Comtrade公开API，中国报告国代码156、世界伙伴、全部商品、年度数据。
2. 数字服务出口额：WTO Digitally Delivered Services Trade Dataset。需要从WTO官方页面下载数据后上传。
3. 宏观特征：World Bank WDI（GDP、互联网使用率、固定宽带、官方汇率）。

WTO数据页面：
https://www.wto.org/english/res_e/statis_e/gstdh_digital_services_e.htm

UN Comtrade API说明：
https://comtrade.un.org/en/api-docs

世界银行指标：
https://api.worldbank.org/v2/country/CHN/indicator/NY.GDP.MKTP.CD?format=json

## WTO文件上传说明
程序支持上传WTO XLSX/CSV。若原始表格列名无法自动识别，请另存为CSV，整理成两列：
- `year`：年份
- `digital_service_export_usd`：中国数字服务出口额，美元

只保留中国、Exports（出口）口径。不可把全球值、进口值或其他经济体数据填入。

## 本地运行
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 部署
将 `app.py`、`requirements.txt`、模板CSV上传到GitHub仓库，然后在 https://share.streamlit.io/ 连接仓库并部署，主文件选择 `app.py`。

## 重要限制
中国单一经济体年度样本量较小。模型仅供课程演示，测试集指标波动很大；不得把随机森林预测解释为稳定预测或因果关系。
