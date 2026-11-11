# E-Commerce Public Dataset: Data Analysis & Dashboard ✨

A complete data analysis of the **E-Commerce Public Dataset** (orders from January 2017 to August 2018), presented in a Jupyter notebook and an interactive Streamlit dashboard.

## Overview

The project covers the whole analysis cycle, from business questions to recommendations, across four areas:

- **Sales growth:** how orders and revenue changed over time.
- **Product categories:** which categories drove growth and which lagged behind.
- **Delivery and satisfaction:** how late deliveries affect review scores.
- **Regional performance:** where revenue comes from and where deliveries are often late.

It also applies two advanced techniques without machine learning: **RFM analysis** with rule-based customer segments, and a **geospatial analysis** of customer locations.

## Dataset

The E-Commerce Public Dataset is provided by Dicoding. It is based on the *Brazilian E-Commerce Public Dataset by Olist*, which contains anonymized orders from Olist, an online marketplace in Brazil, so all amounts are in Brazilian Real (R$).

The `data/` folder holds nine related CSV files. Seven are used here: orders, order items, products, category name translation, customers, order reviews, and geolocation. Payments and sellers are not needed for the business questions.

## Business Questions

1. How did monthly orders and revenue change from January 2017 to August 2018, which month recorded the highest sales, and by how much did revenue increase in January–August 2018 compared with January–August 2017?
2. Which product categories drove most of that growth, and which of the 15 largest categories lagged behind overall growth?
3. For delivered orders, what is the gap in average review score when an order arrives late, and how does the score change as delays get longer?
4. Which customer states contributed the most revenue, and which of these top states had a late-delivery rate above the national average?

## Analysis Workflow

`notebook.ipynb` documents each step:

1. **Business questions:** written with the SMART framework.
2. **Data wrangling:** gather the CSV files (with a short column dictionary), assess data quality within and across tables, then clean dates, categories, duplicate reviews, and geolocation data. The analysis keeps the 20 complete months from January 2017 to August 2018.
3. **Exploratory data analysis:** sales over time, category growth, delivery delays versus review scores, revenue by state, and repeat purchases.
4. **Visualization and explanatory analysis:** at least one chart for each question.
5. **Advanced analysis:** RFM segmentation and a customer map colored by late-delivery rate.
6. **Conclusions and recommendations:** an answer to every question plus action items.

The cleaned data is saved to `dashboard/main_data.csv` for the dashboard.

## Key Findings

- Revenue in January–August 2018 was **138% higher** than a year earlier, driven by more orders. Sales peaked in **November 2017** (Black Friday) and then flattened in 2018.
- **Health & Beauty** and **Watches & Gifts** contributed about a quarter of that growth, while 9 of the 15 largest categories lagged behind overall growth.
- Late orders average **2.27 stars versus 4.29** for on-time orders, and about 3 in 4 late orders are reviewed before they arrive.
- São Paulo, Rio de Janeiro, and Minas Gerais bring in **63% of revenue**, yet Rio de Janeiro's late-delivery rate (12%) is almost three times São Paulo's.
- Only about **3% of customers** ordered more than once, so retention is the clearest growth opportunity.

## Dashboard

The dashboard can be filtered by purchase date and customer state. It shows headline KPIs and five tabs: **Sales Trend**, **Product Categories**, **Delivery & Satisfaction**, **Regional Performance** (with a map), and **Customer Segments (RFM)**.

## Project Structure

```
ecommerce-dashboard
├── dashboard
│   ├── dashboard.py          # Streamlit dashboard
│   └── main_data.csv         # Cleaned dataset exported from the notebook
├── data                      # Raw CSV files of the E-Commerce Public Dataset
├── notebook.ipynb            # Full analysis
├── README.md
├── requirements.txt          # Required Python libraries
└── url.txt                   # Link to the deployed dashboard
```

## Getting Started

**1. Get the project.** Clone the repository, or download it as a ZIP file and extract it. Run every command below from the project root folder.

```bash
git clone https://github.com/Rizukiuf/ecommerce-dashboard.git
cd ecommerce-dashboard
```

**2. Create an environment** with Python 3.11 or newer (tested with Python 3.14).

```bash
# Option A: venv
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# Option B: conda
conda create --name ecommerce-ds python=3.11
conda activate ecommerce-ds
```

**3. Install the dependencies.**

```bash
pip install -r requirements.txt
```

**4. Run the dashboard.** It opens at `http://localhost:8501`; press `Ctrl + C` in the terminal to stop it.

```bash
streamlit run dashboard/dashboard.py
```

**5. Run the notebook (optional).** The notebook already includes all outputs. To re-run it, install Jupyter in the same environment, or open the file in VS Code and select this environment as the kernel. Running all cells also regenerates `dashboard/main_data.csv`.

```bash
pip install notebook
jupyter notebook notebook.ipynb
```

## Live Dashboard

The dashboard is live at **[ecommerce-dashboard-rizukiuf.streamlit.app](https://ecommerce-dashboard-rizukiuf.streamlit.app)** (the same link is in `url.txt`).
