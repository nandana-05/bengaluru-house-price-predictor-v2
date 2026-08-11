# 🏙️ Bengaluru House Price Predictor

An instant property valuation tool for Bengaluru real estate. Enter a property's details and get a predicted price in seconds, powered by a machine learning model trained on real Bengaluru housing listings.

**Live demo:** _[add your Streamlit Cloud link here after deploying]_

## What it does

- **Instant price estimate** — Enter location, area type, total square footage, bedrooms (BHK), bathrooms, and balconies to get a predicted price, shown alongside a comparison to the market average.
- **Market Insights** — Explore what drives property prices most (feature importance), see how price scales with square footage, and view the top 10 most expensive locations in the dataset.

## Tech stack

- **Streamlit** — web app framework
- **scikit-learn** — Random Forest Regressor wrapped in a Pipeline
- **Plotly** — interactive comparison and insight charts
- **pandas / numpy** — data handling

## Model

The model is a pre-trained scikit-learn Pipeline (`house_price_predictor.pkl`) trained on cleaned Bengaluru housing data, using these features:

`area_type, location, total_sqft, bath, balcony, bhk`

## Run it locally

```bash
git clone https://github.com/nandana-05/bengaluru-house-price-predictor.git
cd bengaluru-house-price-predictor
pip install -r requirements.txt
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Project structure

```
app.py                              - Streamlit app (UI + prediction logic)
house_price_predictor.pkl           - Pre-trained Random Forest pipeline
Bengaluru_House_Data.csv            - Raw dataset
Bengaluru_House_Data_clean.csv      - Cleaned dataset (powers Market Insights charts)
clean_data.py                       - Script used to clean the raw dataset
location_classes.json               - List of valid location categories
area_type_classes.json              - List of valid area type categories
requirements.txt                    - Python dependencies
```
