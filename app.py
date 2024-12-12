from flask import Flask, render_template, request, redirect, url_for, flash
from main import get_historical_prices_yfinance, compute_returns, plot_historical_prices
from main import analyze_distribution_of_returns, get_alpha_vantage_data, extract_convert_and_compute_alpha_data
import os
import pandas as pd
import requests
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from scipy import stats
import numpy as np
import seaborn as sns
import warnings


# Import API key from config.py with some error handling for missing file or key
try:
    from config import ALPHA_VANTAGE_API_KEY
except ImportError:
    raise ImportError("Please ensure that config.py exists and contains ALPHA_VANTAGE_API_KEY = Alpha_key ")

# Import functions from main.py
from main import (
    get_historical_prices_yfinance,
    compute_returns,
    plot_historical_prices,
    get_alpha_vantage_data,
    extract_convert_and_compute_alpha_data,
    financial_ratios_table,
    ALPHA_VANTAGE_API_KEY
)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    symbol = request.form.get('symbol').upper()
    df_yfinance = get_historical_prices_yfinance(symbol)
    
    if df_yfinance is None or df_yfinance.empty:
        return render_template('result.html', error=f"No data found for {symbol}.")

    # Perform analysis
    monthly_returns, annual_returns = compute_returns(df_yfinance)
    plot_historical_prices(df_yfinance, symbol)

    financial_data = get_alpha_vantage_data(ALPHA_VANTAGE_API_KEY, symbol)
    if financial_data is not None:
        ratios_df = extract_convert_and_compute_alpha_data(financial_data)
        financial_ratios_table(symbol, ratios_df)
    else:
        ratios_df = None

    return render_template(
        'result.html',
        symbol=symbol,
        monthly_returns=monthly_returns.to_html(classes="table"),
        annual_returns=annual_returns.to_html(classes="table"),
        ratios_df=ratios_df.to_html(classes="table") if ratios_df is not None else "No financial data available."
    )

if __name__ == '__main__':
    app.run(debug=True)