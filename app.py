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


# Import API key from config.py with error handling
try:
    from config import ALPHA_VANTAGE_API_KEY
except ImportError:
    raise ImportError("Please ensure that config.py exists and contains the ALPHA_VANTAGE_API_KEY.")


app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Change this to a real secret key

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        symbol = request.form.get('symbol')
        return redirect(url_for('result', symbol=symbol))
    return render_template('index.html')

@app.route('/result/<symbol>')
def result(symbol):
    try:
        # Fetch historical prices using yfinance
        df_yfinance = get_historical_prices_yfinance(symbol)
      
        if df_yfinance is not None and not df_yfinance.empty:
            # Ensure the index is datetime
            df_yfinance.index = pd.to_datetime(df_yfinance.index)

            # Compute returns
            monthly_returns, annual_returns = compute_returns(df_yfinance)

            # Plot historical prices
            plot_historical_prices(df_yfinance, symbol)

            # Analyze distribution of returns
            monthly_stats, annual_stats = analyze_distribution_of_returns(symbol, monthly_returns, annual_returns)

            # Fetch financial data from Alpha Vantage
            financial_data = get_alpha_vantage_data(ALPHA_VANTAGE_API_KEY, symbol)
            
            if financial_data is not None:
                # Extract and compute financial ratios
                ratios_df = extract_convert_and_compute_alpha_data(financial_data)
                if ratios_df is not None:
                    # Render the result template
                    return render_template('result.html', symbol=symbol, monthly_stats=monthly_stats, annual_stats=annual_stats, ratios=ratios_df.to_dict(orient='records'))
                else:
                    flash("Failed to compute financial ratios.")
            else:
                flash("No financial data retrieved from Alpha Vantage.")
        else:
            flash("No data retrieved from yfinance.")
    except Exception as e:
        flash(f"An error occurred while processing the symbol {symbol}. Error: {e}")

    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)