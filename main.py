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

# Ignore FutureWarnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Ensure necessary directories exist
os.makedirs('static/history', exist_ok=True)
os.makedirs('static/stats', exist_ok=True)
os.makedirs('static/ratios', exist_ok=True)

# Import API key from config.py with some error handling for missing file or key
try:
    from config import ALPHA_VANTAGE_API_KEY
except ImportError:
    raise ImportError("Please ensure that config.py exists and contains ALPHA_VANTAGE_API_KEY = Alpha_key ")

# Fetch historical prices using yfinance
def get_historical_prices_yfinance(symbol):
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5 * 365)  # Last 5 years
    try:
        df = yf.download(symbol, start=start_date, end=end_date)
        if df.empty:
            print("DataFrame is empty. Failed to fetch data.")
            return None
        # Flatten columns if they are MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        print(f"Error fetching historical data for {symbol}. Error: {str(e)}")
        return None

# Compute monthly and annual returns
def compute_returns(df):
    if 'Adj Close' not in df.columns or df.empty:
        raise ValueError("'Adj Close' column is required in the dataframe and it must not be empty. Check the data.")
    # Select 'Adj Close' and ensure it's a Series
    adj_close = df['Adj Close']
    # If adj_close is a DataFrame, extract the first column. 
    if isinstance(adj_close, pd.DataFrame):
        adj_close = adj_close.iloc[:, 0]
    # Resample to get first 'Adj Close' value of each month/year
    monthly_prices = adj_close.resample('MS').first()
    annual_prices = adj_close.resample('AS').first()
    # Compute returns
    monthly_returns = monthly_prices.pct_change().dropna()
    annual_returns = annual_prices.pct_change().dropna()
    # Convert to DataFrames
    monthly_returns = pd.DataFrame(monthly_returns)
    monthly_returns.columns = ['Monthly Returns']
    annual_returns = pd.DataFrame(annual_returns)
    annual_returns.columns = ['Annual Returns']
    return monthly_returns, annual_returns

# Compute last two years of monthly returns
def compute_last_two_years_returns(df):
    if 'Adj Close' not in df.columns or df.empty:
        raise ValueError("'Adj Close' column is required in the dataframe and it must not be empty.")
    adj_close = df['Adj Close']
    if isinstance(adj_close, pd.DataFrame):
        adj_close = adj_close.iloc[:, 0]
    monthly_prices = adj_close.resample('MS').first()
    monthly_returns = monthly_prices.pct_change().dropna()
    last_two_years_returns = monthly_returns.tail(24)
    last_two_years_returns = pd.DataFrame(last_two_years_returns)
    last_two_years_returns.columns = ['Monthly Returns']
    return last_two_years_returns

# Normalize stock prices
def normalize_stock_prices(df):
    if 'Adj Close' not in df.columns or df.empty:
        raise ValueError("'Adj Close' column is required in the dataframe and it must not be empty.")
    adj_close = df['Adj Close']
    if isinstance(adj_close, pd.DataFrame):
        adj_close = adj_close.iloc[:, 0]
    normalized_prices = (adj_close / adj_close.iloc[0]) * 1000
    return pd.DataFrame({'Normalized Price': normalized_prices}, index=df.index)

# Plot historical prices
def plot_historical_prices(df, symbol):
    if 'Adj Close' in df.columns:
        close_col = 'Adj Close'
    elif 'close' in df.columns:
        close_col = 'close'
    else:
        raise ValueError("No 'Adj Close' or 'close' column found in DataFrame.")
    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df[close_col], label='Close Price')
    plt.title(f"Historical Close Prices for {symbol}")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.savefig(f'static/history/{symbol}.png')
    plt.close()

# Analyze distribution of returns
def analyze_distribution_of_returns(symbol, monthly_returns, annual_returns):
    # Compute descriptive statistics
    monthly_stats = {
        'Mean': monthly_returns['Monthly Returns'].mean(),
        'Median': monthly_returns['Monthly Returns'].median(),
        'Std Dev': monthly_returns['Monthly Returns'].std(),
        'Skewness': stats.skew(monthly_returns['Monthly Returns']),
        'Kurtosis': stats.kurtosis(monthly_returns['Monthly Returns'])
    }
    annual_stats = {
        'Mean': annual_returns['Annual Returns'].mean(),
        'Median': annual_returns['Annual Returns'].median(),
        'Std Dev': annual_returns['Annual Returns'].std(),
        'Skewness': stats.skew(annual_returns['Annual Returns']),
        'Kurtosis': stats.kurtosis(annual_returns['Annual Returns'])
    }
    # Plot distributions
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 6))
    sns.histplot(monthly_returns['Monthly Returns'], kde=True, ax=axes[0])
    axes[0].set_title(f'Monthly Returns Distribution for {symbol}')
    axes[0].set_xlabel('Monthly Returns')
    axes[0].set_ylabel('Frequency')
    sns.histplot(annual_returns['Annual Returns'], kde=True, ax=axes[1])
    axes[1].set_title(f'Annual Returns Distribution for {symbol}')
    axes[1].set_xlabel('Annual Returns')
    axes[1].set_ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(f'static/stats/{symbol}.png', bbox_inches='tight')
    plt.close()
    return monthly_stats, annual_stats

# Generate the financial ratios table
def financial_ratios_table(symbol, df):
    fig, ax = plt.subplots(figsize=(12, 2))
    ax.axis('off')
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc='center',
        cellLoc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.auto_set_column_width(col=list(range(len(df.columns))))
    plt.title(f"Financial Ratios for {symbol}", fontsize=14, fontweight='bold')
    plt.savefig(f'static/ratios/{symbol}.png', bbox_inches='tight')
    plt.close()

# Fetch financial data from Alpha Vantage
def get_alpha_vantage_data(api_key, symbol):
    base_url = "https://www.alphavantage.co/query"
    # Desired financial fields
    balance_sheet_fields = [
        "shortLongTermDebtTotal", "totalShareholderEquity",
        "shortTermDebt", "longTermDebt", "capitalLeaseObligations"
    ]
    cashflow_fields = ["operatingCashflow", "capitalExpenditures"]
    income_fields = ["totalRevenue"]
    overview_fields = [
        "EPS", "PERatio", "ProfitMargin",
        "PriceToSalesRatioTTM", "ReturnOnEquityTTM"
    ]

    def fetch_data(function):
        response = requests.get(base_url, params={
            "function": function,
            "symbol": symbol,
            "apikey": api_key
        })
        if response.status_code == 200:
            return response.json()
        else:
            print(f"Error fetching {function} data for {symbol}. Status code: {response.status_code}")
            return None

    # Fetch data
    balance_sheet_response = fetch_data("BALANCE_SHEET")
    cashflow_response = fetch_data("CASH_FLOW")
    income_response = fetch_data("INCOME_STATEMENT")
    overview_response = fetch_data("OVERVIEW")
    if not (balance_sheet_response and cashflow_response and income_response and overview_response):
        return None

    # Extract and compile the desired data
    results = {}
    for field in balance_sheet_fields:
        results[field] = balance_sheet_response.get('annualReports', [{}])[0].get(field, '0')
    for field in cashflow_fields:
        results[field] = cashflow_response.get('annualReports', [{}])[0].get(field, '0')
    for field in income_fields:
        results[field] = income_response.get('annualReports', [{}])[0].get(field, '0')
    for field in overview_fields:
        results[field] = overview_response.get(field, '0')
    return results

# Extract and compute financial ratios
def extract_convert_and_compute_alpha_data(data):
    # Ensure all required fields are present
    fields = [
        "shortLongTermDebtTotal", "totalShareholderEquity", "shortTermDebt",
        "longTermDebt", "capitalLeaseObligations", "operatingCashflow",
        "capitalExpenditures", "totalRevenue", "ReturnOnEquityTTM",
        "ProfitMargin", "PriceToSalesRatioTTM", "EPS", "PERatio"
    ]
    for field in fields:
        if field not in data or data[field] == 'None':
            raise ValueError(f"Missing or invalid value for required field: {field}")
    
    try:
        # Convert strings to floats
        shortLongTermDebtTotal = float(data['shortLongTermDebtTotal'])
        totalShareholderEquity = float(data['totalShareholderEquity'])
        shortTermDebt = float(data['shortTermDebt'])
        longTermDebt = float(data['longTermDebt'])
        capitalLeaseObligations = float(data['capitalLeaseObligations'])
        operatingCashflow = float(data['operatingCashflow'])
        capitalExpenditures = float(data['capitalExpenditures'])
        totalRevenue = float(data['totalRevenue'])
        ReturnOnEquityTTM = float(data['ReturnOnEquityTTM'])
        ProfitMargin = float(data['ProfitMargin'])
        PriceToSalesRatioTTM = float(data['PriceToSalesRatioTTM'])
        EPS = float(data['EPS'])
        PERatio = float(data['PERatio'])
        # Calculations
        DebtToEquity = (
            shortLongTermDebtTotal / totalShareholderEquity
            if totalShareholderEquity != 0 else 0
        )
        FCF = operatingCashflow - capitalExpenditures
        invested_capital = (
            totalShareholderEquity + shortTermDebt +
            longTermDebt + capitalLeaseObligations
        )
        FCF_to_Sales = FCF / totalRevenue if totalRevenue != 0 else 0
        CROIC = FCF / invested_capital if invested_capital != 0 else 0
        # Compile results into DataFrame
        results_df = pd.DataFrame({
            'DebtToEquity': [DebtToEquity],
            'ReturnOnEquityTTM': [ReturnOnEquityTTM],
            'ProfitMargin': [ProfitMargin],
            'PriceToSalesRatioTTM': [PriceToSalesRatioTTM],
            'EPS': [EPS],
            'FCF': [FCF],
            'InvestedCapital': [invested_capital],
            'PERatio': [PERatio],
            'FCF_to_Sales': [FCF_to_Sales],
            'CROIC': [CROIC]
        })
        return results_df
    except Exception as e:
        print(f"Error in extracting and computing alpha data: {e}")
        return None

def main():
    api_key = ALPHA_VANTAGE_API_KEY  # Use the API key imported from config.py
    symbol = input("Enter a stock symbol: ").upper()

    # Fetch historical prices using yfinance
    print("Fetching historical prices using yfinance...")
    df_yfinance = get_historical_prices_yfinance(symbol)
    if df_yfinance is not None and not df_yfinance.empty:
        print("Historical prices fetched successfully.")
        # Ensure the index is datetime
        df_yfinance.index = pd.to_datetime(df_yfinance.index)

        # Compute returns
        print("Computing returns...")
        monthly_returns, annual_returns = compute_returns(df_yfinance)

        # Compute last two years of monthly returns
        last_two_years_returns = compute_last_two_years_returns(df_yfinance)

        # Normalize stock prices
        print("Normalizing stock prices...")
        normalized_prices = normalize_stock_prices(df_yfinance)

        # Plot historical prices
        print("Plotting historical prices...")
        plot_historical_prices(df_yfinance, symbol)

        # Analyze distribution of returns
        print("Analyzing distribution of returns...")
        monthly_stats, annual_stats = analyze_distribution_of_returns(
            symbol, monthly_returns, annual_returns
        )
        print("Monthly Returns Statistics:")
        for key, value in monthly_stats.items():
            print(f"{key}: {value}")
        print("\nAnnual Returns Statistics:")
        for key, value in annual_stats.items():
            print(f"{key}: {value}")
    else:
        print("No data retrieved from yfinance.")
        return  # Exit if data retrieval failed

    # Fetch financial data from Alpha Vantage
    print("\nFetching financial data from Alpha Vantage...")
    financial_data = get_alpha_vantage_data(api_key, symbol)
    if financial_data is not None:
        # Extract and compute financial ratios
        print("Extracting and computing financial ratios...")
        ratios_df = extract_convert_and_compute_alpha_data(financial_data)
        if ratios_df is not None:
            print("\nFinancial Ratios:")
            print(ratios_df)

            # Generate financial ratios table
            print("Generating financial ratios table...")
            financial_ratios_table(symbol, ratios_df)
        else:
            print("Failed to compute financial ratios.")
    else:
        print("No financial data retrieved from Alpha Vantage.")

if __name__ == "__main__":
    main()