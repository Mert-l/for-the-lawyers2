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

# Import API key from config
try:
    from config import ALPHA_VANTAGE_API_KEY
except ImportError:
    raise ImportError("Please ensure that config.py exists and contains the ALPHA_VANTAGE_API_KEY.")

# Ensure necessary directories exist
DIRECTORIES = ['static/history', 'static/stats', 'static/ratios']
for directory in DIRECTORIES:
    os.makedirs(directory, exist_ok=True)

def get_historical_prices_yfinance(symbol):
    """
    Fetches historical stock prices for the given symbol using yfinance.

    Parameters:
    - symbol (str): Stock ticker symbol.

    Returns:
    - pd.DataFrame: DataFrame containing historical stock data.
    """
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

def compute_returns(df):
    """
    Computes monthly and annual returns from adjusted close prices.

    Parameters:
    - df (pd.DataFrame): DataFrame containing historical stock data.

    Returns:
    - tuple: (monthly_returns, annual_returns)
    """
    if 'Adj Close' not in df.columns or df.empty:
        raise ValueError("'Adj Close' column is required in the dataframe and it must not be empty.")

    adj_close = df['Adj Close']
    # Resample to get first 'Adj Close' value of each month/year
    monthly_prices = adj_close.resample('MS').first()
    annual_prices = adj_close.resample('AS').first()

    # Compute returns
    monthly_returns = monthly_prices.pct_change().dropna()
    annual_returns = annual_prices.pct_change().dropna()

    # Convert to DataFrames
    monthly_returns = pd.DataFrame(monthly_returns, columns=['Monthly Returns'])
    annual_returns = pd.DataFrame(annual_returns, columns=['Annual Returns'])

    return monthly_returns, annual_returns

def compute_last_two_years_returns(df):
    """
    Computes the last two years of monthly returns.

    Parameters:
    - df (pd.DataFrame): DataFrame containing historical stock data.

    Returns:
    - pd.DataFrame: DataFrame containing the last two years of monthly returns.
    """
    if 'Adj Close' not in df.columns or df.empty:
        raise ValueError("'Adj Close' column is required in the dataframe and it must not be empty.")

    adj_close = df['Adj Close']
    monthly_prices = adj_close.resample('MS').first()
    monthly_returns = monthly_prices.pct_change().dropna()
    last_two_years_returns = monthly_returns.tail(24)
    last_two_years_returns = pd.DataFrame(last_two_years_returns, columns=['Monthly Returns'])

    return last_two_years_returns

def normalize_stock_prices(df):
    """
    Normalizes the adjusted close prices to start at 1000.

    Parameters:
    - df (pd.DataFrame): DataFrame containing historical stock data.

    Returns:
    - pd.DataFrame: DataFrame containing normalized prices.
    """
    if 'Adj Close' not in df.columns or df.empty:
        raise ValueError("'Adj Close' column is required in the dataframe and it must not be empty.")

    adj_close = df['Adj Close']
    normalized_prices = (adj_close / adj_close.iloc[0]) * 1000
    return pd.DataFrame({'Normalized Price': normalized_prices}, index=df.index)

def plot_historical_prices(df, symbol):
    """
    Plots and saves the historical adjusted close prices.

    Parameters:
    - df (pd.DataFrame): DataFrame containing historical stock data.
    - symbol (str): Stock ticker symbol.
    """
    if 'Adj Close' in df.columns:
        close_col = 'Adj Close'
    elif 'close' in df.columns:
        close_col = 'close'
    else:
        raise ValueError("No 'Adj Close' or 'close' column found in DataFrame.")

    plt.figure(figsize=(14, 7))
    plt.plot(df.index, df[close_col], label='Adjusted Close Price', color='blue')
    plt.title(f"Historical Adjusted Close Prices for {symbol}")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'static/history/{symbol}_historical_prices.png')
    plt.close()

def analyze_distribution_of_returns(symbol, monthly_returns, annual_returns):
    """
    Analyzes and plots the distribution of monthly and annual returns.

    Parameters:
    - symbol (str): Stock ticker symbol.
    - monthly_returns (pd.DataFrame): DataFrame of monthly returns.
    - annual_returns (pd.DataFrame): DataFrame of annual returns.

    Returns:
    - tuple: (monthly_stats, annual_stats)
    """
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

    sns.histplot(monthly_returns['Monthly Returns'], kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title(f'Monthly Returns Distribution for {symbol}')
    axes[0].set_xlabel('Monthly Returns')
    axes[0].set_ylabel('Frequency')

    sns.histplot(annual_returns['Annual Returns'], kde=True, ax=axes[1], color='salmon')
    axes[1].set_title(f'Annual Returns Distribution for {symbol}')
    axes[1].set_xlabel('Annual Returns')
    axes[1].set_ylabel('Frequency')

    plt.tight_layout()
    plt.savefig(f'static/stats/{symbol}_returns_distribution.png', bbox_inches='tight')
    plt.close()

    return monthly_stats, annual_stats

def financial_ratios_table(symbol, df):
    """
    Generates and saves a table of financial ratios.

    Parameters:
    - symbol (str): Stock ticker symbol.
    - df (pd.DataFrame): DataFrame containing financial ratios.
    """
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
    plt.savefig(f'static/ratios/{symbol}_financial_ratios.png', bbox_inches='tight')
    plt.close()

def get_alpha_vantage_data(api_key, symbol):
    """
    Fetches financial data from Alpha Vantage for the given symbol.

    Parameters:
    - api_key (str): Alpha Vantage API key.
    - symbol (str): Stock ticker symbol.

    Returns:
    - dict: Dictionary containing fetched financial data.
    """
    base_url = "https://www.alphavantage.co/query"

    # Desired financial fields
    balance_sheet_fields = [
        "totalLiabilities", "totalShareholderEquity",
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
    # Balance Sheet - Use the latest annual report
    if balance_sheet_response.get('annualReports'):
        latest_balance_sheet = balance_sheet_response['annualReports'][0]
        for field in balance_sheet_fields:
            results[field] = latest_balance_sheet.get(field, '0')

    # Cash Flow - Latest annual report
    if cashflow_response.get('annualReports'):
        latest_cashflow = cashflow_response['annualReports'][0]
        for field in cashflow_fields:
            results[field] = latest_cashflow.get(field, '0')

    # Income Statement - Latest annual report
    if income_response.get('annualReports'):
        latest_income = income_response['annualReports'][0]
        for field in income_fields:
            results[field] = latest_income.get(field, '0')

    # Overview
    for field in overview_fields:
        results[field] = overview_response.get(field, '0')

    return results

def extract_convert_and_compute_alpha_data(data):
    """
    Extracts relevant financial fields, converts them to floats, and computes financial ratios.

    Parameters:
    - data (dict): Dictionary containing financial data.

    Returns:
    - pd.DataFrame: DataFrame containing computed financial ratios.
    """
    # Ensure all required fields are present
    fields = [
        "totalLiabilities", "totalShareholderEquity", "shortTermDebt",
        "longTermDebt", "capitalLeaseObligations", "operatingCashflow",
        "capitalExpenditures", "totalRevenue", "ReturnOnEquityTTM",
        "ProfitMargin", "PriceToSalesRatioTTM", "EPS", "PERatio"
    ]
    for field in fields:
        if field not in data or data[field] in [None, 'None']:
            data[field] = '0'

    try:
        # Convert strings to floats (Alpha Vantage returns strings)
        total_liabilities = float(data['totalLiabilities'])
        total_shareholder_equity = float(data['totalShareholderEquity'])
        short_term_debt = float(data['shortTermDebt'])
        long_term_debt = float(data['longTermDebt'])
        capital_lease_obligations = float(data['capitalLeaseObligations'])
        operating_cashflow = float(data['operatingCashflow'])
        capital_expenditures = float(data['capitalExpenditures'])
        total_revenue = float(data['totalRevenue'])
        return_on_equity_ttm = float(data['ReturnOnEquityTTM'])
        profit_margin = float(data['ProfitMargin'])
        price_to_sales_ratio_ttm = float(data['PriceToSalesRatioTTM'])
        eps = float(data['EPS'])
        pe_ratio = float(data['PERatio'])

        # Calculations
        debt_to_equity = (total_shareholder_equity / total_liabilities) if total_liabilities != 0 else np.nan
        fcf = operating_cashflow - capital_expenditures
        invested_capital = total_shareholder_equity + short_term_debt + long_term_debt + capital_lease_obligations
        fcf_to_sales = (fcf / total_revenue) if total_revenue != 0 else np.nan
        croic = (fcf / invested_capital) if invested_capital != 0 else np.nan

        # Compile results into DataFrame
        results_df = pd.DataFrame({
            'DebtToEquity': [debt_to_equity],
            'ReturnOnEquityTTM': [return_on_equity_ttm],
            'ProfitMargin': [profit_margin],
            'PriceToSalesRatioTTM': [price_to_sales_ratio_ttm],
            'EPS': [eps],
            'FCF': [fcf],
            'InvestedCapital': [invested_capital],
            'PERatio': [pe_ratio],
            'FCF_to_Sales': [fcf_to_sales],
            'CROIC': [croic]
        })

        return results_df

    except Exception as e:
        print(f"Error in extracting and computing alpha data: {e}")
        return None

def main():
    symbol = 'AAPL'  # Example stock symbol

    # Fetch historical prices using yfinance
    print("Fetching historical prices using yfinance...")
    df_yfinance = get_historical_prices_yfinance(symbol)
    if df_yfinance is not None and not df_yfinance.empty:
        print("Historical prices fetched successfully.")

        # Ensure the index is datetime
        df_yfinance.index = pd.to_datetime(df_yfinance.index)

        # Compute returns
        print("Computing returns...")
        try:
            monthly_returns, annual_returns = compute_returns(df_yfinance)
            last_two_years_returns = compute_last_two_years_returns(df_yfinance)
        except ValueError as ve:
            print(f"Error computing returns: {ve}")
            return

        # Normalize stock prices
        print("Normalizing stock prices...")
        normalized_prices = normalize_stock_prices(df_yfinance)

        # Plot historical prices
        print("Plotting historical prices...")
        plot_historical_prices(df_yfinance, symbol)

        # Plot normalized prices
        plt.figure(figsize=(14, 7))
        plt.plot(normalized_prices.index, normalized_prices['Normalized Price'], label='Normalized Price', color='green')
        plt.title(f"Normalized Stock Prices for {symbol}")
        plt.xlabel("Date")
        plt.ylabel("Normalized Price (Base=1000)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f'static/history/{symbol}_normalized_prices.png')
        plt.close()

        # Analyze distribution of returns
        print("Analyzing distribution of returns...")
        monthly_stats, annual_stats = analyze_distribution_of_returns(symbol, monthly_returns, annual_returns)

        # Display statistics
        print("\nMonthly Returns Statistics:")
        for key, value in monthly_stats.items():
            print(f"{key}: {value:.4f}")

        print("\nAnnual Returns Statistics:")
        for key, value in annual_stats.items():
            print(f"{key}: {value:.4f}")

    else:
        print("No data retrieved from yfinance.")
        return  # Exit if data retrieval failed

    # Fetch financial data from Alpha Vantage
    print("\nFetching financial data from Alpha Vantage...")
    financial_data = get_alpha_vantage_data(ALPHA_VANTAGE_API_KEY, symbol)
    if financial_data is not None:
        # Extract and compute financial ratios
        print("Extracting and computing financial ratios...")
        ratios_df = extract_convert_and_compute_alpha_data(financial_data)
        if ratios_df is not None:
            print("\nFinancial Ratios:")
            print(ratios_df.to_string(index=False))

            # Generate financial ratios table
            print("Generating financial ratios table...")
            financial_ratios_table(symbol, ratios_df)
        else:
            print("Failed to compute financial ratios.")
    else:
        print("No financial data retrieved from Alpha Vantage.")

if __name__ == "__main__":
    main()