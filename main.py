import pandas as pd
import requests
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from scipy import stats
import pandas_market_calendars as mcal
import numpy as np
import seaborn as sns
import time
from scipy.optimize import minimize
import warnings

# Ignore FutureWarnings, do not use in production...
warnings.simplefilter(action='ignore', category=FutureWarning)



#Fetch the data from various sources


#Alpha Vantage not used, as it needs Premium API Key, could be used for price data
def get_historical_prices_adjusted_alpha(symbol, api_key):
    endpoint = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "apikey": api_key,
        "outputsize": "full"  # Get the full data
    }

    response = requests.get(endpoint, params=params)

    if response.status_code != 200:
        print(f"Error {response.status_code}: {response.text}")
        return None

    data = response.json()

    if "Note" in data or "Error Message" in data:
        print(data.get("Note", data.get("Error Message", "Unknown error")))
        return None

    # Extract the required metrics
    try:
        historical_data_adjusted = data['Time Series (Daily Adjusted)']

        # Convert to DataFrame
        df = pd.DataFrame.from_dict(historical_data_adjusted, orient='index')

        # Convert string values to float
        for column in df.columns:
            df[column] = df[column].astype(float)

        # Filter for the last five years
        end_date = datetime.now()
        start_date = end_date - timedelta(days=5 * 365)  # 5 years from today
        df = df[(pd.to_datetime(df.index) >= start_date) & (pd.to_datetime(df.index) <= end_date)]

        # Sort the data in ascending order by date
        df = df.sort_index(ascending=True)

        return df

    except KeyError:
        print(f"Error fetching historical adjusted data for {symbol}. Data received: {data}")
        return None

#yfinance
def get_historical_prices_yfinance(symbol):
    # Fetch data for the stock symbol from yfinance
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5 * 365)  # 5 years from today

    try:
        df = yf.download(symbol, start=start_date, end=end_date)
        return df

    except Exception as e:
        print(f"Error fetching historical data for {symbol}. Error: {str(e)}")
        return None

#Alpha Vantage Financial data for ratios, with some tweaking it can be used to retrieve 5 years of data, but would need further coding in extract_convert_and_compute_alpha_data 
def get_alpha_vantage_data(api_key, symbol):
    base_url = "https://www.alphavantage.co/query"

    # Desired values
    balance_sheet_values = ["shortLongTermDebtTotal", "totalShareholderEquity", "commonStockSharesOutstanding", "shortTermDebt", "longTermDebt", "capitalLeaseObligations"]
    cashflow_values = ["operatingCashflow", "netIncome", "capitalExpenditures", "dividendPayoutPreferredStock"]
    income_values = ["totalRevenue"]
    overview_values = ["EPS", "PERatio", "ProfitMargin", "PriceToSalesRatioTTM", "ReturnOnEquityTTM"]

    # API Call for balance sheet
    balance_sheet_response = requests.get(base_url, params={
        "function": "BALANCE_SHEET",
        "symbol": symbol,
        "apikey": api_key
    }).json()

    # API Call for cashflow statement
    cashflow_response = requests.get(base_url, params={
        "function": "CASH_FLOW",
        "symbol": symbol,
        "apikey": api_key
    }).json()

    # API Call for income statement
    income_response = requests.get(base_url, params={
        "function": "INCOME_STATEMENT",
        "symbol": symbol,
        "apikey": api_key
    }).json()

    # API Call for overview
    overview_response = requests.get(base_url, params={
        "function": "OVERVIEW",
        "symbol": symbol,
        "apikey": api_key
    }).json()

    # Extracting values
    results = {}
    for value in balance_sheet_values:
        results[value] = balance_sheet_response['annualReports'][0].get(value, None)

    for value in cashflow_values:
        results[value] = cashflow_response['annualReports'][0].get(value, None)

    for value in income_values:
        results[value] = income_response['annualReports'][0].get(value, None)

    for value in overview_values:
        results[value] = overview_response.get(value, None)

    return results


#Data cleaning

def missing_values_detection(symbol,df):
    df = pd.DataFrame(df)

    # Check for missing values
    missing_values = df.isnull().sum()

    # If any values are missing, drop rows containing missing values
    if missing_values.sum() > 0:
        print(f"Missing Dataframe values detected in {symbol}:")
        print(missing_values)
        df.dropna(inplace=True)
        print(f"\nDataFrame {symbol} after dropping missing values:")
        print(df)
        return df
    else:
        #No missing values detected. Returning the DataFrame
        return df

def outliers_detection (symbol, df):
    dataset = pd.DataFrame(df)

    # Convert 'Date' column to datetime format (if it isn't already)
    #dataset['Date'] = pd.to_datetime(dataset['Date'])

    # Calculate z-scores for the numeric columns
    z_scores = stats.zscore(dataset[['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']])

    # Set the threshold for identifying outliers
    threshold = 3

    # Identify outliers
    outliers = (z_scores > threshold).any(axis=1)

    # Remove outliers
    dataset_no_outliers = dataset[~outliers]

    # Calculate and print the number of outliers
    num_outliers = outliers.sum()
    if num_outliers > 0:
        print(f"Number of outliers in {symbol}: {num_outliers}")
    return dataset_no_outliers

def detection_duplicates(symbol, df: pd.DataFrame) -> pd.DataFrame:
    # Check for duplicates
    duplicates = df[df.duplicated()]

    # If duplicates are found, print them and return a cleaned DataFrame
    if not duplicates.empty:
        print(f"Duplicates found in {symbol} :\n", duplicates)
        return df.drop_duplicates()
    else:
        return df

def check_and_print_inconsistent_dates(symbol, df: pd.DataFrame):

    def check_inconsistent_trading_dates(df: pd.DataFrame) -> pd.DataFrame:
        # Get the NYSE trading calendar (change 'NYSE' to another exchange if needed)
        nyse = mcal.get_calendar('NYSE')
        
        # Get the valid trading days within the date range of the dataframe
        valid_dates = nyse.schedule(start_date=df.index.min(), end_date=df.index.max())
        valid_dates = valid_dates.index
        
        # Check for dates in the dataframe that are not in the valid trading days
        inconsistent_dates = df[~df.index.isin(valid_dates)]
        
        return inconsistent_dates

    inconsistent_dates = check_inconsistent_trading_dates(df)

    if inconsistent_dates.empty:
        print("No inconsistent dates found.")
        return None
    else:
        print(f"Inconsistent Dates found in {symbol}:")
        for date in inconsistent_dates.index:
            print(date.strftime('%Y-%m-%d'))


#Data preparation

def compute_returns(df):

    # Extracting the first available trading day of each month's 'Adj Close' value
    monthly_first_days_adj_close = df.resample('MS').first()['Adj Close']

    # Extracting the first available trading day of each year's 'Adj Close' value
    annual_first_days_adj_close = df.resample('AS').first()['Adj Close']

    # Calculating the monthly and annual returns
    monthly_returns = (monthly_first_days_adj_close.shift(
        -1) - monthly_first_days_adj_close) / monthly_first_days_adj_close
    annual_returns = (annual_first_days_adj_close.shift(-1) - annual_first_days_adj_close) / annual_first_days_adj_close

    return monthly_returns.dropna().to_frame(name="Monthly Returns"), annual_returns.dropna().to_frame(
        name="Annual Returns")

def compute_last_two_years_returns(df):

    # Extracting the first available trading day of each month's 'Adj Close' value
    monthly_first_days_adj_close = df.resample('MS').first()['Adj Close']

    # Extracting the first available trading day of each year's 'Adj Close' value
    annual_first_days_adj_close = df.resample('AS').first()['Adj Close']

    # Calculating the monthly and annual returns
    monthly_returns = (monthly_first_days_adj_close.shift(
        -1) - monthly_first_days_adj_close) / monthly_first_days_adj_close
    annual_returns = (annual_first_days_adj_close.shift(-1) - annual_first_days_adj_close) / annual_first_days_adj_close

    # Filtering the monthly returns for the last 24 months (2 years)
    monthly_returns_last_two_years = monthly_returns.tail(24).dropna().to_frame(name="Monthly Returns")

    return monthly_returns_last_two_years, annual_returns.dropna().to_frame(name="Annual Returns")

def normalize_stock_prices(df):
    normalized_prices = (df['Adj Close'] / df['Adj Close'].iloc[0]) * 1000
    return pd.DataFrame({'Adj Close': normalized_prices}, index=df.index)

def extract_convert_and_compute_alpha_data(data):
    shortLongTermDebtTotal = float(data['shortLongTermDebtTotal'])
    totalShareholderEquity = float(data['totalShareholderEquity'])
    #commonStockSharesOutstanding = float(data['commonStockSharesOutstanding'])
    shortTermDebt = float(data['shortTermDebt'])
    longTermDebt = float(data['longTermDebt'])
    capitalLeaseObligations = float(data['capitalLeaseObligations'])
    operatingCashflow = float(data['operatingCashflow'])
    #netIncome = float(data['netIncome'])
    capitalExpenditures = float(data['capitalExpenditures'])
    # For 'dividendPayoutPreferredStock', checking if it's not 'None' before converting
    #dividendPayoutPreferredStock = float(data['dividendPayoutPreferredStock']) if data['dividendPayoutPreferredStock'] != 'None' else None
    totalRevenue = float(data['totalRevenue'])

    # Calculate

    DebtToEquity = shortLongTermDebtTotal / totalShareholderEquity
    ReturnOnEquityTTM = float(data['ReturnOnEquityTTM'])
    ProfitMargin = float(data['ProfitMargin'])
    PriceToSalesRatioTTM = float(data['PriceToSalesRatioTTM'])
    EPS = float(data['EPS'])
    FCF = operatingCashflow - capitalExpenditures
    invested_capital = totalShareholderEquity + shortTermDebt + longTermDebt + capitalLeaseObligations
    PERatio = float(data['PERatio'])
    FCF_to_Sales = FCF / totalRevenue
    CROIC = FCF / invested_capital

    results_df = pd.DataFrame({
        'DebtToEquity': [DebtToEquity],
        'ReturnOnEquityTTM': [ReturnOnEquityTTM],
        'ProfitMargin': [ProfitMargin],
        'PriceToSalesRatioTTM': [PriceToSalesRatioTTM],
        'EPS': [EPS],
        'FCF': [FCF],
        'invested_capital': [invested_capital],
        'PERatio': [PERatio],
        'FCF_to_Sales': [FCF_to_Sales],
        'CROIC': [CROIC]
    })

    return results_df


#Data Analysis & Visualization

def plot_historical_prices(df, symbol):
    # Check if '4. close' exists in df columns
    if '4. close' in df.columns:
        close_col = '4. close'
    elif 'Adj Close' in df.columns:
        close_col = 'Adj Close'
    else:
        raise ValueError("Neither '4. close' nor 'Adj Close' column found in the DataFrame.")

    # Plot the "close" prices
    df[close_col].plot(figsize=(14, 7), title=f"Historical Close Prices for {symbol}", grid=True)
    plt.xlabel("Date")
    plt.ylabel("Close Price")
    plt.show()

def analyze_distribution_of_returns(symbol, monthly_returns, annual_returns):
    # Descriptive statistics
    monthly_stats = {
        "Mean": np.mean(monthly_returns),
        "Median": np.median(monthly_returns),
        "Std Dev": np.std(monthly_returns),
        "Skewness": stats.skew(monthly_returns),
        "Kurtosis": stats.kurtosis(monthly_returns)
    }

    annual_stats = {
        "Mean": np.mean(annual_returns),
        "Median": np.median(annual_returns),
        "Std Dev": np.std(annual_returns),
        "Skewness": stats.skew(annual_returns),
        "Kurtosis": stats.kurtosis(annual_returns)
    }

    # Plotting
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 6))

    sns.histplot(monthly_returns, kde=True, ax=axes[0])
    axes[0].set_title(f'Monthly Returns Distribution for {symbol}')
    axes[0].set_xlabel('Monthly Returns')
    axes[0].set_ylabel('Frequency')

    sns.histplot(annual_returns, kde=True, ax=axes[1])
    axes[1].set_title(f'Annual Returns Distribution for {symbol}')
    axes[1].set_xlabel('Annual Returns')
    axes[1].set_ylabel('Frequency')

    plt.tight_layout()
    plt.show()

    return monthly_stats, annual_stats

def financial_ratios_table(symbol, df):
    col_widths = [max(len(str(max(df[col]))), len(col)) * 0.02 for col in df.columns]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('off')
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc = 'center', colWidths=col_widths)

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.2)
    plt.title(f"Financial Ratios table for {symbol}: ")
    plt.show()
    

#Needs to be revised
'''
def create_correlation_matrix(stocks: list, all_financial_data: list, all_monthly_returns: list,
                              all_annual_returns: list):
    # Consolidate all financial data, monthly returns, and annual returns into a single DataFrame
    consolidated_financial_data = pd.concat(all_financial_data, keys=stocks)
    consolidated_monthly_returns = pd.concat(all_monthly_returns, keys=stocks)
    consolidated_annual_returns = pd.concat(all_annual_returns, keys=stocks)

    # Combining the financial data with the returns data
    combined_data = pd.concat([consolidated_financial_data, consolidated_monthly_returns, consolidated_annual_returns],
                              axis=1)

    # Calculate the correlation matrix
    correlation_matrix = combined_data.corr()

    # Visualize the correlation matrix using a heatmap
    plt.figure(figsize=(15, 12))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
    plt.title("Correlation Matrix of Financial Ratios and Stock Returns")
    plt.show()

    return correlation_matrix
'''

#Portfolio Optimization
def optimize_portfolio(returns, num_portfolios=10000, risk_free_rate=0.048):
    num_stocks = returns.shape[1]
    mean_returns = returns.mean()
    cov_matrix = returns.cov()

    # Objective function to minimize (negative Sharpe Ratio)
    def objective(weights):
        portfolio_return = np.sum(mean_returns * weights)
        portfolio_stddev = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        return - (portfolio_return - risk_free_rate) / portfolio_stddev

    # Constraints: weights should sum to 1
    constraints = ({'type': 'eq', 'fun': lambda weights: np.sum(weights) - 1})

    # Boundaries for each weight
    bounds = tuple((0, 1) for stock in range(num_stocks))

    # Initial guess equally distributed
    guess = [1. / num_stocks for stock in range(num_stocks)]

    # Optimization
    optimal_weights = minimize(objective, guess, method='SLSQP', bounds=bounds, constraints=constraints)

    return optimal_weights.x



#Debug
def print_full_dataframe(df):
    #For debugging
    # Save the current settings
    pd.set_option('display.max_rows', None)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', None)

    # Print the entire DataFrame
    print(df)

    # Restore the settings to default values
    pd.reset_option('display.max_rows')
    pd.reset_option('display.max_columns')
    pd.reset_option('display.width')
    pd.reset_option('display.max_colwidth')












#Main
#Alpha Vantage API Key
API_KEY = "NOG8FOUWT300SEL6"

# List of stock symbols
stocks = ["AAPL","MSFT", "GOOG", "NVDA", "META", "AMZN", "TSLA", "RACE",  "KO", "PG", "MA", "COST", "DIS", "TRGP", "SQ", "PYPL", "INTC", "C", "ADBE", "BX"]

all_historical_data_yfinance = {}
all_financial_data = []
#all_monthly_returns = [] #not used, debugging
#all_annual_returns = [] #not used, debugging
all_monthly_returns_df = pd.DataFrame()
all_monthly_returns_df_backtest = pd.DataFrame()

print("Welcome to the Stock Analyzer!\nWe use Alpha Vantage API for financial ratios and yfinance for price data.\n Alpha vantage api on free plan has a limit of 5 calls per minute and 25 calls per day.\nIf you have Alpha Vantage API premium and enough api calls per minute, please input your API key later.\n If you still want to get financial ratios data on the free plan, please input 1 when asked if you have a free plan.\nThis will limit the stock list to 5, and it will take longer to run the program (about 5 minutes for a list of 5 stock).")

use_alpha_api = 0
use_alpha_api = int(input("Use Alpha Vantage API? 1 = Yes, 0 = No: "))
if use_alpha_api == 1:
    API_KEY = input("Please input your Alpha Vantage API Key: ")
else:
    None

alpha_free = 0
if use_alpha_api == 1:
    alpha_free = int(input("Limit financial ratios data API calls to 5 stocks to not hit the free plan Alpha Vantage stocks daily API limit?\n 1 = Yes, 0 = No: "))
    
    if alpha_free == 1:
        #Shorten stock list to not hit the api calls limit on free plan. This will only affect financial ratios, not price data
        stocks = stocks[:5]
    else:
        None
else:
    None
    



cycle_number = 0

# Fetch data for each stock and print it
for stock in stocks:
    
    cycle_number += 1

    symbol = stock
    api_key = API_KEY
    
    #Fetch data

    df = get_historical_prices_yfinance(symbol)

    # Cleaning

    df_checked_missing = missing_values_detection(symbol, df)
    df_checked_outliers = outliers_detection(symbol, df_checked_missing)
    df_checked_duplicates = detection_duplicates(symbol, df_checked_outliers)

    check_and_print_inconsistent_dates(symbol, df_checked_duplicates)
    historical_df_cleaned = df_checked_duplicates

    # Returns and normalize

    monthly_returns, annual_returns = compute_returns(historical_df_cleaned)
    normalized_prices = normalize_stock_prices(historical_df_cleaned)
    all_monthly_returns_df[symbol] = monthly_returns['Monthly Returns']
    #all_monthly_returns.append(monthly_returns) #corr matrix stuff 
    #all_annual_returns.append(annual_returns) #corr matrix stuff
    
    #Monthly Returns for Backtest
    monthly_returns_backtest, annual_returns_backtest = compute_last_two_years_returns(historical_df_cleaned)
    all_monthly_returns_df_backtest[symbol] = monthly_returns_backtest['Monthly Returns']

    # Get financial ratios
    if use_alpha_api == 1:
        alpha_data = get_alpha_vantage_data(api_key, symbol)
        financial_ratios_df = extract_convert_and_compute_alpha_data(alpha_data)
        print(f"Printed financial ratios for {symbol}:")
        print(financial_ratios_df)
        print("The Graphical table")
        financial_ratios_table(symbol,financial_ratios_df)
        all_financial_data.append(financial_ratios_df)
    else:
        None

    # Visualize
    plot_historical_prices(historical_df_cleaned, symbol)

    #Analyze distribution of returns

    analyze_distribution_of_returns(symbol, monthly_returns, annual_returns)
    
    if alpha_free == 1:
        #Alpha Vantage free plan limit
        if cycle_number < len(stocks):
            print("Waiting 60 seconds to avoid Alpha Vantage API limit...")
            time.sleep(60)
            print("Waiting Done")
        else:
            None
    else:
        #yfinance http request limit
        time.sleep(1)



#After data collection:

#Correlation Matrix
#create_correlation_matrix(stocks, all_financial_data, all_monthly_returns, all_annual_returns)

#Construct Portfolio
optimal_weights = optimize_portfolio(all_monthly_returns_df)
print("Optimal weights calculated for the Portfolio:", optimal_weights)

#Backtest
# Calculate the portfolio return
portfolio_returns = (all_monthly_returns_df_backtest * optimal_weights).sum(axis=1)

# Calculate cumulative returns
cumulative_returns = (portfolio_returns + 1).cumprod()

# Plot cumulative returns
cumulative_returns.plot(figsize=(14, 7), title="Portfolio Cumulative Returns", grid=True)
plt.xlabel("Date")
plt.ylabel("Cumulative Returns")
plt.show()

# Calculate the annualized return
annualized_return = (cumulative_returns[-1]) ** (12 / len(cumulative_returns)) - 1

# Calculate the annualized volatility
annualized_volatility = portfolio_returns.std() * np.sqrt(12)

# Calculate the Sharpe ratio
sharpe_ratio = (annualized_return - 0.017) / annualized_volatility

# Print the results
print(f"Annualized return: {round(annualized_return * 100, 2)}%")
print(f"Annualized volatility: {round(annualized_volatility * 100, 2)}%")
print(f"Sharpe Ratio: {round(sharpe_ratio, 2)}")