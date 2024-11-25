import pandas as pd
import requests
import yfinance as yf
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
plt.switch_backend('agg')
from scipy import stats
import pandas_market_calendars as mcal
import numpy as np
import seaborn as sns
import time
from scipy.optimize import minimize
import warnings

# Ignore FutureWarnings, do not use in production...
warnings.simplefilter(action='ignore', category=FutureWarning)


# Fetch the data from various sources

def get_historical_prices_adjusted_alpha(symbol, api_key):
    endpoint = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY",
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
        historical_data_adjusted = data['Time Series (Daily)']

        # Convert to DataFrame
        df = pd.DataFrame.from_dict(historical_data_adjusted, orient='index')

        # Rename columns to match OHLC format
        df.columns = ['open', 'high', 'low', 'close', 'volume']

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

# yfinance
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

# Alpha Vantage Financial data for ratios, with some tweaking it can be used to retrieve 5 years of data, but would need further coding in extract_convert_and_compute_alpha_data 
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
    monthly_returns = (monthly_first_days_adj_close.shift(-1) - monthly_first_days_adj_close) / monthly_first_days_adj_close
    annual_returns = (annual_first_days_adj_close.shift(-1) - annual_first_days_adj_close) / annual_first_days_adj_close


    print("heeere: ",  monthly_returns.dropna())
    print(monthly_returns.columns)

    return monthly_returns.dropna().to_frame(name="Monthly Returns"), annual_returns.dropna().to_frame(name="Annual Returns")

def compute_last_two_years_returns(df):

    # Extracting the first available trading day of each month's 'Adj Close' value
    monthly_first_days_adj_close = df.resample('MS').first()['Adj Close']

    # Extracting the first available trading day of each year's 'Adj Close' value
    annual_first_days_adj_close = df.resample('AS').first()['Adj Close']

    # Calculating the monthly and annual returns
    monthly_returns = (monthly_first_days_adj_close.shift(-1) - monthly_first_days_adj_close) / monthly_first_days_adj_close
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
    dividendPayoutPreferredStock = float(data['dividendPayoutPreferredStock']) if data['dividendPayoutPreferredStock'] != 'None' else None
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
    # plt.show()
    plt.savefig(f'static/history/{symbol}.png')  # Save to 'static' folder
    plt.close()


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
    #plt.show()
    plt.savefig(f'static/stats/{symbol}.png', bbox_inches='tight')  # Save with tighter bounding box
    plt.close() 

    return monthly_stats, annual_stats

# def financial_ratios_table(symbol, df):
#     col_widths = [max(len(str(max(df[col]))), len(col)) * 0.02 for col in df.columns]

#     fig, ax = plt.subplots(figsize=(12, 4))
#     ax.axis('off')
#     tbl = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc = 'center', colWidths=col_widths)

#     tbl.auto_set_font_size(False)
#     tbl.set_fontsize(10)
#     tbl.scale(1.2, 1.2)
#     plt.title(f"Financial Ratios table for {symbol}: ")
#     #plt.show()
#     plt.savefig(f'static/ratios/{symbol}.png')  # Save to 'static' folder
#     plt.close()
def financial_ratios_table(symbol, df):
    # Calculate dynamic figure size based on DataFrame dimensions
    num_rows, num_cols = df.shape
    fig_width = min(18, 2 + num_cols * 1.5)  # Limit max width
    fig_height = min(12, 1 + num_rows * 0.5)  # Limit max height
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis('off')  # Hide axes

    # Set up table with improved scaling
    tbl = ax.table(cellText=df.values, colLabels=df.columns, loc='center', cellLoc='center')
    
    # Adjust font size and cell padding for readability
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.2)

    # Make columns fit by setting specific column widths
    col_widths = [max(len(str(val)) for val in df[col].astype(str)) * 0.02 + 0.1 for col in df.columns]
    for i, col_width in enumerate(col_widths):
        tbl.auto_set_column_width(i)
    
    # Improve title appearance
    plt.title(f"Financial Ratios Table for {symbol}", fontsize=14, fontweight='bold')

    # Save the table image
    plt.savefig(f'static/ratios/{symbol}.png', bbox_inches='tight')  # Save with tighter bounding box
    plt.close()    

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



# print(get_historical_prices_adjusted_alpha("NVDA", 'VUY48M86AF47MVIJ'))
#df = get_historical_prices_adjusted_alpha("NVDA", 'MMZPRA214JVSGP22')
# df = get_historical_prices_yfinance("NVDA")
# monthly_returns, annual_returns = compute_returns(df)
# print("RESULTS:  ", monthly_returns)
# analyze_distribution_of_returns("NVDA", monthly_returns['Monthly Returns'], annual_returns['Annual Returns'])
#historical_prices = plot_historical_prices(df, "NVDA") 
# financial_ratios = financial_ratios_table("NVDA", df)



# symbol = "NVDA"
# df = missing_values_detection(symbol, df)
# df = outliers_detection(symbol, df)
# df = detection_duplicates(symbol, df)
# plot_historical_prices(df, "NVDA")






#Main
#Alpha Vantage API Key
API_KEY = "NOG8FOUWT300SEL6"

# List of stock symbols
stocks = ["AAPL","MSFT", "GOOG", "NVDA", "META", "AMZN", "TSLA", "RACE",  "KO", "PG", "MA", "COST", "DIS", "TRGP", "SQ", "PYPL", "INTC", "C", "ADBE", "BX"]





def main():
    
    api_key = 'NOG8FOUWT300SEL6'
    symbol = 'AAPL' 

    # Test get_historical_prices_adjusted_alpha
    print("Testing get_historical_prices_adjusted_alpha...")
    df_alpha = get_historical_prices_adjusted_alpha(symbol, api_key)
    if df_alpha is not None:
        print("\nAlpha Vantage Adjusted Historical Prices (first 5 rows):")
        print(df_alpha.head())
    else:
        print("No data retrieved from get_historical_prices_adjusted_alpha.")

    # Test get_historical_prices_yfinance
    print("\nTesting get_historical_prices_yfinance...")
    df_yfinance = get_historical_prices_yfinance(symbol)
    if df_yfinance is not None:
        print("\nyfinance Historical Prices (first 5 rows):")
        print(df_yfinance.head())
    else:
        print("No data retrieved from get_historical_prices_yfinance.")

    # Test get_alpha_vantage_data
    print("\nTesting get_alpha_vantage_data...")
    financial_data = get_alpha_vantage_data(api_key, symbol)
    if financial_data is not None:
        print("\nAlpha Vantage Financial Data:")
        for key, value in financial_data.items():
            print(f"{key}: {value}")
    else:
        print("No data retrieved from get_alpha_vantage_data.")

if __name__ == "__main__":
    main()
