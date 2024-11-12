from flask import Flask, render_template, request
import main

app = Flask(__name__)

@app.route("/")
def home():

     return render_template('home.html')

@app.route("/search")  
def individual():
    symbol = request.args.get('q') 
    df = main.get_historical_prices_yfinance(symbol)
    main.plot_historical_prices(df, symbol) 
    history_url = f'static/history/{symbol}.png'  
    # financial_ratios = main.financial_ratios_table(symbol, df)
    # ratios_url =  f'static/ratios/{symbol}.png'

    return render_template('individual.html', history_url=history_url, symbol=symbol)      #ratios_url = ratios_url
 

if __name__ == "__main__":
    app.run(debug=True)
