# app.py

from flask import Flask, render_template, request, jsonify
from trading_core import SniperEngine

app = Flask(__name__)
bot = SniperEngine()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/get_config')
def get_config():
    # Load saved keys and settings
    return jsonify(bot.config)

@app.route('/connect', methods=['POST'])
def connect():
    data = request.json
    success, msg = bot.connect(data['apiKey'], data['secret'])
    if success:
        return jsonify({'status': 'ok', 'balance': msg})
    return jsonify({'status': 'error', 'message': msg})

@app.route('/train', methods=['POST'])
def train():
    data = request.json
    coins = [c.strip() for c in data['coins'].split(',')]
    status = bot.train_brain(coins)
    return jsonify({'status': status})

@app.route('/backtest', methods=['POST'])
def backtest():
    data = request.json
    coins = [c.strip() for c in data['coins'].split(',')]
    results = bot.run_backtest(
        coins, int(data['days']), 
        int(data['leverage']), float(data['risk_pct'])
    )
    return jsonify({'results': results})

@app.route('/start_trading', methods=['POST'])
def start_trading():
    data = request.json
    coins = data['coins'].split(',')
    bot.start_live(coins, int(data['leverage']), float(data['risk_pct']))
    return jsonify({'status': 'started'})

@app.route('/stop_trading', methods=['POST'])
def stop_trading():
    bot.stop_live()
    return jsonify({'status': 'stopped'})

@app.route('/logs')
def get_logs():
    return jsonify({'logs': bot.logs})

@app.route('/is_running')
def is_running():
    return jsonify({'running': bot.is_trading})

if __name__ == '__main__':

    app.run(debug=True, host='0.0.0.0')

