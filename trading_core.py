import ccxt
import pandas as pd
import numpy as np
import joblib
import time
import threading
import json
import os
from xgboost import XGBClassifier

# --- PATH SETUP (FIXES FILE NOT FOUND ERROR) ---
# ෆයිල් එක තියෙන තැන හරියටම හොයාගන්නා කෝඩ් එක
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, 'config.json')
MODEL_FILE = os.path.join(BASE_DIR, 'app_model.pkl')

class SniperEngine:
    def __init__(self):
        self.exchange = None       # Private (Trading - Requires Keys)
        # Public Exchange (Data Fetching - No Keys Needed)
        self.public_exchange = ccxt.binance({
            'options': {'defaultType': 'future'},
            'enableRateLimit': True
        })
        self.model = None
        self.is_trading = False
        self.logs = []
        self.active_trades = {}
        self.config = self.load_config()

    def log(self, message):
        timestamp = time.strftime("%H:%M:%S")
        print(f"[LOG] {message}") # Print to CMD for debugging
        self.logs.insert(0, f"[{timestamp}] {message}") 
        if len(self.logs) > 200: self.logs.pop()

    def load_config(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f:
                    return json.load(f)
            except: pass
        return {}

    def save_config(self, new_data):
        self.config.update(new_data)
        try:
            with open(CONFIG_FILE, 'w') as f:
                json.dump(self.config, f)
        except Exception as e:
            print(f"Error saving config: {e}")

    def connect(self, api_key, secret):
        try:
            self.exchange = ccxt.binance({
                'apiKey': api_key, 'secret': secret,
                'options': {'defaultType': 'future'}
            })
            balance = self.exchange.fetch_balance()
            self.save_config({"apiKey": api_key, "secret": secret})
            return True, balance['total']['USDT']
        except Exception as e:
            return False, str(e)

    def fetch_ohlcv(self, symbol, limit=1000):
        # Use PUBLIC exchange (No keys needed)
        try:
            ohlcv = self.public_exchange.fetch_ohlcv(symbol, '4h', limit=limit)
            df = pd.DataFrame(ohlcv, columns=['time', 'open', 'high', 'low', 'close', 'vol'])
            return df
        except Exception as e:
            print(f"❌ DATA ERROR on {symbol}: {e}")
            return None

    def add_features(self, df, btc_df):
        # 1. ATR
        df['atr'] = (df['high'] - df['low']).rolling(14).mean()
        
        # 2. ADX
        plus_dm = df['high'].diff().clip(lower=0)
        minus_dm = df['low'].diff().clip(upper=0).abs()
        tr = df['atr']
        plus_di = 100 * (plus_dm.ewm(alpha=1/14).mean() / tr)
        minus_di = 100 * (minus_dm.ewm(alpha=1/14).mean() / tr)
        dx = (np.abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
        df['adx'] = dx.rolling(14).mean()

        # 3. RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # 4. Trends
        df['ema_200'] = df['close'].ewm(span=200).mean()
        df['trend_dist'] = (df['close'] - df['ema_200']) / df['close']
        
        # 5. BTC Correlation
        min_len = min(len(df), len(btc_df))
        btc_trend = np.where(btc_df['close'].iloc[-min_len:] > btc_df['close'].ewm(span=200).mean().iloc[-min_len:], 1, 0)
        df = df.iloc[-min_len:].copy()
        df['btc_trend'] = btc_trend

        # 6. Target (2xATR Move)
        future_max = df['high'].rolling(3).max().shift(-3)
        future_min = df['low'].rolling(3).min().shift(-3)
        df['target'] = 0
        df.loc[future_max > (df['close'] + (2 * df['atr'])), 'target'] = 1 
        df.loc[future_min < (df['close'] - (2 * df['atr'])), 'target'] = 2 
        
        return df.dropna()

    def train_brain(self, coins):
        self.save_config({"coins": ", ".join(coins)})
        self.log(f"Training started for: {coins}")
        
        # Fetch BTC Data first (Crucial)
        btc_df = self.fetch_ohlcv('BTC/USDT', limit=1500)
        if btc_df is None or btc_df.empty:
            self.log("❌ Error: Could not fetch BTC data. Check internet.")
            return "Failed"
        
        master_data = []
        for coin in coins:
            self.log(f"Fetching data for {coin}...")
            df = self.fetch_ohlcv(coin, limit=1500)
            if df is not None and not df.empty:
                processed = self.add_features(df, btc_df)
                master_data.append(processed)
        
        if not master_data:
            self.log("❌ Error: No data collected.")
            return "Failed"
        
        full_df = pd.concat(master_data)
        
        waits = full_df[full_df['target'] == 0]
        buys = full_df[full_df['target'] == 1]
        sells = full_df[full_df['target'] == 2]
        
        if len(buys) < 10 or len(sells) < 10:
             self.log("❌ Not enough signals to train. Add more coins/data.")
             return "Failed"

        min_len = min(len(buys), len(sells))
        
        # Balance Data 1:1:1
        balanced = pd.concat([
            waits.sample(min_len, random_state=42),
            buys.sample(min_len, random_state=42),
            sells.sample(min_len, random_state=42)
        ]).sample(frac=1)
        
        features = ['rsi', 'trend_dist', 'adx', 'atr', 'btc_trend']
        self.model = XGBClassifier(n_estimators=400, learning_rate=0.015, max_depth=6, objective='multi:softprob')
        self.model.fit(balanced[features], balanced['target'])
        
        # Save Model
        try:
            joblib.dump(self.model, MODEL_FILE)
            self.log(f"✅ Training Complete! Model saved.")
            return "Success"
        except Exception as e:
            self.log(f"❌ Error saving model: {e}")
            return "Failed"

    def run_backtest(self, coins, days, leverage, risk_pct):
        # Check if Model exists using Absolute Path
        if not os.path.exists(MODEL_FILE):
            return [{
                'coin': "ERROR", 
                'trades': 0, 
                'win_rate': "0%", 
                'final_bal': "$0", 
                'profit': "0%", 
                'risk': "Model Not Found! Please TRAIN first."
            }]

        self.save_config({"leverage": leverage, "risk_pct": risk_pct})
        
        try:
            self.model = joblib.load(MODEL_FILE)
        except:
             return [{'coin': "Error", 'risk': "Model Corrupted. Retrain."}]

        btc_df = self.fetch_ohlcv('BTC/USDT', limit=days*6 + 200)
        if btc_df is None: return []

        results = []
        SIM_BALANCE = 1000 
        
        for coin in coins:
            df = self.fetch_ohlcv(coin, limit=days*6 + 200)
            if df is None: continue
            
            df = self.add_features(df, btc_df)
            features = ['rsi', 'trend_dist', 'adx', 'atr', 'btc_trend']
            probs = self.model.predict_proba(df[features])
            
            balance = SIM_BALANCE
            wins = 0; losses = 0; trades = 0
            
            MAX_HOLD = 6
            i = 0
            while i < len(df) - MAX_HOLD:
                p_buy, p_sell = probs[i][1], probs[i][2]
                row = df.iloc[i]
                
                action = "WAIT"
                if row['adx'] > 20:
                    if p_buy > 0.50 and row['close'] > row['ema_200']: action = "BUY"
                    elif p_sell > 0.50 and row['close'] < row['ema_200']: action = "SELL"
                
                if action != "WAIT":
                    trades += 1
                    entry = row['close']
                    atr = row['atr']
                    pnl_pct = 0
                    
                    if action == "BUY":
                        sl = entry - (1.5 * atr); tp = entry + (4.0 * atr)
                        for j in range(1, MAX_HOLD+1):
                            curr = df.iloc[i+j]
                            raw_change = (curr['close'] - entry) / entry
                            
                            # Check Hit
                            if curr['low'] <= sl: pnl_pct = ((sl-entry)/entry)*leverage; losses+=1; i+=j; break
                            elif curr['high'] >= tp: pnl_pct = ((tp-entry)/entry)*leverage; wins+=1; i+=j; break
                            
                            # Trailing
                            if (curr['high'] - entry) > (1.0*atr): sl = max(sl, entry)
                            
                            if j == MAX_HOLD: pnl_pct = raw_change * leverage; (wins if pnl_pct>0 else losses); wins+=1 if pnl_pct>0 else 0; i+=j
                    
                    elif action == "SELL":
                        sl = entry + (1.5 * atr); tp = entry - (4.0 * atr)
                        for j in range(1, MAX_HOLD+1):
                            curr = df.iloc[i+j]
                            raw_change = (entry - curr['close']) / entry
                            
                            if curr['high'] >= sl: pnl_pct = ((entry-sl)/entry)*leverage; losses+=1; i+=j; break
                            elif curr['low'] <= tp: pnl_pct = ((entry-tp)/entry)*leverage; wins+=1; i+=j; break
                            
                            # Trailing
                            if (entry - curr['low']) > (1.0*atr): sl = min(sl, entry)

                            if j == MAX_HOLD: pnl_pct = raw_change * leverage; (wins if pnl_pct>0 else losses); wins+=1 if pnl_pct>0 else 0; i+=j
                    
                    balance += (balance * (risk_pct/100) * pnl_pct)
                else:
                    i += 1
            
            risk_status = "Safe" if (wins/(trades+1e-9)) > 0.35 else "High Risk"
            profit_val = ((balance-SIM_BALANCE)/SIM_BALANCE)*100
            profit_str = f"{profit_val:.1f}%"
            if profit_val > 0: profit_str = "+" + profit_str

            results.append({
                'coin': coin, 'trades': trades, 
                'win_rate': f"{(wins/(trades+1e-9)*100):.1f}%",
                'final_bal': f"${balance:.2f}",
                'profit': profit_str,
                'risk': risk_status
            })
            
        return results

    def start_live(self, coins, leverage, risk_pct):
        self.is_trading = True
        self.trade_thread = threading.Thread(target=self._live_loop, args=(coins, leverage, risk_pct))
        self.trade_thread.start()
        self.log(f"Live Trading Started on {coins} with {risk_pct}% Risk")

    def stop_live(self):
        self.is_trading = False
        self.log("Stopping Live Trading...")

    def _live_loop(self, coins, leverage, risk_pct):
        if os.path.exists(MODEL_FILE):
            self.model = joblib.load(MODEL_FILE)
        else:
            self.log("❌ Error: Model file missing. Cannot trade.")
            self.is_trading = False
            return

        self.log("Brain Loaded. Scanning Market...")
        
        while self.is_trading:
            try:
                # Use Public Exchange for Data
                btc_df = self.fetch_ohlcv('BTC/USDT', limit=250)
                
                # Try to get Balance (If keys work)
                usdt_balance = 0
                if self.exchange:
                    try:
                        bal = self.exchange.fetch_balance()
                        usdt_balance = bal['total']['USDT']
                    except: pass
                
                for coin in coins:
                    if not self.is_trading: break
                    if coin in self.active_trades: continue 

                    df = self.fetch_ohlcv(coin, limit=250)
                    if df is None: continue

                    df = self.add_features(df, btc_df)
                    latest = df.iloc[-1]
                    
                    features = pd.DataFrame([[latest['rsi'], latest['trend_dist'], latest['adx'], latest['atr'], latest['btc_trend']]], 
                                            columns=['rsi', 'trend_dist', 'adx', 'atr', 'btc_trend'])
                    
                    probs = self.model.predict_proba(features)[0]
                    p_buy, p_sell = probs[1], probs[2]
                    
                    action = None
                    if latest['adx'] > 20:
                        if p_buy > 0.50 and latest['close'] > latest['ema_200']: action = "BUY"
                        elif p_sell > 0.50 and latest['close'] < latest['ema_200']: action = "SELL"
                    
                    if action:
                        trade_amt = (usdt_balance * (risk_pct / 100)) * leverage if usdt_balance > 0 else 0
                        self.log(f"🚀 SIGNAL: {coin} {action} | Est. Size: ${trade_amt:.2f}")
                        self.active_trades[coin] = {'entry': latest['close'], 'type': action}
                
                time.sleep(60) 
            except Exception as e:
                self.log(f"Loop Error: {str(e)}")
                time.sleep(60)