import warnings
warnings.filterwarnings("ignore")

from flask import Flask, request, jsonify, render_template
import yfinance as yf
import anthropic
import pandas as pd
import numpy as np
import json
import re
import os
import csv
from ta.momentum import RSIIndicator
from ta.trend import MACD, EMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands
from ta.volume import OnBalanceVolumeIndicator
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from datetime import datetime

app = Flask(__name__)

# ══════════════════════════════════════════════════════════════
#  CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════
API_KEY     = os.environ.get("ANTHROPIC_API_KEY", "TU_API_KEY_AQUI")
CAPITAL_USD = float(os.environ.get("CAPITAL_USD", "5000"))

DIR            = os.path.dirname(os.path.abspath(__file__))
WATCHLIST_FILE = os.path.join(DIR, "data", "watchlist.json")
JOURNAL_FILE   = os.path.join(DIR, "data", "diario_trades.csv")
POSITIONS_FILE = os.path.join(DIR, "data", "posiciones.json")
PERFIL_FILE    = os.path.join(DIR, "data", "perfil.json")

os.makedirs(os.path.join(DIR, "data"), exist_ok=True)

PERFILES = {
    "1": {"nombre": "Conservador", "ml_threshold": 0.70, "max_por_trade": 0.15,
          "riesgo_max": 0.01, "tp_pct": 3.0, "sl_pct": 1.5, "color": "#3b82f6"},
    "2": {"nombre": "Moderado",    "ml_threshold": 0.55, "max_por_trade": 0.20,
          "riesgo_max": 0.015, "tp_pct": 4.0, "sl_pct": 2.0, "color": "#06b6d4"},
    "3": {"nombre": "Arriesgado",  "ml_threshold": 0.45, "max_por_trade": 0.25,
          "riesgo_max": 0.02, "tp_pct": 5.0, "sl_pct": 2.0, "color": "#f59e0b"},
    "4": {"nombre": "Agresivo",    "ml_threshold": 0.40, "max_por_trade": 0.30,
          "riesgo_max": 0.03, "tp_pct": 6.0, "sl_pct": 2.5, "color": "#ef4444"},
}

JOURNAL_HEADERS = ["fecha","ticker","señal","entrada","stop_loss","take_profit",
                   "acciones","inversion","resultado","pnl_usd","notas"]

# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════
def load_perfil():
    if os.path.exists(PERFIL_FILE):
        with open(PERFIL_FILE) as f:
            return PERFILES.get(json.load(f).get("key","3"), PERFILES["3"])
    return PERFILES["3"]

def load_watchlist():
    if os.path.exists(WATCHLIST_FILE):
        with open(WATCHLIST_FILE) as f: return json.load(f)
    return ["AAPL","TSLA","NVDA","SPY","QQQ"]

def save_watchlist(wl):
    with open(WATCHLIST_FILE,"w") as f: json.dump(wl, f)

def load_positions():
    if os.path.exists(POSITIONS_FILE):
        with open(POSITIONS_FILE) as f: return json.load(f)
    return []

def save_positions(p):
    with open(POSITIONS_FILE,"w") as f: json.dump(p, f, indent=2)

def init_journal():
    if not os.path.exists(JOURNAL_FILE):
        with open(JOURNAL_FILE,"w",newline="") as f:
            csv.DictWriter(f, fieldnames=JOURNAL_HEADERS).writeheader()

def save_trade(trade):
    init_journal()
    with open(JOURNAL_FILE,"a",newline="") as f:
        csv.DictWriter(f, fieldnames=JOURNAL_HEADERS).writerow(trade)

def get_data(ticker, period="6mo"):
    df = yf.download(ticker, period=period, interval="1d",
                     progress=False, auto_adjust=True)
    if df.empty: raise ValueError(f"Sin datos para {ticker}")
    df.dropna(inplace=True)
    return df

def calc_indicators(df):
    close = df["Close"].squeeze()
    high  = df["High"].squeeze()
    low   = df["Low"].squeeze()
    rsi      = RSIIndicator(close, 14).rsi().iloc[-1]
    macd_obj = MACD(close)
    ema9  = EMAIndicator(close, 9).ema_indicator().iloc[-1]
    ema21 = EMAIndicator(close, 21).ema_indicator().iloc[-1]
    ema50 = EMAIndicator(close, 50).ema_indicator().iloc[-1]
    atr   = AverageTrueRange(high, low, close, 14).average_true_range().iloc[-1]
    price = float(close.iloc[-1])
    prev  = float(close.iloc[-2])
    wk    = float(close.iloc[-6])  if len(close)>=6  else prev
    mo    = float(close.iloc[-22]) if len(close)>=22 else prev
    return {
        "price": price,
        "change_day":   (price-prev)/prev*100,
        "change_week":  (price-wk)/wk*100,
        "change_month": (price-mo)/mo*100,
        "rsi": float(rsi),
        "macd": float(macd_obj.macd().iloc[-1]),
        "macd_signal": float(macd_obj.macd_signal().iloc[-1]),
        "macd_hist": float(macd_obj.macd_diff().iloc[-1]),
        "ema9": float(ema9), "ema21": float(ema21), "ema50": float(ema50),
        "atr": float(atr),
        "support": float(df.tail(60)["Low"].values.min()),
        "resistance": float(df.tail(60)["High"].values.max()),
    }

def ask_ai(ticker, ind):
    client = anthropic.Anthropic(api_key=API_KEY)
    prompt = f"""Eres un trader experto en SWING TRADING americano (1-3 semanas).
TICKER: {ticker} | Precio: ${ind['price']:.2f}
Cambio día/sem/mes: {ind['change_day']:+.2f}% / {ind['change_week']:+.2f}% / {ind['change_month']:+.2f}%
RSI:{ind['rsi']:.1f} | MACD:{ind['macd']:.4f} | Signal:{ind['macd_signal']:.4f} | Hist:{ind['macd_hist']:.4f}
EMA9:${ind['ema9']:.2f} EMA21:${ind['ema21']:.2f} EMA50:${ind['ema50']:.2f} ATR:${ind['atr']:.2f}
Soporte:${ind['support']:.2f} Resistencia:${ind['resistance']:.2f}

Responde SOLO JSON (sin markdown):
{{"signal":"ENTRAR"|"SALIR"|"ESPERAR","confidence":1-100,"timeframe":"X-X semanas",
"entry":numero,"stop_loss":numero,"take_profit":numero,"risk_reward":"1:X",
"reason":"2-3 oraciones en español","catalyst":"1 oración","warning":"1 oración"}}"""
    msg = client.messages.create(model="claude-haiku-4-5-20251001", max_tokens=500,
                                  messages=[{"role":"user","content":prompt}])
    text = msg.content[0].text.strip()
    try: return json.loads(text)
    except:
        m = re.search(r'\{[\s\S]*\}', text)
        if m: return json.loads(m.group())
        raise ValueError("No se pudo parsear IA")

def calc_position(price, stop_loss):
    perfil = load_perfil()
    rpa = abs(price - stop_loss)
    if rpa <= 0: return {}
    acc = min(int((CAPITAL_USD*perfil["riesgo_max"])/rpa),
              int((CAPITAL_USD*perfil["max_por_trade"])/price))
    acc = max(acc, 1)
    costo = acc * price
    return {"acciones":acc,"costo_total":round(costo,2),
            "perdida_max":round(acc*rpa,2),
            "pct_capital":round(costo/CAPITAL_USD*100,1),
            "capital_resto":round(CAPITAL_USD-costo,2)}

def build_features(df):
    close = df["Close"].squeeze()
    high  = df["High"].squeeze()
    low   = df["Low"].squeeze()
    vol   = df["Volume"].squeeze()
    feat  = pd.DataFrame(index=df.index)
    feat["rsi"]         = RSIIndicator(close,14).rsi()
    feat["macd_hist"]   = MACD(close).macd_diff()
    feat["ema9"]        = EMAIndicator(close,9).ema_indicator()
    feat["ema21"]       = EMAIndicator(close,21).ema_indicator()
    feat["ema50"]       = EMAIndicator(close,50).ema_indicator()
    feat["atr"]         = AverageTrueRange(high,low,close,14).average_true_range()
    feat["obv"]         = OnBalanceVolumeIndicator(close,vol).on_balance_volume()
    bb                  = BollingerBands(close,20)
    feat["bb_pct"]      = bb.bollinger_pband()
    feat["price_ema9"]  = (close-feat["ema9"])/feat["ema9"]*100
    feat["price_ema21"] = (close-feat["ema21"])/feat["ema21"]*100
    feat["ret1"]        = close.pct_change(1)*100
    feat["ret5"]        = close.pct_change(5)*100
    feat["ret10"]       = close.pct_change(10)*100
    feat["vol_ratio"]   = vol/vol.rolling(20).mean()
    future = close.shift(-10)
    feat["target"] = ((future-close)/close*100 >= 3).astype(int)
    return feat.dropna()

def run_ml_analysis(ticker):
    df = yf.download(ticker, period="2y", interval="1d",
                     progress=False, auto_adjust=True)
    df.dropna(inplace=True)
    if len(df) < 150: return None
    feat = build_features(df)
    if len(feat) < 100: return None
    feature_cols = [c for c in feat.columns if c != "target"]
    X = feat[feature_cols].values
    y = feat["target"].values
    split = int(len(X)*0.8)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[:split])
    X_test  = scaler.transform(X[split:])
    model = RandomForestClassifier(n_estimators=100, max_depth=5,
                                   random_state=42, class_weight="balanced")
    model.fit(X_train, y[:split])
    acc  = accuracy_score(y[split:], model.predict(X_test))*100
    prob = model.predict_proba(scaler.transform([feat[feature_cols].iloc[-1].values]))[0][1]*100
    importances = sorted(zip(feature_cols, model.feature_importances_),
                         key=lambda x: -x[1])[:5]
    signal = "ALCISTA" if prob>=60 else "BAJISTA" if prob<40 else "NEUTRAL"
    return {"prob":round(prob,1),"acc":round(acc,1),"signal":signal,
            "top_features":[{"name":n,"score":round(s*100,1)} for n,s in importances]}

def get_analyst_ratings(ticker):
    try:
        tk   = yf.Ticker(ticker)
        recs = tk.recommendations
        if recs is None or recs.empty: return []
        recs = recs.tail(6)
        result = []
        for _, row in recs.iterrows():
            result.append({
                "fecha":  str(row.name)[:10],
                "firma":  str(row.get("Firm", row.get("firm","N/A"))),
                "action": str(row.get("Action", row.get("action","N/A"))),
                "to":     str(row.get("To Grade", row.get("toGrade",""))),
                "from":   str(row.get("From Grade", row.get("fromGrade",""))),
            })
        return result
    except: return []

def get_news(ticker):
    try:
        news = yf.Ticker(ticker).news
        if not news: return []
        result = []
        for item in news[:6]:
            ptime = item.get("providerPublishTime",0)
            if ptime:
                diff = datetime.now()-datetime.fromtimestamp(ptime)
                hace = f"{diff.days}d" if diff.days>0 else f"{diff.seconds//3600}h"
            else: hace = "?"
            result.append({
                "title":     item.get("title","")[:100],
                "publisher": item.get("publisher",""),
                "hace":      hace,
            })
        return result
    except: return []

# ══════════════════════════════════════════════════════════════
#  RUTAS API
# ══════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/config")
def api_config():
    perfil = load_perfil()
    return jsonify({
        "capital": CAPITAL_USD,
        "perfil": perfil,
        "perfiles": PERFILES,
        "watchlist": load_watchlist(),
    })

@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    ticker = request.json.get("ticker","").upper().strip()
    if not ticker: return jsonify({"error":"Ticker requerido"}), 400
    try:
        df  = get_data(ticker)
        ind = calc_indicators(df)
        ai  = ask_ai(ticker, ind)
        pos = calc_position(ai.get("entry", ind["price"]), ai.get("stop_loss", 0))
        return jsonify({"ticker":ticker,"indicators":ind,"ai":ai,"position":pos})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/ml", methods=["POST"])
def api_ml():
    ticker = request.json.get("ticker","").upper().strip()
    try:
        result = run_ml_analysis(ticker)
        if not result: return jsonify({"error":"Datos insuficientes"}), 400
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/news", methods=["POST"])
def api_news():
    ticker = request.json.get("ticker","").upper().strip()
    return jsonify({
        "ratings": get_analyst_ratings(ticker),
        "news":    get_news(ticker),
    })

@app.route("/api/scan", methods=["POST"])
def api_scan():
    wl = load_watchlist()
    results = []
    for ticker in wl:
        try:
            df  = get_data(ticker)
            ind = calc_indicators(df)
            ai  = ask_ai(ticker, ind)
            results.append({"ticker":ticker,"price":ind["price"],
                            "signal":ai.get("signal"),"confidence":ai.get("confidence"),
                            "entry":ai.get("entry"),"stop_loss":ai.get("stop_loss"),
                            "take_profit":ai.get("take_profit"),
                            "risk_reward":ai.get("risk_reward"),
                            "reason":ai.get("reason","")})
        except Exception as e:
            results.append({"ticker":ticker,"error":str(e)})
    return jsonify(results)

@app.route("/api/watchlist", methods=["GET","POST","DELETE"])
def api_watchlist():
    if request.method == "GET":
        return jsonify(load_watchlist())
    wl = load_watchlist()
    ticker = request.json.get("ticker","").upper().strip()
    if request.method == "POST":
        if ticker and ticker not in wl:
            wl.append(ticker); save_watchlist(wl)
        return jsonify(wl)
    if request.method == "DELETE":
        if ticker in wl:
            wl.remove(ticker); save_watchlist(wl)
        return jsonify(wl)

@app.route("/api/positions", methods=["GET","POST","DELETE"])
def api_positions():
    if request.method == "GET":
        positions = load_positions()
        for pos in positions:
            try:
                pa = float(yf.Ticker(pos["ticker"]).fast_info["last_price"])
                pos["current"] = pa
                pos["pnl"]     = round((pa-pos["entrada"])*pos["acciones"],2)
                pos["pct"]     = round((pa-pos["entrada"])/pos["entrada"]*100,2)
            except: pos["current"] = pos["entrada"]; pos["pnl"]=0; pos["pct"]=0
        return jsonify(positions)
    if request.method == "POST":
        positions = load_positions()
        positions.append(request.json)
        save_positions(positions)
        return jsonify({"ok":True})
    if request.method == "DELETE":
        ticker = request.json.get("ticker")
        precio_cierre = float(request.json.get("precio_cierre",0))
        positions = load_positions()
        nueva = []
        for p in positions:
            if p["ticker"] == ticker:
                pnl = (precio_cierre - p["entrada"]) * p["acciones"]
                save_trade({"fecha":datetime.now().strftime("%d/%m/%Y"),
                            "ticker":ticker,"señal":"SALIR",
                            "entrada":p["entrada"],"stop_loss":p["stop_loss"],
                            "take_profit":p["take_profit"],"acciones":p["acciones"],
                            "inversion":round(p["entrada"]*p["acciones"],2),
                            "resultado":"GANADO" if pnl>=0 else "PERDIDO",
                            "pnl_usd":round(pnl,2),"notas":f"Web cierre ${precio_cierre}"})
            else: nueva.append(p)
        save_positions(nueva)
        return jsonify({"ok":True})

@app.route("/api/journal", methods=["GET","POST"])
def api_journal():
    init_journal()
    if request.method == "GET":
        try:
            df = pd.read_csv(JOURNAL_FILE)
            df["pnl_usd"] = pd.to_numeric(df["pnl_usd"], errors="coerce").fillna(0)
            trades = df.tail(30).to_dict("records")
            ganados  = len(df[df["resultado"]=="GANADO"])
            perdidos = len(df[df["resultado"]=="PERDIDO"])
            total    = ganados+perdidos
            return jsonify({
                "trades":   trades,
                "stats": {
                    "total":   len(df),
                    "ganados": ganados,
                    "perdidos":perdidos,
                    "wr":      round(ganados/total*100,1) if total>0 else 0,
                    "pnl":     round(df["pnl_usd"].sum(),2),
                }
            })
        except: return jsonify({"trades":[],"stats":{}})
    save_trade(request.json)
    return jsonify({"ok":True})

@app.route("/api/perfil", methods=["GET","POST"])
def api_perfil():
    if request.method == "GET":
        return jsonify({"perfiles":PERFILES,"actual":load_perfil()})
    key = str(request.json.get("key","3"))
    if key in PERFILES:
        with open(PERFIL_FILE,"w") as f: json.dump({"key":key},f)
    return jsonify({"ok":True,"perfil":PERFILES.get(key)})

if __name__ == "__main__":
    port = int(os.environ.get("PORT",5000))
    app.run(host="0.0.0.0", port=port, debug=False)
