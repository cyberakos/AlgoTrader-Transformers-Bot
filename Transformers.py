import os
import time
import math
import requests
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization, MultiHeadAttention, Flatten
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
import csv

# ==============================================================================
# CONFIGURATION & BEÁLLÍTÁSOK (v12.4 - TELJESEN AUDITÁLT PRODUKCIÓS VERZIÓ)
# ==============================================================================

PUSHOVER_USER_KEY = "ura66igt3cfbwudqkt461id4rzu7jn"
PUSHOVER_API_TOKEN = "a4p5a7myrkuyhumk1dg41hicmjr37d"

MT5_SYMBOL = "XAUUSD"
LONG_THRESHOLD = 0.70
SHORT_THRESHOLD = 0.70
MAX_DAILY_LOSS = 400.0
LOOKBACK = 24
HORIZON = 12
RETRAIN_INTERVAL_HOURS = 24
MAX_SPREAD_POINTS = 80

# --- HÍRSZŰRŐ KONSTANSOK ---
FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.xml"
NEWS_BLOCK_MINUTES_BEFORE = 5        # Belépés tiltása: hír előtt 5 perc
NEWS_BLOCK_MINUTES_AFTER  = 5        # Belépés tiltása: hír után 5 perc
NEWS_MONITOR_START_MINUTES = 60      # Futó pozíció monitorozás és HÍR KAPUZÁRÁS: hír előtt 60 perc
NEWS_YOUNG_PROFIT_LOCK_SL_DIST = 1.50   # Fiatal pozíció profit-lock SL távolság ($)
NEWS_FORCE_CLOSE_MINUTES = 15        # Kötelező / szelektív zárás: hír előtt 15 perc
NEWS_OLD_POSITION_HOURS = 5.0        # Öreg/fiatal határvonal: 5 óra

# Globális push és naptár memória regisztrációk a spamelés és kitiltás ellen
utolso_hirsauro_push_ideje = ""
utolso_push_gyertya_ideje = ""
utolso_ai_monitor_push_ideje = datetime.min  

# 🔥 FIX: Globális gyorsítótár változók az XML túlterhelés ellen
news_cache_time = datetime.min
news_cache_result = []
NEWS_CACHE_TTL_MINUTES = 15

print("==================================================================")
print("🤖 FTMO SCALPER BOT v12.4 [TELJESEN AUDITÁLT PRODUKCIÓS VERZIÓ]")
print("==================================================================")

# ------------------------------------------------------------------------------
# CSV LOGGER
# ------------------------------------------------------------------------------
CSV_LOG_FILE = "FTMO_Bot_Aktiv_Log_2026.csv"

def log_to_csv(event_type: str, price: float, long_prob: float, short_prob: float,
               trend: str, spread: float, atr: float, volume: float, balance: float, pnl: float,
               ticket: int = None, lot: float = None, sl: float = None, tp: float = None, comment: str = ""):
    file_exists = os.path.isfile(CSV_LOG_FILE)
    with open(CSV_LOG_FILE, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, delimiter=';')
        if not file_exists:
            writer.writerow([
                "Dátum", "Idő", "Esemény", "Ticket_ID", "Árfolyam",
                "Lot_Méret", "SL_Ár", "TP_Ár",
                "AI_Long_%", "AI_Short_%", "Trend_Irány",
                "Spread_Pont", "ATR_Érték", "Gyertya_Volumen",
                "Egyenleg_$", "Napi_PnL_$", "Megjegyzés"
            ])
        now = datetime.now()
        writer.writerow([
            now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), event_type,
            ticket if ticket else "", round(price, 2) if price else "",
            round(lot, 2) if lot else "", round(sl, 2) if sl else "", round(tp, 2) if tp else "",
            f"{long_prob:.4f}" if long_prob else "", f"{short_prob:.4f}" if short_prob else "",
            trend, round(spread, 1) if spread else "", round(atr, 4) if atr else "",
            int(volume) if volume else "", round(balance, 2) if balance else "",
            round(pnl, 2) if pnl else "", comment
        ])

# ------------------------------------------------------------------------------
# PUSHOVER ÉRTESÍTÉS
# ------------------------------------------------------------------------------
def send_notification(title: str, message: str) -> None:
    if not PUSHOVER_USER_KEY or not PUSHOVER_API_TOKEN:
        return
    try:
        requests.post(
            "https://api.pushover.net/1/messages.json",
            data={"token": PUSHOVER_API_TOKEN, "user": PUSHOVER_USER_KEY,
                  "title": title, "message": message},
            timeout=10,
        )
    except Exception as e:
        print(f"⚠️ Pushover hiba: {e}")

# ------------------------------------------------------------------------------
# SPREAD SZŰRŐ
# ------------------------------------------------------------------------------
def is_spread_too_wide(tick) -> tuple:
    symbol_info = mt5.symbol_info(MT5_SYMBOL)
    if symbol_info is None or tick is None:
        return False, 0.0
    point = symbol_info.point
    current_spread = (tick.ask - tick.bid) / point
    return current_spread > MAX_SPREAD_POINTS, current_spread

# ------------------------------------------------------------------------------
# HIBRID TRENDSZŰRÉS
# ------------------------------------------------------------------------------
def get_hibrid_trend_direction(symbol: str) -> str:
    try:
        rates_m15 = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, 100)
        if rates_m15 is None or len(rates_m15) < 55:
            return "NEUTRAL"
        df_m15 = pd.DataFrame(rates_m15)
        close_m15 = df_m15["close"]
        ema50_m15 = close_m15.ewm(span=50, adjust=False).mean()
        current_price = float(close_m15.iloc[-1])
        if current_price > float(ema50_m15.iloc[-1]):
            return "LONG"
        elif current_price < float(ema50_m15.iloc[-1]):
            return "SHORT"
        else:
            return "NEUTRAL"
    except Exception:
        return "NEUTRAL"

# ------------------------------------------------------------------------------
# ADATLETÖLTÉS
# ------------------------------------------------------------------------------
def prepare_live_data() -> pd.DataFrame:
    NUM_BARS = 3400
    for attempt in range(3):
        rates = mt5.copy_rates_from_pos(MT5_SYMBOL, mt5.TIMEFRAME_M15, 0, NUM_BARS)
        if rates is not None and len(rates) > 0:
            break
        time.sleep(5)
    else:
        raise ValueError("Nem sikerült M15 adatot lekérni az MT5-ből!")

    df = pd.DataFrame(rates)
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    df = df[["open", "high", "low", "close", "volume"]].copy()
    high_low = df["high"] - df["low"]
    high_cp = np.abs(df["high"] - df["close"].shift())
    low_cp = np.abs(df["low"] - df["close"].shift())
    df["ATR"] = pd.concat([high_low, high_cp, low_cp], axis=1).max(axis=1).rolling(14).mean()
    df.dropna(inplace=True)
    return df

# ------------------------------------------------------------------------------
# TRANSFORMER ARCHITEKTÚRA
# ------------------------------------------------------------------------------
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout=0.1):
    x = MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
    x = Dropout(dropout)(x)
    res = x + inputs
    x = LayerNormalization(epsilon=1e-6)(res)
    x_ff = Dense(ff_dim, activation="relu")(x)
    x_ff = Dropout(dropout)(x_ff)
    x_ff = Dense(inputs.shape[-1])(x_ff)
    x = x_ff + x
    return LayerNormalization(epsilon=1e-6)(x)

def train_transformer_model(df: pd.DataFrame):
    print("🧠 [AGY] Transformer tanítása...")
    features = ["open", "high", "low", "close", "volume", "ATR"]
    X_data = df[features].values
    y_data = []
    atr_mult = 2.1
    sl_mult = 1.3

    for i in range(len(df) - HORIZON):
        current_close = df["close"].iloc[i]
        current_atr = df["ATR"].iloc[i]
        tp_target = current_close + (atr_mult * current_atr)
        sl_target = current_close - (sl_mult * current_atr)
        label = 0
        for j in range(1, HORIZON + 1):
            if df["high"].iloc[i + j] >= tp_target:
                label = 1
                break
            if df["low"].iloc[i + j] <= sl_target:
                break
        y_data.append(label)

    X_data = X_data[: len(y_data)]
    y_data = np.array(y_data)
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X_data)

    max_seq_idx = len(y_data) - LOOKBACK
    X_seq, y_seq = [], []
    for i in range(max_seq_idx):
        X_seq.append(X_scaled[i: i + LOOKBACK])
        y_seq.append(y_data[i + LOOKBACK - 1])
    X_seq = np.array(X_seq)
    y_seq = np.array(y_seq)

    inputs = Input(shape=(LOOKBACK, X_seq.shape[2]))
    x = transformer_encoder(inputs, head_size=64, num_heads=4, ff_dim=64, dropout=0.1)
    x = transformer_encoder(x, head_size=32, num_heads=2, ff_dim=32, dropout=0.1)
    x = Flatten()(x)
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.1)(x)
    outputs = Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    early_stop = EarlyStopping(monitor="loss", patience=3, restore_best_weights=True)
    model.fit(X_seq, y_seq, epochs=25, batch_size=64, callbacks=[early_stop], verbose=0)
    print("✅ Transformer modell sikeresen betanult!")
    return model, scaler

# ------------------------------------------------------------------------------
# FTMO NAPI LIMIT + BULLDÓZER
# ------------------------------------------------------------------------------
def check_ftmo_limits() -> tuple:
    account = mt5.account_info()
    tick = mt5.symbol_info_tick(MT5_SYMBOL)
    if account is None or tick is None:
        return "ERROR", 0.0

    server_now = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
    start_of_server_day = server_now.replace(hour=0, minute=0, second=0, microsecond=0)
    history_deals = mt5.history_deals_get(start_of_server_day, server_now)

    daily_pnl = 0.0
    if history_deals:
        for deal in history_deals:
            if deal.entry in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_INOUT):
                daily_pnl += deal.profit + deal.commission + deal.swap

    floating_pnl = account.equity - account.balance
    total_daily_pnl = daily_pnl + floating_pnl

    if total_daily_pnl <= -MAX_DAILY_LOSS:
        positions = mt5.positions_get(symbol=MT5_SYMBOL)
        if positions:
            for pos in positions:
                if pos.magic == 123456:
                    closed_successfully = False
                    retry_count = 0
                    while not closed_successfully and retry_count < 10:
                        fresh_tick = mt5.symbol_info_tick(MT5_SYMBOL)
                        close_price = fresh_tick.bid if pos.type == mt5.ORDER_TYPE_BUY else fresh_tick.ask
                        close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
                        close_req = {
                            "action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol,
                            "volume": pos.volume, "type": close_type, "position": pos.ticket,
                            "price": close_price, "deviation": 20, "magic": 123456,
                            "comment": "EMERGENCY LIMIT CLOSE",
                        }
                        result = mt5.order_send(close_req)
                        if result.retcode == mt5.TRADE_RETCODE_DONE:
                            closed_successfully = True
                        else:
                            retry_count += 1
                            time.sleep(1)
                    if not closed_successfully:
                        send_notification(
                            "🚨 KRITIKUS: Vészfék sikertelen!",
                            f"A #{pos.ticket} pozíció zárása 10 próbálkozás után is meghiúsult!\nAzonnal avatkozz be manuálisan!"
                        )
        return "LIMIT_REACHED", total_daily_pnl
    return "SAFE", total_daily_pnl

# ------------------------------------------------------------------------------
# HÉTKÖZNAPI NAPVÉGI VÉDELEM (Hétfőtől Csütörtökig 23:30-kor HARD CLOSE)
# ------------------------------------------------------------------------------
def check_daily_close(jelenlegi_robot_poziciok_szama: int) -> str:
    tick = mt5.symbol_info_tick(MT5_SYMBOL)
    if tick is None: return "NORMAL"
    
    broker_dt = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
    if broker_dt.weekday() > 3: return "NORMAL" 

    current_minutes = broker_dt.hour * 60 + broker_dt.minute
    
    block_entry_start = 1350  # 22:30
    hard_close_start  = 1410  # 23:30

    positions = mt5.positions_get(symbol=MT5_SYMBOL)
    robot_positions = [p for p in positions if p.magic == 123456] if positions else []

    if current_minutes >= hard_close_start:
        if robot_positions:
            for pos in robot_positions:
                close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
                close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
                close_req = {
                    "action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol, "volume": pos.volume,
                    "type": close_type, "position": pos.ticket, "price": close_price,
                    "deviation": 30, "magic": 123456, "comment": "DAILY HARD CLOSE",
                }
                mt5.order_send(close_req)
                send_notification(
                    "🚨 DAILY HARD CLOSE", 
                    f"Elérve a 23:30! Rollover védelem miatt elvágva: #{pos.ticket}"
                )
        return "DAILY_HARD_CLOSE"
        
    elif current_minutes >= block_entry_start:
        if jelenlegi_robot_poziciok_szama == 0:
            return "DAILY_BLOCK_ENTRY"
        
    return "NORMAL"

# ------------------------------------------------------------------------------
# PÉNTEK ESTI ZÁRÁS VÉDELEM
# ------------------------------------------------------------------------------
def check_friday_close(jelenlegi_robot_poziciok_szama: int) -> str:
    tick = mt5.symbol_info_tick(MT5_SYMBOL)
    if tick is None: return "NORMAL"
        
    broker_dt = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
    if broker_dt.weekday() != 4: return "NORMAL"

    current_minutes = broker_dt.hour * 60 + broker_dt.minute
    
    soft_close_start = 1365  # 22:45
    hard_close_start = 1410  # 23:30

    positions = mt5.positions_get(symbol=MT5_SYMBOL)
    robot_positions = [p for p in positions if p.magic == 123456] if positions else []

    if current_minutes >= hard_close_start:
        if robot_positions:
            for pos in robot_positions:
                close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
                close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
                close_req = {
                    "action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol, "volume": pos.volume,
                    "type": close_type, "position": pos.ticket, "price": close_price,
                    "deviation": 30, "magic": 123456, "comment": "FRIDAY HARD CLOSE",
                }
                mt5.order_send(close_req)
                send_notification(
                    "🚨 HÉTVÉGI HARD CLOSE", 
                    f"A bróker terminál elérte a 23:30-at! Pozíció lezárva: #{pos.ticket}"
                )
        return "HARD_CLOSE"
        
    elif current_minutes >= soft_close_start:
        if robot_positions:
            for pos in robot_positions:
                if (pos.profit + pos.swap) >= 0:
                    close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
                    close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
                    close_req = {
                        "action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol, "volume": pos.volume,
                        "type": close_type, "position": pos.ticket, "price": close_price,
                        "deviation": 20, "magic": 123456, "comment": "FRIDAY SOFT CLOSE",
                    }
                    mt5.order_send(close_req)
                    send_notification("✅ Pénteki Soft Zárás", f"A #{pos.ticket} profitos pozíció kimentve.")
        
        if jelenlegi_robot_poziciok_szama == 0:
            return "SOFT_CLOSE"
        
    return "NORMAL"

# ------------------------------------------------------------------------------
# POZÍCIÓ NYITÁS
# ------------------------------------------------------------------------------
def open_position(order_type, price: float, atr: float, lot_size: float,
                  sl_mult: float = 1.3, tp_mult: float = 2.1,
                  long_prob: float = 0.0, short_prob: float = 0.0,
                  trend: str = "N/A") -> tuple:
    sl_distance = atr * sl_mult
    tp_distance = atr * tp_mult

    if order_type == mt5.ORDER_TYPE_BUY:
        sl, tp, label = price - sl_distance, price + tp_distance, "BUY (LONG)"
    else:
        sl, tp, label = price + sl_distance, price - tp_distance, "SELL (SHORT)"

    sl = round(sl, 2)
    tp = round(tp, 2)

    symbol_info = mt5.symbol_info(MT5_SYMBOL)
    filling_type = mt5.ORDER_FILLING_IOC
    if symbol_info and symbol_info.filling_mode == 1:
        filling_type = mt5.ORDER_FILLING_FOK

    request = {
        "action": mt5.TRADE_ACTION_DEAL, "symbol": MT5_SYMBOL, "volume": lot_size,
        "type": order_type, "price": price, "sl": sl, "tp": tp,
        "deviation": 10, "magic": 123456, "comment": "TRANSFORMER v12.4",
        "type_time": mt5.ORDER_TIME_GTC, "type_filling": filling_type,
    }
    try:
        result = mt5.order_send(request)
    except Exception as e:
        print(f"❌ [NYITÁS] MT5 kivétel: {e}")
        send_notification("❌ Kritikus nyitási hiba!", f"MT5 kivétel: {e}")
        return False, 0.0, 0.0

    if result.retcode == mt5.TRADE_RETCODE_DONE:
        send_notification(
            "🎯 TRANSFORMER NYITÁS",
            f"Irány: {label}\nÁrfolyam: {price:.2f}\nSL: {sl:.2f} | TP: {tp:.2f} | Lot: {lot_size}\n"
            f"━━━━━━━━━━━━━━━\n🟢 AI Long esély:  {long_prob * 100:.1f}%\n🔴 AI Short esély: {short_prob * 100:.1f}%\n📐 Trend iránya:   {trend}"
        )
        return True, sl, tp
    else:
        send_notification(
            "❌ Sikertelen nyitás!",
            f"Bróker visszautasítás: {result.comment}\nIrány: {label} | Ár: {price:.2f}"
        )
        print(f"❌ [NYITÁS HIBA] Bróker üzenet: {result.comment}")
        return False, 0.0, 0.0


# ==============================================================================
# ████████████████████████████████████████████████████████████████████████████
# HÍRSZŰRŐ MODUL (v12.4) — INTELLIGENS XML CACHE INTEGRÁCIÓVAL
# ████████████████████████████████████████████████████████████████████████████
# ==============================================================================

def get_broker_utc_offset_hours() -> int:
    try:
        tick = mt5.symbol_info_tick(MT5_SYMBOL)
        if tick is None: return 3  
        global_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        broker_now = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)  
        offset = round((broker_now - global_utc).total_seconds() / 3600.0)
        return offset
    except Exception as e:
        print(f"⚠️ [HÍRSZŰRŐ] UTC offset hiba: {e}")
        return 3

# 🔥 ÁLLÍTSD ÁT EZT A KONSTANST A KÓDOD ELEJÉN (CONFIG RÉSZ):
NEWS_CACHE_TTL_MINUTES = 60  # 15 helyett 60 perc, hogy ne kapj 429-es tiltást

def fetch_high_impact_usd_news() -> list:
    """
    🔥 OPTIMALIZÁLT HÍRSZŰRŐ: 60 perces gyorsítótárral (Cache) a kitiltás ellen.
    """
    global news_cache_time, news_cache_result
    
    # Ha a gyorsítótár még érvényes (60 percen belül), memóriából dolgozunk
    if datetime.now() - news_cache_time < timedelta(minutes=NEWS_CACHE_TTL_MINUTES) and news_cache_result:
        return news_cache_result
        
    try:
        print(f"🌐 [XML] Új gazdasági naptár letöltése... (Cache lejárt, frissítés {NEWS_CACHE_TTL_MINUTES} percenként)")
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        
        # A 5 másodperces timeout szigorú és biztonságos
        response = requests.get(FF_CALENDAR_URL, headers=headers, timeout=5)
        response.raise_for_status()
        
        root = ET.fromstring(response.content)
        news_times = []
        for event in root.findall("event"):
            currency = event.findtext("country", "").strip().upper()
            impact   = event.findtext("impact",  "").strip().lower()
            date_str = event.findtext("date",    "").strip()
            time_str = event.findtext("time",    "").strip()

            if currency != "USD" or impact != "high" or not date_str or not time_str:
                continue
            try:
                dt_str = f"{date_str} {time_str}"
                dt_utc = datetime.strptime(dt_str, "%m-%d-%Y %I:%M%p")
                news_times.append(dt_utc)
            except ValueError:
                continue
                
        news_cache_result = news_times
        news_cache_time = datetime.now()
        print(f"✅ [XML] Gazdasági naptár sikeresen frissítve! Következő frissítés: {datetime.now() + timedelta(minutes=NEWS_CACHE_TTL_MINUTES)}")
        return news_times
        
    except Exception as e:
        print(f"⚠️ [HÍRSZŰRŐ] Naptár letöltési hiba: {e}")
        # Biztonsági mentés: ha van régi adat, azzal megyünk tovább, nehogy a hiba miatt megálljon a bot
        if news_cache_result:
            print("🛡️ [HÍRSZŰRŐ] Hiba történt, de a biztonsági cache-ből dolgozunk tovább.")
            return news_cache_result
        
        return []

def get_next_high_impact_news_broker_time() -> tuple:
    try:
        tick = mt5.symbol_info_tick(MT5_SYMBOL)
        if tick is None: return None, None
        broker_now = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
        news_utc_list = fetch_high_impact_usd_news()
        if not news_utc_list: return None, None
        offset_hours = get_broker_utc_offset_hours()
        upcoming_news_broker_times = []
        for n_utc in news_utc_list:
            n_broker = n_utc + timedelta(hours=offset_hours)
            if n_broker >= broker_now - timedelta(minutes=NEWS_BLOCK_MINUTES_AFTER):
                upcoming_news_broker_times.append(n_broker)
        if not upcoming_news_broker_times: return None, None
        upcoming_news_broker_times.sort()
        next_news_broker = upcoming_news_broker_times[0]
        minutes_to_news = (next_news_broker - broker_now).total_seconds() / 60.0
        return next_news_broker, minutes_to_news
    except Exception as e:
        print(f"⚠️ [HÍRSZŰRŐ] get_next_high_impact_news_broker_time hiba: {e}")
        return None, None

def is_news_entry_blocked() -> tuple:
    global utolso_hirsauro_push_ideje
    tick = mt5.symbol_info_tick(MT5_SYMBOL)
    if tick is None: return True, "⚠️ [MT5] Nincs tick adat!"
        
    t = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
    current_candle_str = t.replace(minute=(t.minute // 15) * 15, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M")

    news_broker_dt, minutes_to_news = get_next_high_impact_news_broker_time()

    if news_broker_dt is None or minutes_to_news is None:
        reason = "⚠️ [KRITIKUS] Forex Factory XML naptár nem elérhető! Új pozíciók biztonsági okokból blokkolva!"
        print(reason)
        if utolso_hirsauro_push_ideje != current_candle_str:
            send_notification("🚨 HÍRSZŰRŐ MEGHIBÁSODÁS", reason)
            utolso_hirsauro_push_ideje = current_candle_str
        return True, reason

    is_before_news = (0.0 <= minutes_to_news <= NEWS_MONITOR_START_MINUTES)
    is_after_news  = (-NEWS_BLOCK_MINUTES_AFTER <= minutes_to_news < 0.0)

    if is_before_news or is_after_news:
        news_str = news_broker_dt.strftime("%H:%M")
        if is_before_news:
            reason = f"Piros USD hír jön ({news_str}) | Hátralévő: {minutes_to_news:.1f} perc. (60 perces tiltósáv aktív!)"
        else:
            reason = f"Piros USD hír zajlik/zajlott ({news_str}) | Eltelt: {abs(minutes_to_news):.1f} perc. (Hír utáni 5 perces tiltósáv!)"
            
        print(f"🛑 [HÍRSZŰRŐ] {reason}")
        if utolso_hirsauro_push_ideje != current_candle_str:
            send_notification("🛑 Hírszűrő – Belépés Tiltva", f"{reason}\n━━━━━━━━━━━━━━━\nXAUUSD aktuális ár: {tick.bid:.2f}")
            utolso_hirsauro_push_ideje = current_candle_str
        return True, reason

    return False, ""


# ==============================================================================
# HÍRSZŰRŐ: FUTÓ POZÍCIÓ MENEDZSELÉS
# ==============================================================================
class NewsPositionManager:
    def __init__(self):
        self._state: dict = {}
    def has(self, ticket: int, action: str) -> bool:
        return action in self._state.get(ticket, set())
    def mark(self, ticket: int, action: str) -> None:
        if ticket not in self._state:
            self._state[ticket] = set()
        self._state[ticket].add(action)
    def clear(self, ticket: int) -> None:
        self._state.pop(ticket, None)

_news_pos_mgr = NewsPositionManager()

def manage_open_position_near_news(pos, tick, account_info, current_spread: float, daily_pnl: float) -> None:
    news_dt, minutes_to_news = get_next_high_impact_news_broker_time()

    if news_dt is None or minutes_to_news is None or minutes_to_news > NEWS_MONITOR_START_MINUTES or minutes_to_news < -NEWS_BLOCK_MINUTES_AFTER:
        return

    ticket = pos.ticket
    floating_pnl = pos.profit + pos.swap
    pos_age_hours = (tick.time - pos.time) / 3600.0
    is_young = pos_age_hours < NEWS_OLD_POSITION_HOURS
    age_label = f"{'FIATAL' if is_young else 'ÖREG'} ({pos_age_hours:.1f}h)"

    def modify_sl(new_sl: float, reason: str) -> bool:
        new_sl = round(new_sl, 2)
        if pos.sl == new_sl: return True
        req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": MT5_SYMBOL, "position": ticket, "sl": new_sl, "tp": pos.tp}
        result = mt5.order_send(req)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"✅ [HÍRSZŰRŐ] SL módosítva: {pos.sl:.2f} → {new_sl:.2f} ({reason})")
            send_notification(f"🛡️ Hírszűrő SL mód [{age_label}]", f"#{ticket} | Ok: {reason}\nPnL: ${floating_pnl:.2f}")
            log_to_csv(f"NEWS_SL_MOD_{reason.replace(' ', '_').upper()}", tick.bid, 0.0, 0.0, "N/A", current_spread, 0.0, 0.0, account_info.balance, daily_pnl, ticket, pos.volume, new_sl, pos.tp)
            return True
        return False

    def market_close(reason: str) -> bool:
        close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
        close_type  = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": MT5_SYMBOL, "volume": pos.volume, "type": close_type, "position": ticket, "price": close_price, "deviation": 20, "magic": 123456, "comment": f"NEWS CLOSE: {reason}"}
        result = mt5.order_send(req)
        if result.retcode == mt5.TRADE_RETCODE_DONE:
            print(f"🔴 [HÍRSZŰRŐ] Piaci zárás sikeres: {reason}")
            send_notification(f"🔴 Hírszűrő Zárás [{age_label}]", f"#{ticket} | Ok: {reason}\nPnL: ${floating_pnl:.2f}")
            log_to_csv("NEWS_MARKET_CLOSE", close_price, 0.0, 0.0, "N/A", current_spread, 0.0, 0.0, account_info.balance, daily_pnl, ticket, pos.volume, pos.sl, pos.tp, f"Hírszűrő zárás | {reason}")
            _news_pos_mgr.mark(ticket, "force_close_executed")
            return True
        return False

    if _news_pos_mgr.has(ticket, "force_close_executed"):
        return

    if is_young:
        if minutes_to_news <= NEWS_FORCE_CLOSE_MINUTES:
            market_close("FIATAL_SATUFEK_-15min")
            return
        if minutes_to_news <= NEWS_MONITOR_START_MINUTES:
            if floating_pnl > 0 and not _news_pos_mgr.has(ticket, "profit_lock_set"):
                profit_lock_sl = round(tick.bid - NEWS_YOUNG_PROFIT_LOCK_SL_DIST, 2) if pos.type == mt5.ORDER_TYPE_BUY else round(tick.ask + NEWS_YOUNG_PROFIT_LOCK_SL_DIST, 2)
                if modify_sl(profit_lock_sl, "FIATAL_PROFIT_LOCK_-60min"):
                    _news_pos_mgr.mark(ticket, "profit_lock_set")
        if not _news_pos_mgr.has(ticket, "be_set") and not _news_pos_mgr.has(ticket, "profit_lock_set") and floating_pnl >= 0.0:
            if modify_sl(pos.price_open, "FIATAL_BREAK_EVEN"):
                _news_pos_mgr.mark(ticket, "be_set")
    else:
        if minutes_to_news <= NEWS_FORCE_CLOSE_MINUTES:
            if _news_pos_mgr.has(ticket, "be_set"):
                print(f"✅ [HÍRSZŰRŐ – ÖREG] BE aktív → Átengedve a híren! #{ticket}")
                _news_pos_mgr.mark(ticket, "force_close_executed")
            else:
                market_close("ÖREG_VEDTELEN_VESZTESEG_-15min")
            return
        if minutes_to_news <= NEWS_MONITOR_START_MINUTES and floating_pnl >= 0.0 and not _news_pos_mgr.has(ticket, "be_set"):
            if modify_sl(pos.price_open, "ÖREG_BREAK_EVEN_-60min"):
                _news_pos_mgr.mark(ticket, "be_set")

# ==============================================================================
# FŐ BOT CIKLUS (v12.4)
# ==============================================================================
def main_bot_loop() -> None:
    global utolso_push_gyertya_ideje, utolso_hirsauro_push_ideje, utolso_ai_monitor_push_ideje
    
    # 1. TANÍTÁS (Indításkor)
    print("🧠 [AGY] Modell betanítása indult...")
    try:
        df_init = prepare_live_data()
        model, scaler = train_transformer_model(df_init)
        last_retrain = datetime.now()
        print("✅ [AGY] Modell betanult!")
    except Exception as e:
        print(f"❌ Kritikus hiba a betanításkor: {e}")
        return

    # 2. VÁLTOZÓK INITIALIZÁLÁSA
    limites_ertesites_elküldve = False
    utolso_kötés_gyertya_ideje = ""
    utolso_cmd_kiiras_ideje = datetime.min
    eredeti_sl_memoria = {}
    eredeti_lot_memoria = {}
    piheno_vege_idopont = None
    piheno_ok = ""
    aktív_trade_ticket_memoria = None
    utolso_risklock_log_ideje = datetime.min

    while True:
        try:
            valos_ido = datetime.now()
            if valos_ido.weekday() in [5, 6]:
                time.sleep(3600)
                continue

            limit_status, daily_pnl = check_ftmo_limits()
            if limit_status in ["ERROR", "LIMIT_REACHED"]:
                if limit_status == "LIMIT_REACHED" and not limites_ertesites_elküldve:
                    send_notification("🚨 FTMO LIMIT TÚLLÉPVE", f"Vészfék leállás! Napi PnL: ${daily_pnl:.2f}")
                    limites_ertesites_elküldve = True
                time.sleep(60)
                continue
            limites_ertesites_elküldve = False

            account_info = mt5.account_info()
            tick = mt5.symbol_info_tick(MT5_SYMBOL)
            if tick is None or account_info is None:
                time.sleep(5)
                continue

            positions = mt5.positions_get(symbol=MT5_SYMBOL)
            robot_positions = [p for p in positions if p.magic == 123456] if positions else []
            jelenlegi_robot_poziciok_szama = len(robot_positions)
            broker_dt = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
            aktualis_kiiras_ido = broker_dt.strftime('%H:%M') # Csak óra és perc
            
            if 'utolso_kiirt_ido' not in locals(): utolso_kiirt_ido = ""
            if 'utolso_kiirt_pos' not in locals(): utolso_kiirt_pos = -1
            
            # Akkor ír, ha percet váltottunk VAGY változott a pozíciók száma
            if aktualis_kiiras_ido != utolso_kiirt_ido or jelenlegi_robot_poziciok_szama != utolso_kiirt_pos:
                print(f"🕒 Szerveridő: {broker_dt.strftime('%H:%M:%S')} | Pozíciók száma: {jelenlegi_robot_poziciok_szama}")
                utolso_kiirt_ido = aktualis_kiiras_ido
                utolso_kiirt_pos = jelenlegi_robot_poziciok_szama
            # --- 1. VÉDELEM: HÉTKÖZNAPI NAPVÉGI ZÁRÁS (Terminál 23:30 Hard Close) ---
            daily_close_status = check_daily_close(jelenlegi_robot_poziciok_szama)
            if daily_close_status != "NORMAL":
                print(f"🛑 [NAPVÉGI VÉDELEM] Mód: {daily_close_status}. Új pozíció éjfélig tiltva.")
                time.sleep(15)
                continue

            # --- 2. VÉDELEM: PÉNTEK ESTI HÉTVÉGI ZÁRÁS ELLENŐRZÉSE ---
            friday_status = check_friday_close(jelenlegi_robot_poziciok_szama)
            if friday_status != "NORMAL":
                print(f"🛑 [PÉNTEK VÉDELEM] Mód: {friday_status}. Új pozíció tiltva hétfőig.")
                time.sleep(15)
                continue

            spread_too_wide, current_spread = is_spread_too_wide(tick)
            t = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
            current_candle_time = t.replace(minute=(t.minute // 15) * 15, second=0, microsecond=0)
            current_candle_str = current_candle_time.strftime("%Y-%m-%d %H:%M")

            if datetime.now() - last_retrain >= timedelta(hours=RETRAIN_INTERVAL_HOURS):
                if jelenlegi_robot_poziciok_szama == 0:
                    try:
                        df_retrain = prepare_live_data()
                        model, scaler = train_transformer_model(df_retrain)
                        last_retrain = datetime.now()
                        send_notification("🔄 Újratanítás kész", "A Transformer frissítette az agyát.")
                    except Exception as e:
                        print(f"⚠️ [ÚJRATANÍTÁS] Hiba: {e}")

            if jelenlegi_robot_poziciok_szama > 0:
                if aktív_trade_ticket_memoria is None:
                    aktív_trade_ticket_memoria = robot_positions[0].ticket

            elif jelenlegi_robot_poziciok_szama == 0 and aktív_trade_ticket_memoria is not None:
                lezart_ticket = aktív_trade_ticket_memoria
                time.sleep(1.5)
                realizalt_pnl = 0.0
                zaras_oka = "ISMERETLEN"
                server_time_now = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
                history_deals = mt5.history_deals_get(server_time_now - timedelta(minutes=30), server_time_now)
                if history_deals:
                    robot_deals = [d for d in history_deals if d.magic == 123456 and (d.ticket == lezart_ticket or d.position_id == lezart_ticket)]
                    if robot_deals:
                        realizalt_pnl = robot_deals[-1].profit + robot_deals[-1].commission + robot_deals[-1].swap
                        comment_lower = robot_deals[-1].comment.lower() if robot_deals[-1].comment else ""
                        zaras_oka = "TP" if "tp" in comment_lower else "SL" if "sl" in comment_lower else "NEWS_CLOSE" if "news" in comment_lower else "TP_VAGY_PROFIT" if realizalt_pnl > 0.0 else "SL_VAGY_VESZTES"

                log_to_csv("TRADE_CLOSE_PROFIT" if realizalt_pnl > 0.0 else "TRADE_CLOSE_LOSS", tick.bid, 0.0, 0.0, "N/A", current_spread, 0.0, 0.0, account_info.balance, realizalt_pnl, lezart_ticket, eredeti_lot_memoria.get(lezart_ticket, 0.06), comment=f"Zárás oka: {zaras_oka}")
                
                if zaras_oka != "NEWS_CLOSE":
                    piheno_vege_idopont = datetime.utcnow() + timedelta(hours=1)
                    piheno_ok = "TP" if realizalt_pnl > 0.0 else "SL"
                    kezdodes_str = datetime.now().strftime('%H:%M:%S')
                    vege_str = (datetime.now() + timedelta(hours=1)).strftime('%H:%M:%S')
                    
                    send_notification(
                        f"⏸️ Cooldown elindult — {piheno_ok}", 
                        f"Pozíció lezárult (Ok: {zaras_oka}) | PnL: ${realizalt_pnl:.2f}\n━━━━━━━━━━━━━━━\n🎬 Kezdete: {kezdodes_str}\n🏁 Vége: {vege_str}"
                    )

                _news_pos_mgr.clear(lezart_ticket)
                aktív_trade_ticket_memoria = None
                eredeti_lot_memoria.pop(lezart_ticket, None)

            if piheno_vege_idopont is not None:
                if datetime.utcnow() < piheno_vege_idopont:
                    time.sleep(15)
                    continue
                else:
                    piheno_vege_idopont = None

            # ==========================================================================
            # 1. HELYZET: NINCS POZÍCIÓ → JEL KERESÉS + NYITÁS COOLDOWN
            # ==========================================================================
            if jelenlegi_robot_poziciok_szama == 0:
                uj_nyitas_engedelyezve = True
                if utolso_kötés_gyertya_ideje == current_candle_str:
                    uj_nyitas_engedelyezve = False

                entry_blocked, block_reason = is_news_entry_blocked()
                if entry_blocked:
                    time.sleep(15)
                    continue

                df_live = prepare_live_data()
                features = ["open", "high", "low", "close", "volume", "ATR"]

                if len(df_live) >= LOOKBACK:
                    last_scaled = scaler.transform(df_live[features].values[-LOOKBACK:])
                    prediction = model.predict(np.array([last_scaled]), verbose=0)[0][0]
                    long_probability = float(prediction)
                    short_probability = 1.0 - long_probability
                    trend_direction = get_hibrid_trend_direction(MT5_SYMBOL)

                    if datetime.now() - utolso_ai_monitor_push_ideje >= timedelta(hours=1):
                        send_notification(
                            f"📊 AI Órás Jelentés — {datetime.now().strftime('%H:%M')}", 
                            f"🟢 LONG esély: {long_probability*100:.1f}%\n🔴 SHORT esély: {short_probability*100:.1f}%\n📐 Trendirány: {trend_direction}\n💰 XAUUSD ár: {tick.bid:.2f}"
                        )
                        utolso_ai_monitor_push_ideje = datetime.now()

                    if datetime.now() - utolso_cmd_kiiras_ideje >= timedelta(minutes=5):
                        print(f"🔍 [CMD] {current_candle_str} | L: {long_probability*100:.1f}% | S: {short_probability*100:.1f}% | Trend: {trend_direction}")
                        utolso_cmd_kiiras_ideje = datetime.now()

                    if not spread_too_wide:
                        fix_teszt_lot = 0.06

                        if long_probability >= LONG_THRESHOLD and trend_direction == "LONG" and uj_nyitas_engedelyezve:
                            print(f"\n🚀 [LONG JEL] AI Nyitás...")
                            nyitas_sikeres, nyitasi_sl, nyitasi_tp = open_position(mt5.ORDER_TYPE_BUY, tick.ask, df_live["ATR"].iloc[-1], fix_teszt_lot, long_prob=long_probability, short_prob=short_probability, trend=trend_direction)
                            if nyitas_sikeres:
                                time.sleep(0.5)
                                fresh_p = mt5.positions_get(symbol=MT5_SYMBOL)
                                fresh_r = [p for p in fresh_p if p.magic == 123456] if fresh_p else []
                                if fresh_r: eredeti_lot_memoria[fresh_r[0].ticket] = fix_teszt_lot
                                utolso_kötés_gyertya_ideje = current_candle_str

                        elif short_probability >= SHORT_THRESHOLD and trend_direction == "SHORT" and uj_nyitas_engedelyezve:
                            print(f"\n🚀 [SHORT JEL] AI Nyitás...")
                            nyitas_sikeres, nyitasi_sl, nyitasi_tp = open_position(mt5.ORDER_TYPE_SELL, tick.bid, df_live["ATR"].iloc[-1], fix_teszt_lot, long_prob=long_probability, short_prob=short_probability, trend=trend_direction)
                            if nyitas_sikeres:
                                time.sleep(0.5)
                                fresh_p = mt5.positions_get(symbol=MT5_SYMBOL)
                                fresh_r = [p for p in fresh_p if p.magic == 123456] if fresh_p else []
                                if fresh_r: eredeti_lot_memoria[fresh_r[0].ticket] = fix_teszt_lot
                                utolso_kötés_gyertya_ideje = current_candle_str
                                
                        elif (long_probability >= LONG_THRESHOLD or short_probability >= SHORT_THRESHOLD) and not uj_nyitas_engedelyezve:
                            print(f"⏸️ [GYERTYA COOLDOWN] Már volt kötés ebben a gyertyában. Blokkolva.")

                time.sleep(15)

            # ==========================================================================
            # 2. HELYZET: VAN POZÍCIÓ → HÍRSZŰRŐ + 50% RISK LOCK
            # ==========================================================================
            else:
                pos = robot_positions[0]
                try:
                    manage_open_position_near_news(pos, tick, account_info, current_spread, daily_pnl)
                except Exception as e:
                    print(f"⚠️ [HÍRSZŰRŐ MANAGER] Hiba: {e}")

                if pos.ticket not in eredeti_sl_memoria and pos.sl > 0:
                    eredeti_sl_memoria[pos.ticket] = pos.sl

                if pos.ticket in eredeti_sl_memoria:
                    rogzitett_eredeti_sl = eredeti_sl_memoria[pos.ticket]
                    eredeti_kockazat = abs(pos.price_open - rogzitett_eredeti_sl)

                    aktualis_elmozdulas = abs(tick.bid - pos.price_open) if pos.type == mt5.ORDER_TYPE_BUY else abs(pos.price_open - tick.ask)
                    hatralevo_tavolsag = eredeti_kockazat - aktualis_elmozdulas
                    
                    if pos.type == mt5.ORDER_TYPE_BUY:
                        rrr_celara = pos.price_open + eredeti_kockazat
                        uj_sl = round(pos.price_open - (eredeti_kockazat * 0.5), 2)
                        celara_elert = tick.bid >= rrr_celara
                        vedohalo_mar_aktiv = pos.sl >= uj_sl
                    else:
                        rrr_celara = pos.price_open - eredeti_kockazat
                        uj_sl = round(pos.price_open + (eredeti_kockazat * 0.5), 2)
                        celara_elert = tick.ask <= rrr_celara
                        vedohalo_mar_aktiv = pos.sl <= uj_sl

                    if celara_elert and not vedohalo_mar_aktiv:
                        req = {"action": mt5.TRADE_ACTION_SLTP, "symbol": MT5_SYMBOL, "position": pos.ticket, "sl": uj_sl, "tp": pos.tp}
                        res = mt5.order_send(req)
                        if res.retcode == mt5.TRADE_RETCODE_DONE:
                            send_notification("✅ 50% Risk Lock Aktiválva!", f"#{pos.ticket} SL biztosítva 50%-os kockázaton.")
                            log_to_csv("50%_RISK_LOCKED", tick.bid, 0.0, 0.0, "N/A", current_spread, 0.0, 0.0, account_info.balance, daily_pnl, pos.ticket, pos.volume, uj_sl, pos.tp)

                time.sleep(3)

        except Exception as e:
            print(f"⚠️ [HIBA] Fő ciklusban: {e}")
            time.sleep(5)

if __name__ == "__main__":
    if not mt5.initialize(): 
        print("❌ [MT5] Inicializációs hiba!")
        exit()
    mt5.symbol_select(MT5_SYMBOL, True)
    
    # 🔥 INDÍTÁSI ÜZENET VISSZALAPATOLVA A V12.4 STRUKTÚRA JELLEMZŐIVEL:
    send_notification(
        "🤖 v12.4 Bot Elindítva",
        "Transformer + Tűpontos Hírszűrő (v12.4)\n"
        "✅ XML Cache Védelem (Kitiltás elleni 15p TTL)\n"
        "✅ Hétköznapi Napvégi Hard Close (Terminál 23:30)\n"
        "✅ 22:30 és 23:30 között csak pozícióvédelem fut\n"
        "✅ Péntek esti hétvégi kényszerzárás\n"
        "✅ Spam-szűrt órás AI jelentés és fix Cooldown Push"
    )
    main_bot_loop()
