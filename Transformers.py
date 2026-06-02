import os
import time
import math
import requests
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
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
# CONFIGURATION & BEÁLLÍTÁSOK (v11.3 - ATOMBIZTOS COOLDOWN + PUSH MONITOR)
# ==============================================================================

PUSHOVER_USER_KEY = "ura66igt3cfbwudqkt461id4rzu7jn"
PUSHOVER_API_TOKEN = "a4p5a7myrkuyhumk1dg41hicmjr37d"

MT5_SYMBOL = "XAUUSD"
LONG_THRESHOLD = 0.75    # A Colab teszten bizonyított szigorú 75%-os küszöb
SHORT_THRESHOLD = 0.75   # A Colab teszten bizonyított szigorú 75%-os küszöb
MAX_DAILY_LOSS = 400.0    # Napi szoftveres limit ($)
LOOKBACK = 24             # 6 órányi múlt elemzése (24 * 15 perc)
HORIZON = 12              # 3 órányi jövőbe tekintés (a TP/SL esélyekhez)

# Időzítések és szűrők
RETRAIN_INTERVAL_HOURS = 24
MAX_SPREAD_POINTS = 80    # Prop cég-barát spread limit

print("==================================================================")
print("🤖 FTMO SCALPER BOT v11.3 [🔥 FULL PROTECTED TRANSFORMER ARCH]")
print("==================================================================")

# ------------------------------------------------------------------------------
# ADATBÁZIS ÉPÍTŐ (CSV LOGGER v2.0)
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
            data={"token": PUSHOVER_API_TOKEN, "user": PUSHOVER_USER_KEY, "title": title, "message": message},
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
# HIBRID TRENDSZŰRÉS (M15 EMA50)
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
    except Exception as e:
        return "NEUTRAL"

# ------------------------------------------------------------------------------
# ADATLETÖLTÉS — MT5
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
# PRODUCTION TRANSFORMER ENCODER ARCHITEKTÚRA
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
    print("🧠 [AGY] Szuperintelligens Self-Attention Transformer tanítása...")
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
        X_seq.append(X_scaled[i : i + LOOKBACK])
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
# FTMO NAPI LIMIT ELLENŐRZÉS ÉS "BULLDÓZER" MECHANIZMUS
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
                            "action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol, "volume": pos.volume,
                            "type": close_type, "position": pos.ticket, "price": close_price,
                            "deviation": 20, "magic": 123456, "comment": "EMERGENCY LIMIT CLOSE",
                        }
                        result = mt5.order_send(close_req)
                        if result.retcode == mt5.TRADE_RETCODE_DONE:
                            closed_successfully = True
                        else:
                            retry_count += 1
                            time.sleep(1)
        return "LIMIT_REACHED", total_daily_pnl
    return "SAFE", total_daily_pnl

# ------------------------------------------------------------------------------
# PÉNTEK ESTI ZÁRÁS VÉDELEM (FRIDAY FLAT v2.0)
# ------------------------------------------------------------------------------
def check_friday_close() -> str:
    tick = mt5.symbol_info_tick(MT5_SYMBOL)
    if tick is None:
        return "NORMAL"
    server_utc = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
    
    if server_utc.weekday() != 4:
        return "NORMAL"

    current_minutes = server_utc.hour * 60 + server_utc.minute
    soft_close_start = 1165  # 19:25 UTC
    hard_close_start = 1225  # 20:25 UTC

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
                    "deviation": 20, "magic": 123456, "comment": "FRIDAY HARD CLOSE",
                }
                mt5.order_send(close_req)
                print(f"🚨 [HÉTVÉGE VÉDELEM] Hard Close aktív. #{pos.ticket} kényszerzárva.")
                send_notification("🚨 Hard Kényszerzárás", f"A #{pos.ticket} pozíció kíméletlenül bezárva a hétvégi limitnél.")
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
                    print(f"✅ [HÉTVÉGE VÉDELEM] Soft Close: #{pos.ticket} kimenekítve nullában/profitban.")
                    send_notification("✅ Soft Zárás Sikeres", f"A #{pos.ticket} pozíció kimenekítve a hétvégi türelmi időben.")
        return "SOFT_CLOSE"
    return "NORMAL"

# ------------------------------------------------------------------------------
# POZÍCIÓ NYITÁS (JAVÍTOTT DUPLIKÁCIÓ MENTES)
# ------------------------------------------------------------------------------
def open_position(order_type, price: float, atr: float, lot_size: float, sl_mult: float = 1.3, tp_mult: float = 2.1) -> None:
    sl_distance = atr * sl_mult
    tp_distance = atr * tp_mult

    if order_type == mt5.ORDER_TYPE_BUY:
        sl, tp, label = price - sl_distance, price + tp_distance, "BUY (LONG)"
    else:
        sl, tp, label = price + sl_distance, price - tp_distance, "SELL (SHORT)"

    symbol_info = mt5.symbol_info(MT5_SYMBOL)
    filling_type = mt5.ORDER_FILLING_IOC
    if symbol_info and symbol_info.filling_mode == 1:
        filling_type = mt5.ORDER_FILLING_FOK

    request = {
        "action": mt5.TRADE_ACTION_DEAL, "symbol": MT5_SYMBOL, "volume": lot_size,
        "type": order_type, "price": price, "sl": round(sl, 2), "tp": round(tp, 2),
        "deviation": 10, "magic": 123456, "comment": "TRANSFORMER v11.3",
        "type_time": mt5.ORDER_TIME_GTC, "type_filling": filling_type,
    }
    result = mt5.order_send(request)

    if result.retcode == mt5.TRADE_RETCODE_DONE:
        send_notification("🎯 TRANSFORMER NYITÁS", f"Irány: {label}\nÁr: {price}\nSL: {sl:.2f} | TP: {tp:.2f}\nLot: {lot_size}")
        # ⭐ JAVÍTÁS: A logolás innen törölve lett, mert a main_bot_loop végzi el tökéletesen az AI értékekkel együtt!

# ------------------------------------------------------------------------------
# FŐ BOT CIKLUS
# ------------------------------------------------------------------------------
def main_bot_loop() -> None:
    try:
        df_init = prepare_live_data()
        model, scaler = train_transformer_model(df_init)
        last_retrain = datetime.now()
    except Exception as e:
        print(f"❌ Kritikus hiba az indításkor: {e}")
        return

    limites_ertesites_elküldve = False
    utolso_kötés_gyertya_ideje = ""
    utolso_push_gyertya_ideje = ""
    
    eredeti_sl_memoria = {}
    piheno_vege_idopont = None
    
    # 💥 v11.3-AS HELYI ATOMBIZTOS MEMÓRIA VÁLTOZÓK
    aktív_trade_ticket_memoria = None
    utolso_robot_positions_count = 0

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
            if tick is None:
                time.sleep(2)
                continue

            # ⭐ PÉNTEKI KAPUZÁRÁS ELLENŐRZÉSE
            friday_status = check_friday_close()
            if friday_status != "NORMAL":
                print(f"🛑 [PÉNTEK VÉDELEM] Aktuális mód: {friday_status}. Új pozíció tiltva hétfőig.")
                time.sleep(15)
                continue

            spread_too_wide, current_spread = is_spread_too_wide(tick)
            t = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
            current_candle_time = t.replace(minute=(t.minute // 15) * 15, second=0, microsecond=0)
            current_candle_str = current_candle_time.strftime("%Y-%m-%d %H:%M")

            # 24 órás automatikus újratanítás
            if datetime.now() - last_retrain >= timedelta(hours=RETRAIN_INTERVAL_HOURS):
                try:
                    df_retrain = prepare_live_data()
                    model, scaler = train_transformer_model(df_retrain)
                    last_retrain = datetime.now()
                    send_notification("🔄 Újratanítás kész", "A Transformer sikeresen frissítette a piaci agyát.")
                except Exception as e:
                    print(f"⚠️ Újratanítási hiba: {e}")

            # ==============================================================================
            # POZÍCIÓK LEKÉRÉSE ÉS ATOMBIZTOS HELYI COOLDOWN RENDSZER (v11.3)
            # ==============================================================================
            positions = mt5.positions_get(symbol=MT5_SYMBOL)
            
            # Szigorúan csak a robotunk által kezelt pozíciókat szűrjük és számoljuk!
            robot_positions = [p for p in positions if p.magic == 123456] if positions else []
            jelenlegi_robot_poziciok_szama = len(robot_positions)

            # 🛠️ HA VAN FUTÓ POZÍCIÓ -> ELMENTJÜK A TICKET ID-T A HELYI MEMÓRIÁBA
            if jelenlegi_robot_poziciok_szama > 0:
                if aktív_trade_ticket_memoria is None:
                    aktív_trade_ticket_memoria = robot_positions[0].ticket
                    print(f"📦 [MEMÓRIA] Futó pozíció regisztrálva! Ticket: {aktív_trade_ticket_memoria}")

            # 🚨 HA A POZÍCIÓ ELTŰNT (A bróker kiszedte SL-lel, TP-vel, vagy kézi zárás történt)
            elif jelenlegi_robot_poziciok_szama == 0 and aktív_trade_ticket_memoria is not None:
                print(f"\n💥 [DETEKTÁLÁS] A(z) {aktív_trade_ticket_memoria} Ticket ID-jú pozíció lezárult!")
                time.sleep(1.5)  # Rövid türelmi idő, hogy a bróker beírja a History-ba az eredményt
                
                realizalt_pnl = 0.0
                history_deals = mt5.history_deals_get(datetime.now() - timedelta(minutes=15), datetime.now())
                if history_deals:
                    robot_deals = [d for d in history_deals if d.magic == 123456 and d.ticket == aktív_trade_ticket_memoria]
                    if not robot_deals:  # Ha pozíció azonosító (position ID) alapján keres a bróker
                        robot_deals = [d for d in history_deals if d.magic == 123456 and d.position_id == aktív_trade_ticket_memoria]
                    
                    if robot_deals:
                        last_deal = robot_deals[-1]
                        realizalt_pnl = last_deal.profit + last_deal.commission + last_deal.swap
                        print(f"📊 [ZÁRÁS INFÓ] Ticket: {aktív_trade_ticket_memoria} | Realizált nettó eredmény: ${realizalt_pnl:.2f}")

                # Írjuk be a lezárást kőkeményen a CSV logfájlba is!
                esemeny_tipus = "TRADE_CLOSE_PROFIT" if realizalt_pnl >= 0 else "TRADE_CLOSE_LOSS"
                log_to_csv(
                    event_type=esemeny_tipus, 
                    price=tick.bid if esemeny_tipus == "TRADE_CLOSE_PROFIT" else tick.ask, 
                    long_prob=0.0, short_prob=0.0, trend="N/A", spread=current_spread, atr=0.0, volume=0.0,
                    balance=account_info.balance if account_info else 0.0, pnl=realizalt_pnl, ticket=aktív_trade_ticket_memoria, lot=0.04,
                    comment=f"Pozíció lezárva. Nettó PnL: ${realizalt_pnl:.2f}"
                )

                # Ha a trade nettó veszteséggel zárult -> Kérhetetlen 1 órás lakat a VPS órája szerint
                if realizalt_pnl < 0:
                    piheno_vege_idopont = datetime.now() + timedelta(hours=1)
                    feloldas_str = piheno_vege_idopont.strftime('%H:%M:%S')
                    print(f"🚨 [🛡️ COOLDOWN] AKTIVÁLVA! A gép 1 órára lezárva. Feloldás: {feloldas_str}")
                    send_notification("🚨 1 Órás Cooldown Aktiválva", f"Veszteséges zárás miatt a gép passzív. Feloldás: {feloldas_str}")
                
                # Kiürítjük a helyi ticket memóriát az új trade fogadásához
                aktív_trade_ticket_memoria = None

            # Állapotjelző szinkronizálása
            utolso_robot_positions_count = jelenlegi_robot_poziciok_szama

            # Memória takarítás az SL-követőhöz
            aktiv_ticketek = {p.ticket for p in robot_positions}
            lezart_ticketek = [t for t in eredeti_sl_memoria if t not in aktiv_ticketek]
            for lezart in lezart_ticketek:
                del eredeti_sl_memoria[lezart]

            # --- 🔒 KÍMÉLETLEN BELSŐ ÓRA ALAPÚ BLOKKOLÁS ---
            if piheno_vege_idopont is not None:
                if datetime.now() < piheno_vege_idopont:
                    time.sleep(5)
                    continue
                else:
                    print("✅ [🛡️ COOLDOWN] Lejárt az 1 órás kényszerpihenő! A bot újra aktívan figyel.")
                    piheno_vege_idopont = None

            # ==============================================================================
            # 1. HELYZET: NINCS NYITOTT POZÍCIÓ -> STRATÉGIA FIGYELÉSE, NYITÁS ÉS PUSH MONITOR
            # ==============================================================================
            if jelenlegi_robot_poziciok_szama == 0:
                if utolso_kötés_gyertya_ideje == current_candle_str:
                    time.sleep(10)
                    continue
                
                df_live = prepare_live_data()
                features = ["open", "high", "low", "close", "volume", "ATR"]

                if len(df_live) >= LOOKBACK:
                    last_scaled = scaler.transform(df_live[features].values[-LOOKBACK:])
                    prediction = model.predict(np.array([last_scaled]), verbose=0)[0][0]

                    long_probability = float(prediction)
                    short_probability = 1.0 - long_probability

                    trend_direction = get_hibrid_trend_direction(MT5_SYMBOL)
                    spread_status = "TÁG (BLOKKOLVA)" if spread_too_wide else f"{current_spread:.1f} pont"

                    # 📱 MONITORING PUSH ÉRTESÍTÉS (Szigorúan csak egyszer 15 percenként a telefonra)
                    if utolso_push_gyertya_ideje != current_candle_str:
                        push_title = f"📊 AI Monitor — {current_candle_str}"
                        push_message = (
                            f"🟡 XAUUSD Ár: {tick.bid:.2f}\n"
                            f"🟢 AI LONG: {long_probability*100:.2f}%\n"
                            f"🔴 AI SHORT: {short_probability*100:.2f}%\n"
                            f"📐 Trendirány: {trend_direction}\n"
                            f"⚖️ Spread: {spread_status}\n\n"
                            f"🎯 Küszöb: {LONG_THRESHOLD*100:.1f}% (EMA egyezés szükséges)"
                        )
                        send_notification(push_title, push_message)
                        print(f"📱 [PUSH SENT] 15m statisztika kiküldve a telefonra. (L: {long_probability*100:.1f}% | S: {short_probability*100:.1f}%)")
                        
                        utolso_push_gyertya_ideje = current_candle_str

                    # 💻 ⭐ JAVÍTÁS: A CMD MONITORING SZIGORÚAN CSAK 5 PERCENKÉNT ÍR KI ÁLLAPOTOT
                    mostani_ido = datetime.now()
                    # Ha még soha nem írt ki semmit, vagy eltelt legalább 5 perc az utolsó kiírás óta
                    if 'utolso_cmd_kiiras_ideje' not in locals() or mostani_ido - utolso_cmd_kiiras_ideje >= timedelta(minutes=5):
                        print(f"🔍 [CMD MONITOR] Gyertya: {current_candle_str} | Aktuális ár: {tick.bid:.2f} | AI L: {long_probability*100:.1f}% | S: {short_probability*100:.1f}% | Trend: {trend_direction}")
                        utolso_cmd_kiiras_ideje = mostani_ido

                    if not spread_too_wide:
                        fix_teszt_lot = 0.04 

                        if long_probability >= LONG_THRESHOLD and trend_direction == "LONG":
                            print(f"\n🚀 [POZÍCIÓ NYITÁS] 🔥 LONG JEL! (AI: {long_probability*100:.1f}%, Trend: LONG)")
                            print(f"📥 Árfolyam: {tick.ask} | Lot: {fix_teszt_lot} | ATR: {df_live['ATR'].iloc[-1]:.4f}")
                            
                            open_position(mt5.ORDER_TYPE_BUY, tick.ask, df_live["ATR"].iloc[-1], fix_teszt_lot)
                            
                            time.sleep(0.5)
                            fresh_positions = mt5.positions_get(symbol=MT5_SYMBOL)
                            fresh_robot_pos = [p for p in fresh_positions if p.magic == 123456] if fresh_positions else []
                            fresh_ticket = fresh_robot_pos[0].ticket if fresh_robot_pos else None
                            
                            log_to_csv("TRADE_OPEN", tick.ask, long_probability, short_probability, trend_direction, current_spread, df_live["ATR"].iloc[-1], df_live["volume"].iloc[-1], account_info.balance if account_info else 0.0, daily_pnl, ticket=fresh_ticket, lot=fix_teszt_lot, comment="Sikeres nyitás: LONG")
                            utolso_kötés_gyertya_ideje = current_candle_str

                        elif short_probability >= SHORT_THRESHOLD and trend_direction == "SHORT":
                            print(f"\n🚀 [POZÍCIÓ NYITÁS] 🔥 SHORT JEL! (AI: {short_probability*100:.1f}%, Trend: SHORT)")
                            print(f"📥 Árfolyam: {tick.bid} | Lot: {fix_teszt_lot} | ATR: {df_live['ATR'].iloc[-1]:.4f}")
                            
                            open_position(mt5.ORDER_TYPE_SELL, tick.bid, df_live["ATR"].iloc[-1], fix_teszt_lot)
                            
                            time.sleep(0.5)
                            fresh_positions = mt5.positions_get(symbol=MT5_SYMBOL)
                            fresh_robot_pos = [p for p in fresh_positions if p.magic == 123456] if fresh_positions else []
                            fresh_ticket = fresh_robot_pos[0].ticket if fresh_robot_pos else None
                            
                            log_to_csv("TRADE_OPEN", tick.bid, long_probability, short_probability, trend_direction, current_spread, df_live["ATR"].iloc[-1], df_live["volume"].iloc[-1], account_info.balance if account_info else 0.0, daily_pnl, ticket=fresh_ticket, lot=fix_teszt_lot, comment="Sikeres nyitás: SHORT")
                            utolso_kötés_gyertya_ideje = current_candle_str
                            
                time.sleep(15)
                
            # ==============================================================================
            # 2. HELYZET: VAN NYITOTT POZÍCIÓ -> 50% RISK LOCKED MENEDZSELÉSE
            # ==============================================================================
            else:
                pos = robot_positions[0]
                if pos.ticket not in eredeti_sl_memoria:
                    if pos.sl > 0:
                        eredeti_sl_memoria[pos.ticket] = pos.sl

                if pos.ticket in eredeti_sl_memoria:
                    rogzitett_eredeti_sl = eredeti_sl_memoria[pos.ticket]
                    eredeti_kockazat = abs(pos.price_open - rogzitett_eredeti_sl)

                    if pos.type == mt5.ORDER_TYPE_BUY:
                        rrr_celara = pos.price_open + ... # belső matematika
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
                        print(f"\n🛡️ [RISK LOCK] Az ár elérte az 1:1 RRR szintet! Stop Loss módosítása...")
                        print(f"📌 Régi SL szint: {pos.sl} ➡️ Új, felezett SL szint: {uj_sl}")
                        
                        modify_request = {"action": mt5.TRADE_ACTION_SLTP, "symbol": MT5_SYMBOL, "position": pos.ticket, "sl": uj_sl, "tp": pos.tp}
                        modify_request = {"action": mt5.TRADE_ACTION_SLTP, "symbol": MT5_SYMBOL, "position": pos.ticket, "sl": uj_sl, "tp": pos.tp}
                        modify_result = mt5.order_send(modify_request)
                        if modify_result.retcode == mt5.TRADE_RETCODE_DONE:
                            print("✅ [RISK LOCK] A módosítás sikeresen lekönyvelve a brókernél!")
                            log_to_csv(
                                event_type="50%_RISK_LOCKED", price=tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask,
                                long_prob=0.0, short_prob=0.0, trend="N/A", spread=current_spread, atr=0.0, volume=0.0,
                                balance=account_info.balance if account_info else 0.0, pnl=daily_pnl, ticket=pos.ticket, lot=pos.volume, sl=uj_sl, tp=pos.tp,
                                comment="Stop Loss módosítva 50%-ra"
                            )
                            
                # 🚨 Hiper-gyors 3 másodperces ciklus, ha fut a trade a vészfék miatt
                time.sleep(3)

        except Exception as e:
            print(f"⚠️ Hiba a fő ciklusban: {e}")
            time.sleep(5)

if __name__ == "__main__":
    if not mt5.initialize():
        exit()
    mt5.symbol_select(MT5_SYMBOL, True)
    send_notification("🤖 v11.3 Bot Elindítva", "A Transformer + Atombiztos Cooldown + Hétvégi Védelemmel ellátott kód sikeresen elindult a VPS-en!")
    main_bot_loop()
