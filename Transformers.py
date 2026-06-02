import os
import time
import math
import requests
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
# CONFIGURATION & BEÁLLÍTÁSOK (v11.5 - AUDITÁLT + TELJES HIBJAVÍTÁS)
# ==============================================================================

PUSHOVER_USER_KEY = "ura66igt3cfbwudqkt461id4rzu7jn"
PUSHOVER_API_TOKEN = "a4p5a7myrkuyhumk1dg41hicmjr37d"

MT5_SYMBOL = "XAUUSD"
LONG_THRESHOLD = 0.75
SHORT_THRESHOLD = 0.75
MAX_DAILY_LOSS = 400.0
LOOKBACK = 24
HORIZON = 12
RETRAIN_INTERVAL_HOURS = 24
MAX_SPREAD_POINTS = 80

print("==================================================================")
print("🤖 FTMO SCALPER BOT v11.5 [AUDITÁLT + TELJES HIBAJAVÍTÁS]")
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
                            f"A #{pos.ticket} pozíció zárása 10 próbálkozás után is meghiúsult!\n"
                            f"Azonnal avatkozz be manuálisan!"
                        )
        return "LIMIT_REACHED", total_daily_pnl
    return "SAFE", total_daily_pnl

# ------------------------------------------------------------------------------
# PÉNTEK ESTI ZÁRÁS VÉDELEM
# ------------------------------------------------------------------------------
def check_friday_close() -> str:
    tick = mt5.symbol_info_tick(MT5_SYMBOL)
    if tick is None:
        return "NORMAL"
    server_utc = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
    if server_utc.weekday() != 4:
        return "NORMAL"

    current_minutes = server_utc.hour * 60 + server_utc.minute
    soft_close_start = 1165
    hard_close_start = 1225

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
                send_notification("🚨 Hard Kényszerzárás", f"A #{pos.ticket} pozíció kíméletlenül bezárva.")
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
                    send_notification("✅ Soft Zárás Sikeres", f"A #{pos.ticket} pozíció kimenekítve.")
        return "SOFT_CLOSE"
    return "NORMAL"

# ------------------------------------------------------------------------------
# POZÍCIÓ NYITÁS
# FIX 5: Visszaadja a sikeres nyitás sl és tp értékeit is a CSV loghoz
# ------------------------------------------------------------------------------
def open_position(order_type, price: float, atr: float, lot_size: float,
                  sl_mult: float = 1.3, tp_mult: float = 2.1,
                  long_prob: float = 0.0, short_prob: float = 0.0,
                  trend: str = "N/A") -> tuple:
    """
    Visszatér: (sikeres: bool, sl: float, tp: float)
    Sikertelen nyitásnál: (False, 0.0, 0.0)
    """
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
        "deviation": 10, "magic": 123456, "comment": "TRANSFORMER v11.5",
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
            f"Irány: {label}\n"
            f"Árfolyam: {price:.2f}\n"
            f"SL: {sl:.2f} | TP: {tp:.2f} | Lot: {lot_size}\n"
            f"━━━━━━━━━━━━━━━\n"
            f"🟢 AI Long esély:  {long_prob * 100:.1f}%\n"
            f"🔴 AI Short esély: {short_prob * 100:.1f}%\n"
            f"📐 Trend iránya:   {trend}"
        )
        return True, sl, tp
    else:
        send_notification(
            "❌ Sikertelen nyitás!",
            f"Bróker visszautasítás: {result.comment}\n"
            f"Irány: {label} | Ár: {price:.2f}"
        )
        print(f"❌ [NYITÁS HIBA] Bróker üzenet: {result.comment}")
        return False, 0.0, 0.0

# ------------------------------------------------------------------------------
# FŐ BOT CIKLUS (v11.5)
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
    utolso_cmd_kiiras_ideje = datetime.min

    eredeti_sl_memoria = {}
    eredeti_lot_memoria = {}

    # Cooldown állapotok
    piheno_vege_idopont = None
    piheno_ok = ""

    # Ticket memória
    aktív_trade_ticket_memoria = None
    utolso_risklock_log_ideje = datetime.min

    while True:
        try:
            # --- HÉTVÉGE SZŰRŐ ---
            valos_ido = datetime.now()
            if valos_ido.weekday() in [5, 6]:
                time.sleep(3600)
                continue

            # --- FTMO LIMIT ---
            limit_status, daily_pnl = check_ftmo_limits()
            if limit_status in ["ERROR", "LIMIT_REACHED"]:
                if limit_status == "LIMIT_REACHED" and not limites_ertesites_elküldve:
                    send_notification("🚨 FTMO LIMIT TÚLLÉPVE", f"Vészfék leállás! Napi PnL: ${daily_pnl:.2f}")
                    limites_ertesites_elküldve = True
                time.sleep(60)
                continue
            limites_ertesites_elküldve = False

            # --- ALAP ADATOK ---
            # FIX 2: account_info és tick együttes ellenőrzése, mindkét None-t kezeli
            account_info = mt5.account_info()
            tick = mt5.symbol_info_tick(MT5_SYMBOL)
            if tick is None or account_info is None:
                print("⚠️ [MT5] Kapcsolat hiba (tick vagy account_info None). Újrapróbálás 5mp múlva...")
                time.sleep(5)
                continue

            # --- PÉNTEK VÉDELEM ---
            friday_status = check_friday_close()
            if friday_status != "NORMAL":
                print(f"🛑 [PÉNTEK VÉDELEM] Mód: {friday_status}. Új pozíció tiltva hétfőig.")
                time.sleep(15)
                continue

            spread_too_wide, current_spread = is_spread_too_wide(tick)
            t = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
            current_candle_time = t.replace(minute=(t.minute // 15) * 15, second=0, microsecond=0)
            current_candle_str = current_candle_time.strftime("%Y-%m-%d %H:%M")

            # ==========================================================================
            # POZÍCIÓ LEKÉRÉS ÉS TICKET MEMÓRIA KEZELÉS
            # ==========================================================================
            positions = mt5.positions_get(symbol=MT5_SYMBOL)
            robot_positions = [p for p in positions if p.magic == 123456] if positions else []
            jelenlegi_robot_poziciok_szama = len(robot_positions)

            # --- ÚJRATANÍTÁS ---
            if datetime.now() - last_retrain >= timedelta(hours=RETRAIN_INTERVAL_HOURS):
                if jelenlegi_robot_poziciok_szama == 0:  # ← Csak szabad állapotban tanít
                    try:
                        df_retrain = prepare_live_data()
                        model, scaler = train_transformer_model(df_retrain)
                        last_retrain = datetime.now()
                        send_notification("🔄 Újratanítás kész", "A Transformer sikeresen frissítette a piaci agyát.")
                    except Exception as e:
                        print(f"⚠️ Újratanítási hiba: {e}")
                else:
                    print("⏭️ [RETRAIN] Újratanítás elhalasztva – pozíció fut!")

            # Futó pozíció regisztrálása a memóriába
            if jelenlegi_robot_poziciok_szama > 0:
                if aktív_trade_ticket_memoria is None:
                    aktív_trade_ticket_memoria = robot_positions[0].ticket
                    print(f"📦 [MEMÓRIA] Futó pozíció regisztrálva! Ticket: #{aktív_trade_ticket_memoria}")

            # ==========================================================================
            # POZÍCIÓ LEZÁRÁS DETEKTÁLÁSA
            # ==========================================================================
            elif jelenlegi_robot_poziciok_szama == 0 and aktív_trade_ticket_memoria is not None:
                lezart_ticket = aktív_trade_ticket_memoria
                print(f"\n💥 [DETEKTÁLÁS] A #{lezart_ticket} pozíció lezárult!")

                time.sleep(1.5)

                realizalt_pnl = 0.0
                zaras_oka = "ISMERETLEN"

                history_deals = mt5.history_deals_get(
                    datetime.now() - timedelta(minutes=15), datetime.now()
                )
                if history_deals:
                    robot_deals = [d for d in history_deals
                                   if d.magic == 123456 and d.ticket == lezart_ticket]
                    if not robot_deals:
                        robot_deals = [d for d in history_deals
                                       if d.magic == 123456 and d.position_id == lezart_ticket]

                    if robot_deals:
                        last_deal = robot_deals[-1]
                        realizalt_pnl = last_deal.profit + last_deal.commission + last_deal.swap
                        comment_lower = last_deal.comment.lower() if last_deal.comment else ""
                        if "tp" in comment_lower or "take profit" in comment_lower:
                            zaras_oka = "TP"
                        elif "sl" in comment_lower or "stop loss" in comment_lower:
                            zaras_oka = "SL"
                        else:
                            zaras_oka = "TP_VAGY_PROFIT" if realizalt_pnl >= 0 else "SL_VAGY_VESZTES"
                        print(f"📊 [ZÁRÁS] Ticket: #{lezart_ticket} | PnL: ${realizalt_pnl:.2f} | Ok: {zaras_oka}")
                    else:
                        zaras_oka = "ISMERETLEN_BIZTONSAGI_SL"
                        print(f"⚠️ [ZÁRÁS] History lekérés sikertelen! Biztonsági SL-cooldown aktiválva.")

                esemeny_tipus = "TRADE_CLOSE_PROFIT" if realizalt_pnl >= 0 else "TRADE_CLOSE_LOSS"
                lezaraskori_lot = eredeti_lot_memoria.get(lezart_ticket, 0.04)
                log_to_csv(
                    event_type=esemeny_tipus,
                    price=tick.bid,
                    long_prob=0.0, short_prob=0.0, trend="N/A",
                    spread=current_spread, atr=0.0, volume=0.0,
                    balance=account_info.balance,
                    pnl=realizalt_pnl,
                    ticket=lezart_ticket,
                    lot=lezaraskori_lot,
                    comment=f"Zárás oka: {zaras_oka} | Nettó PnL: ${realizalt_pnl:.2f}"
                )

                # COOLDOWN DÖNTÉS
                if "SL" in zaras_oka or realizalt_pnl < 0:
                    piheno_vege_idopont = datetime.now() + timedelta(hours=1)
                    piheno_ok = "SL"
                    feloldas_str = piheno_vege_idopont.strftime('%H:%M:%S')
                    print(f"🚨 [COOLDOWN] SL/Veszteség! 1 ÓRÁS zárolás. Feloldás: {feloldas_str}")
                    send_notification(
                        "🚨 1 Órás Cooldown – SL Zárás",
                        f"Veszteséges zárás (ok: {zaras_oka})\n"
                        f"Realizált PnL: ${realizalt_pnl:.2f}\n"
                        f"Bot passzív. Feloldás: {feloldas_str}"
                    )
                else:
                    piheno_vege_idopont = datetime.now() + timedelta(minutes=15)
                    piheno_ok = "TP"
                    feloldas_str = piheno_vege_idopont.strftime('%H:%M:%S')
                    print(f"✅ [COOLDOWN] TP/Profit! 15 PERCES pihenő. Feloldás: {feloldas_str}")
                    send_notification(
                        "✅ 15 Perces Pihenő – TP Zárás",
                        f"Profitos zárás (ok: {zaras_oka})\n"
                        f"Realizált PnL: ${realizalt_pnl:.2f}\n"
                        f"Bot pihen. Feloldás: {feloldas_str}"
                    )

                aktív_trade_ticket_memoria = None
                eredeti_lot_memoria.pop(lezart_ticket, None)

            # SL-követő memória takarítás
            aktiv_ticketek = {p.ticket for p in robot_positions}
            lezart_ticketek = [tk for tk in eredeti_sl_memoria if tk not in aktiv_ticketek]
            for lezart in lezart_ticketek:
                del eredeti_sl_memoria[lezart]

            # ==========================================================================
            # COOLDOWN BLOKK
            # FIX 3: Cooldown alatt is megy a 15 perces push értesítés
            # ==========================================================================
            if piheno_vege_idopont is not None:
                if datetime.now() < piheno_vege_idopont:
                    hatralevo = piheno_vege_idopont - datetime.now()
                    percek = int(hatralevo.total_seconds() // 60)
                    masodpercek = int(hatralevo.total_seconds() % 60)
                    print(f"⏸️ [COOLDOWN – {piheno_ok}] Még {percek}p {masodpercek}s van hátra.")

                    # FIX 3: Push cooldown közben is elmegy, de csak 15 percenként
                    if utolso_push_gyertya_ideje != current_candle_str:
                        send_notification(
                            f"⏸️ Cooldown aktív — {current_candle_str}",
                            f"A bot pihen ({piheno_ok} után).\n"
                            f"Feloldás: {piheno_vege_idopont.strftime('%H:%M:%S')}\n"
                            f"Még hátra: {percek}p {masodpercek}s\n"
                            f"XAUUSD Ár: {tick.bid:.2f} | Spread: {current_spread:.1f}"
                        )
                        utolso_push_gyertya_ideje = current_candle_str

                    time.sleep(15)
                    continue
                else:
                    print(f"✅ [COOLDOWN lejárt] A(z) {piheno_ok} pihenő véget ért. Bot újra aktív!")
                    send_notification(
                        "✅ Cooldown lejárt",
                        f"A(z) {piheno_ok} utáni kényszerpihenő véget ért.\n"
                        f"A bot újra aktívan figyel."
                    )
                    piheno_vege_idopont = None
                    piheno_ok = ""

            # ==========================================================================
            # 1. HELYZET: NINCS POZÍCIÓ → JEL KERESÉS + PUSH MONITOR
            # ==========================================================================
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

                    # 15 PERCES PUSH – minden gyertyában egyszer
                    if utolso_push_gyertya_ideje != current_candle_str:
                        send_notification(
                            f"📊 AI Monitor — {current_candle_str}",
                            f"🟡 XAUUSD Ár: {tick.bid:.2f}\n"
                            f"🟢 AI LONG:  {long_probability * 100:.2f}%\n"
                            f"🔴 AI SHORT: {short_probability * 100:.2f}%\n"
                            f"📐 Trendirány: {trend_direction}\n"
                            f"⚖️ Spread: {spread_status}\n"
                            f"⏸️ Cooldown: Nincs\n\n"
                            f"🎯 Küszöb: {LONG_THRESHOLD * 100:.1f}% (EMA egyezés szükséges)"
                        )
                        print(f"📱 [PUSH] Monitor kiküldve. L: {long_probability*100:.1f}% | S: {short_probability*100:.1f}%")
                        utolso_push_gyertya_ideje = current_candle_str

                    # CMD állapot – 5 percenként
                    mostani_ido = datetime.now()
                    if mostani_ido - utolso_cmd_kiiras_ideje >= timedelta(minutes=5):
                        print(
                            f"🔍 [CMD] {current_candle_str} | Ár: {tick.bid:.2f} | "
                            f"L: {long_probability*100:.1f}% | S: {short_probability*100:.1f}% | "
                            f"Trend: {trend_direction} | Spread: {current_spread:.1f}"
                        )
                        utolso_cmd_kiiras_ideje = mostani_ido

                    # BELÉPÉSI LOGIKA
                    if not spread_too_wide:
                        fix_teszt_lot = 0.05

                        if long_probability >= LONG_THRESHOLD and trend_direction == "LONG":
                            print(f"\n🚀 [LONG JEL] AI: {long_probability*100:.1f}% | Trend: LONG")
                            # FIX 5: sl és tp visszakapva a loghoz
                            nyitas_sikeres, nyitasi_sl, nyitasi_tp = open_position(
                                mt5.ORDER_TYPE_BUY, tick.ask, df_live["ATR"].iloc[-1], fix_teszt_lot,
                                long_prob=long_probability, short_prob=short_probability,
                                trend=trend_direction
                            )
                            if nyitas_sikeres:
                                time.sleep(0.5)
                                fresh_positions = mt5.positions_get(symbol=MT5_SYMBOL)
                                fresh_robot_pos = [p for p in fresh_positions if p.magic == 123456] if fresh_positions else []
                                fresh_ticket = fresh_robot_pos[0].ticket if fresh_robot_pos else None
                                if fresh_ticket:
                                    eredeti_lot_memoria[fresh_ticket] = fix_teszt_lot
                                log_to_csv(
                                    "TRADE_OPEN", tick.ask, long_probability, short_probability,
                                    trend_direction, current_spread, df_live["ATR"].iloc[-1],
                                    df_live["volume"].iloc[-1], account_info.balance, daily_pnl,
                                    ticket=fresh_ticket, lot=fix_teszt_lot,
                                    sl=nyitasi_sl, tp=nyitasi_tp,  # FIX 5: sl és tp most már helyes
                                    comment="Nyitás: LONG"
                                )
                                utolso_kötés_gyertya_ideje = current_candle_str

                        elif short_probability >= SHORT_THRESHOLD and trend_direction == "SHORT":
                            print(f"\n🚀 [SHORT JEL] AI: {short_probability*100:.1f}% | Trend: SHORT")
                            # FIX 5: sl és tp visszakapva a loghoz
                            nyitas_sikeres, nyitasi_sl, nyitasi_tp = open_position(
                                mt5.ORDER_TYPE_SELL, tick.bid, df_live["ATR"].iloc[-1], fix_teszt_lot,
                                long_prob=long_probability, short_prob=short_probability,
                                trend=trend_direction
                            )
                            if nyitas_sikeres:
                                time.sleep(0.5)
                                fresh_positions = mt5.positions_get(symbol=MT5_SYMBOL)
                                fresh_robot_pos = [p for p in fresh_positions if p.magic == 123456] if fresh_positions else []
                                fresh_ticket = fresh_robot_pos[0].ticket if fresh_robot_pos else None
                                if fresh_ticket:
                                    eredeti_lot_memoria[fresh_ticket] = fix_teszt_lot
                                log_to_csv(
                                    "TRADE_OPEN", tick.bid, long_probability, short_probability,
                                    trend_direction, current_spread, df_live["ATR"].iloc[-1],
                                    df_live["volume"].iloc[-1], account_info.balance, daily_pnl,
                                    ticket=fresh_ticket, lot=fix_teszt_lot,
                                    sl=nyitasi_sl, tp=nyitasi_tp,  # FIX 5: sl és tp most már helyes
                                    comment="Nyitás: SHORT"
                                )
                                utolso_kötés_gyertya_ideje = current_candle_str

                else:
                    print(f"⚠️ Nincs elég adat az AI-hoz (kapott: {len(df_live)} gyertya)")
                    # Fallback push ha nincs elég adat
                    if utolso_push_gyertya_ideje != current_candle_str:
                        send_notification(
                            f"⚠️ AI Monitor — {current_candle_str}",
                            f"XAUUSD Ár: {tick.bid:.2f}\n"
                            f"Figyelem: Nem volt elég adat az AI-hoz!\n"
                            f"Spread: {current_spread:.1f} pont"
                        )
                        utolso_push_gyertya_ideje = current_candle_str

                time.sleep(15)

            # ==========================================================================
            # 2. HELYZET: VAN POZÍCIÓ → 50% RISK LOCK
            # ==========================================================================
            else:
                pos = robot_positions[0]

                if pos.ticket not in eredeti_sl_memoria:
                    if pos.sl > 0:
                        eredeti_sl_memoria[pos.ticket] = pos.sl
                        print(f"📝 [SL MEMÓRIA] #{pos.ticket} eredeti SL rögzítve: {pos.sl:.2f}")
                    else:
                        print(f"⚠️ [SL MEMÓRIA] #{pos.ticket} pozíciónak nincs SL-je!")

                if pos.ticket in eredeti_sl_memoria:
                    rogzitett_eredeti_sl = eredeti_sl_memoria[pos.ticket]
                    eredeti_kockazat = abs(pos.price_open - rogzitett_eredeti_sl)

                    if pos.type == mt5.ORDER_TYPE_BUY:
                        rrr_celara = pos.price_open + eredeti_kockazat
                        uj_sl = round(pos.price_open - (eredeti_kockazat * 0.5), 2)
                        aktualis_ar = tick.bid
                        celara_elert = aktualis_ar >= rrr_celara
                        vedohalo_mar_aktiv = pos.sl >= uj_sl
                    else:
                        rrr_celara = pos.price_open - eredeti_kockazat
                        uj_sl = round(pos.price_open + (eredeti_kockazat * 0.5), 2)
                        aktualis_ar = tick.ask
                        celara_elert = aktualis_ar <= rrr_celara
                        vedohalo_mar_aktiv = pos.sl <= uj_sl

                    if celara_elert and not vedohalo_mar_aktiv:
                        print(f"\n🛡️ [RISK LOCK] 1:1 RRR elérve! SL: {pos.sl:.2f} → {uj_sl:.2f}")
                        modify_request = {
                            "action": mt5.TRADE_ACTION_SLTP,
                            "symbol": MT5_SYMBOL,
                            "position": pos.ticket,
                            "sl": uj_sl,
                            "tp": pos.tp,
                        }
                        modify_result = mt5.order_send(modify_request)
                        if modify_result.retcode == mt5.TRADE_RETCODE_DONE:
                            print("✅ [RISK LOCK] SL sikeresen módosítva!")
                            send_notification(
                                "✅ 50% Risk Védőháló aktiválva!",
                                f"#{pos.ticket} | Nyitóár: {pos.price_open:.2f}\n"
                                f"Eredeti SL: {rogzitett_eredeti_sl:.2f} → Új SL: {uj_sl:.2f}\n"
                                f"TP változatlan: {pos.tp:.2f}"
                            )
                            log_to_csv(
                                event_type="50%_RISK_LOCKED",
                                price=aktualis_ar,
                                long_prob=0.0, short_prob=0.0, trend="N/A",
                                spread=current_spread, atr=0.0, volume=0.0,
                                balance=account_info.balance,
                                pnl=daily_pnl, ticket=pos.ticket, lot=pos.volume,
                                sl=uj_sl, tp=pos.tp,
                                comment="Stop Loss módosítva 50%-ra (1:1 RRR elérése után)"
                            )
                        else:
                            print(f"❌ [RISK LOCK] Módosítás sikertelen! {modify_result.comment}")
                            send_notification(
                                "❌ Risk Lock Hiba!",
                                f"SL módosítás meghiúsult! #{pos.ticket}\n"
                                f"Bróker: {modify_result.comment}"
                            )
                    elif vedohalo_mar_aktiv:
                        print(f"🛡️ [RISK LOCK] Már aktív (#{pos.ticket}, SL: {pos.sl:.2f}).")
                    else:
                        # JAVÍTVA: Az árva zárójel kitörölve, a behúzások pontosak!
                        mostani_ido = datetime.now()
                        if mostani_ido - utolso_risklock_log_ideje >= timedelta(minutes=1):
                            print(
                                f"⏳ [RISK LOCK] Várás... Ár: {aktualis_ar:.2f} | "
                                f"Cél: {rrr_celara:.2f} | Hiányzik: {abs(rrr_celara - aktualis_ar):.2f}"
                            )
                            utolso_risklock_log_ideje = mostani_ido

                time.sleep(3)

        except Exception as e:
            print(f"⚠️ [HIBA] Fő ciklusban: {e}")
            time.sleep(5)


if __name__ == "__main__":
    if not mt5.initialize():
        exit()
    mt5.symbol_select(MT5_SYMBOL, True)
    send_notification(
        "🤖 v11.5 Bot Elindítva",
        "Transformer + Auditált hibajavítások (v11.5)\n"
        "✅ account_info None-védelem\n"
        "✅ Cooldown push értesítés\n"
        "✅ SL/TP a CSV logban\n"
        "✅ open_position tuple visszatérés"
    )
    main_bot_loop()
