# 🤖 FTMO Scalper Bot v11.6
### Self-Learning AI Trading Bot | Transformer Architecture | XAUUSD M15

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![MetaTrader5](https://img.shields.io/badge/MetaTrader-5-green)
![Status](https://img.shields.io/badge/Status-Active%20Development-yellow)

---

## 📌 Összefoglalás

Ez egy teljesen automatizált, mesterséges intelligencia alapú kereskedési bot, amely **XAUUSD (arany/dollár)** páron, **M15-ös timeframe-en** működik MetaTrader 5 platformon. A bot egy **Self-Attention Transformer neurális hálót** használ a piaci irány előrejelzésére, amelyet egy hibrid EMA50-es trendszűrővel kombinál a belépési jelek minőségének maximalizálása érdekében.

A projekt fő célja: **FTMO és hasonló prop trading kihívások** automatizált, szabálykövetű teljesítése.

---

## ⚙️ Főbb jellemzők

### 🧠 AI Motor
- **Transformer Encoder architektúra** (Multi-Head Self-Attention)
- Kettős encoder réteg (64 fej → 32 fej)
- Bináris osztályozás: TP elérés valószínűsége az elkövetkező 12 gyertyán (3 óra)
- **24 óránkénti automatikus újratanítás** a legfrissebb piaci adatokon
- Csak szabad (pozíció nélküli) állapotban tanít – nem blokkolja az aktív kereskedést

### 📊 Belépési logika
- **75%-os AI küszöb** (Long és Short irányban egyaránt)
- **Hibrid trendszűrő**: belépés csak akkor, ha az AI iránya egyezik az M15 EMA50 által mutatott trenddel
- Spread szűrő: maximum 80 pont (XAUUSD-re optimalizált)
- Egy kötés per 15 perces gyertya szabály

### 🛡️ Kockázatkezelés
- **50% Risk Lock (Zénón-biztos)**: Ha az ár eléri az 1:1 RRR szintet, a Stop Loss automatikusan az eredeti kockázat 50%-ára csökken. A számítás mindig az eredeti, rögzített SL értékből indul – soha nem a már módosított értékből.
- **FTMO napi veszteséglimit**: $400 napi szoftveres határ. Túllépéskor "bulldózer" mechanizmus zárja le az összes pozíciót (max. 10 próbálkozás).
- **Dinamikus cooldown rendszer**: Minden kereskedés után 1 óra kötelező pihenő (TP és SL után egyaránt).
- **Friday Flat védelem**: Pénteken 19:25 UTC után nem nyit új pozíciót; 20:25 UTC után minden nyitott pozíciót kényszerlezár.
- **Hétvége szűrő**: Szombaton és vasárnap a bot automatikusan szünetel.

### 📱 Monitoring és értesítések
- **15 perces Pushover push értesítés** minden gyertyánál (telefon)
- Cooldown ideje alatt is érkezik státuszértesítés
- Azonnali riasztás: pozíciónyitás, lezárás, Risk Lock aktiválás, vészfék, hibák
- **5 percenkénti CMD konzol napló** (nem spammel)
- Teljes **CSV adatnapló** minden eseményről (Excel/PowerBI kompatibilis, pontosvesszős formátum)

---
## 📁 Fájlstruktúra

```
ftmo-scalper-bot/
│
├── Transformers.py               # Fő bot fájl
├── FTMO_Bot_Aktiv_Log_2026.csv   # Automatikusan generált kereskedési napló
├── requirements.txt              # Python függőségek
└── README.md                     # Ez a fájl
```
---
## 🚀 Telepítés és indítás

### 1. Előfeltételek
- Python 3.10 vagy újabb
- MetaTrader 5 terminál (futó állapotban, bejelentkezve)
- Aktív MT5 számla (demo vagy live)

### 2. Függőségek telepítése
```bash
pip install MetaTrader5 tensorflow scikit-learn pandas numpy requests python-dotenv
```

### 3. Konfiguráció
A `Transformers.py` tetején lévő konstansok szerkesztésével konfigurálható:

```python
PUSHOVER_USER_KEY  = "..."     # Pushover felhasználói kulcs
PUSHOVER_API_TOKEN = "..."     # Pushover app token
MT5_SYMBOL         = "XAUUSD" # Kereskedési szimbólum
LONG_THRESHOLD     = 0.75     # AI belépési küszöb (Long)
SHORT_THRESHOLD    = 0.75     # AI belépési küszöb (Short)
MAX_DAILY_LOSS     = 400.0    # Napi maximális veszteség ($)
MAX_SPREAD_POINTS  = 80       # Maximális elfogadható spread (pont)
```

### 4. Bot indítása
```bash
python Transformers.py
```

---

## 📈 Kereskedési logika – döntési fa
```
Minden 15 másodpercben:
│
├── Hétvége? → Alvás 1 óra
├── FTMO limit túllépve? → Vészfék + leállás éjfélig
├── MT5 kapcsolat hiba? → Újrapróbálás 5mp múlva
├── Péntek 19:25+ UTC? → Soft/Hard Close mód
│
├── VAN NYITOTT POZÍCIÓ?
│   ├── SL memória rögzítése (első látáskor)
│   └── 1:1 RRR elérve? → 50% Risk Lock aktiválás
│
└── NINCS NYITOTT POZÍCIÓ?
├── Cooldown aktív? → Várakozás + push értesítés
├── Gyertyában már volt kötés? → Kihagyás
├── Transformer AI jel >= 75%?
│   └── EMA50 trend egyezik?
│       └── Spread OK? → POZÍCIÓ NYITÁS
└── Push monitor küldés (15 percenként)
```
---

## 📊 CSV Napló struktúra

A bot minden eseményt rögzít a `FTMO_Bot_Aktiv_Log_2026.csv` fájlban:

| Oszlop | Leírás |
|---|---|
| Dátum / Idő | Esemény időpontja |
| Esemény | `TRADE_OPEN`, `TRADE_CLOSE_PROFIT`, `TRADE_CLOSE_LOSS`, `50%_RISK_LOCKED` |
| Ticket_ID | MT5 pozíció azonosító |
| Árfolyam | Nyitó/záró ár |
| Lot_Méret | Kötés nagysága |
| SL_Ár / TP_Ár | Stop Loss és Take Profit szintek |
| AI_Long_% / AI_Short_% | Transformer valószínűségek a belépéskor |
| Trend_Irány | `LONG`, `SHORT`, vagy `NEUTRAL` |
| Spread_Pont | Spread a belépés pillanatában |
| ATR_Érték | Volatilitás mérőszám |
| Egyenleg_$ | Számlaegyenleg |
| Napi_PnL_$ | Napi realizált eredmény |

---

## 🔧 Technikai részletek

### AI Modell
Input: 24 × 6 (LOOKBACK × features)
Features: open, high, low, close, volume, ATR(14)
Transformer Encoder #1: head_size=64, num_heads=4, ff_dim=64
Transformer Encoder #2: head_size=32, num_heads=2, ff_dim=32
Flatten → Dense(32, ReLU) → Dropout(0.1) → Dense(1, Sigmoid)
Output: Long valószínűség [0.0 – 1.0]
Tanítási adatok: ~35 nap M15 gyertya (~3400 bar)
Tanítás: max 25 epoch, EarlyStopping(patience=3)
Újratanítás: 24 óránként, csak pozíció nélküli állapotban

### SL/TP számítás
SL távolság = ATR(14) × 1.3
TP távolság = ATR(14) × 2.1
RRR = 1:1.615 (elméletileg)
50% Risk Lock aktiválási szint = nyitóár ± (SL távolság × 1.0)
Új SL a Risk Lock után = nyitóár ∓ (SL távolság × 0.5)

---

## ⚠️ Fontos figyelmeztetések

> **KOCKÁZATI NYILATKOZAT:** Ez a szoftver kizárólag oktatási és kutatási célokat szolgál. Az automatizált kereskedés jelentős anyagi kockázattal jár. A múltbeli teljesítmény nem garantálja a jövőbeli eredményeket. A szoftver használatából eredő esetleges veszteségekért a fejlesztő nem vállal felelősséget.

- A bot **éles számlán** való futtatása előtt mindig tesztelj **demo számlán**
- A Pushover API kulcsokat **soha ne töltsd fel** publikus repository-ba
- FTMO és hasonló prop cégek szabályzata folyamatosan változhat – mindig ellenőrizd az aktuális feltételeket

---

## 🗺️ Fejlesztési ütemterv

- [ ] Dinamikus lot méretezés (egyenleg alapján)
- [ ] Többszimbólumos kereskedés támogatása
- [ ] Web dashboard a valós idejű monitoring-hoz
- [ ] Backtesting modul
- [ ] Docker konténerizáció VPS deployment-hez

---

## 📄 Licenc

MIT License – szabadon felhasználható, módosítható és terjeszthető, a forrás megjelölésével.

---

*Utolsó frissítés: v11.6 – Auditált időkezelés, Transformer architektúra, teljes cooldown rendszer*
