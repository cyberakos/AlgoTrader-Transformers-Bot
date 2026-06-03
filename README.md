# 🤖 FTMO & Funding Pips Transformer Scalper Bot (v12.4)
### Self-Learning AI Trading Bot | Transformer Architecture | XAUUSD M15

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![MetaTrader5](https://img.shields.io/badge/MetaTrader-5-green)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen)

---

## 📌 Összefoglalás

Ez egy teljesen automatizált, intézményi szintű kockázatkezeléssel megerősített mesterséges intelligencia alapú kereskedési rendszer, amely **XAUUSD (arany/dollár)** páron, **M15-ös timeframe-en** működik MetaTrader 5 platformon. A bot egy **Self-Attention Transformer neurális hálót** használ a piaci irány előrejelzésére, amelyet egy hibrid EMA50-es trendszűrővel, valamint egy fejlett gazdasági hírszűrővel kombinál.

A projekt fő célja: **FTMO, Funding Pips és hasonló prop trading kihívások** kíméletlen, szabálykövető, emberi beavatkozástól mentes teljesítése és a vizsgaszámlák hosszú távú védelme.

---

## ⚙️ Főbb jellemzők

### 🧠 AI Motor
- **Transformer Encoder architektúra** (Multi-Head Self-Attention)
- Kettős encoder réteg (64 fej → 32 fej)
- Bináris osztályozás: TP elérés valószínűsége az elkövetkező 12 gyertyán (3 óra)
- **24 óránkénti automatikus újratanítás** a legfrissebb piaci adatokon (~3400 bar / ~35 nap adatsor)
- Csak szabad (pozíció nélküli) állapotban tanít – nem blokkolja az aktív kereskedést

### 📊 Belépési logika
- **70%-os AI küszöb** (Long és Short irányban egyaránt – `LONG_THRESHOLD = 0.70`, `SHORT_THRESHOLD = 0.70`)
- **Hibrid trendszűrő**: belépés csak akkor, ha az AI iránya egyezik az M15 EMA50 által mutatott főtrenddel
- Spread szűrő: maximum 80 pont (XAUUSD-re optimalizált)
- Egy kötés per 15 perces gyertya szabály (Nem engedi a pozícióhalmozást)

### 🛡️ Kockázatkezelés és Éjfél/Hétvége Védelmek
- **15 perces XML Cache Védelem:** A gazdasági naptár letöltése **15 perces gyorsítótárral (TTL)** fut. Ez megvédi a VPS IP-címét a túlterhelési kitiltástól, miközben napközben is leköveti a váratlan híreket vagy időpont-módosításokat. Kapcsolati hiba esetén a Hard Fallback automatikusan zárolja a belépést.
- **USD Hírszűrő Kapuzárás (-60 min):** Piros USD hír előtt 60 perccel a belépési kapu lezár. A fiatal (<5h) pozíciókra Profit-Lock SL vagy Break-Even kerül, majd a hír előtt 15 perccel a Satufék piaci áron lezárja őket. Az öreg (≥5h) pozíciók, ha már Break-Evenben vannak, átengedésre kerülnek a híren.
- **Hétköznapi Napvégi Védelem (Hétfő – Csütörtök):**
  * **22:30 (Terminál idő):** A belépési kapu lezár, új trade nem nyílhat. A már bent lévő pozíciók menedzsmentje (Risk Lock, BE) zavartalanul tovább pörög.
  * **23:30 (Terminál idő):** **Daily Hard Close.** Minden nyitott pozíció kötelezően bezárul. Ez garantálja, hogy a számla teljesen üresen menjen át a bankközi rolloveren, kikerülve a táguló spreadet és megvédve a másnapi **Daily Drawdown (Napi limit)** újraszámolást.
- **Péntek Esti Hétvégi Vészfék:**
  * **22:45 (Terminál idő):** **Soft Close fázis.** Új pozíció tiltva, a meglévő profitos trade-ek azonnali mentése és lezárása.
  * **23:30 (Terminál idő):** **Friday Hard Close.** Minden robot pozíció kíméletlenül lezárul piaci áron a hétvégi zárás előtt.
- **50% Risk Lock:** Ha az ár eléri az 1:1 RRR szintet, a Stop Loss automatikusan az eredeti kockázat 50%-ára csökken, biztosítva a részleges profitvédelmet.
- **FTMO Bulldózer (Napi veszteséglimit):** -$400 napi szoftveres határ. Túllépéskor vészhelyzeti loop zárja le az összes pozíciót (max. 10 próbálkozás), megvédve a számlát a kizárástól.
- **Dinamikus cooldown rendszer:** Minden normál zárás (TP/SL) után 1 óra kötelező pihenő. (Hírzárás esetén nincs cooldown).

### 📱 Monitoring és értesítések (Spam-szűrt verzió)
- **1 Órás AI Monitor jelentés:** Ha nincs pozíció, a bot a háttérben pörög, de a telefont csak 60 percenként értesíti a Pushoveren keresztül.
- **Fix Cooldown értesítés:** A korábbi 15 perces visszaszámláló push üzenetek törölve lettek. A trade lezárásakor a bot **egyetlen összefoglaló Push értesítést** küld a Cooldown pontos kezdetéről és végéről (Fix mettől-meddig formátum).
- **Azonnali riasztás:** Pozíciónyitás, Hard Close vágások, Risk Lock aktiválás, vészfék, és kritikus hibák esetén azonnal üzenetet küld.
- **5 percenkénti CMD konzol napló** a VPS terhelés csökkentésére.
- Teljes **CSV adatnapló** minden eseményről (`FTMO_Bot_Aktiv_Log_2026.csv`).

---
## 📁 Fájlstruktúra
```
ftmo-scalper-bot/
│
├── Transformers.py               # Fő bot fájl (v12.4 verzió)
├── FTMO_Bot_Aktiv_Log_2026.csv   # Automatikusan generált pontosvesszős kereskedési napló
├── requirements.txt              # Python függőségek
└── README.md                     # Ez a fájl
```
---
## 🚀 Telepítés és indítás

### 1. Előfeltételek
- Python 3.10 vagy újabb
- MetaTrader 5 terminál (futó állapotban, bejelentkezve és az `XAUUSD` szimbólum láthatóra állítva)
- Aktív MT5 számla (demo vagy live, Funding Pips / FTMO brókeridő-szinkronnal)

### 2. Függőségek telepítése
```bash
pip install MetaTrader5 tensorflow scikit-learn pandas numpy requests
```
###3. Konfiguráció
A Transformers.py tetején lévő konstansok szerkesztésével konfigurálható:
```
PUSHOVER_USER_KEY  = "ura66igt3cfbwudqkt461id4rzu7jn" 
PUSHOVER_API_TOKEN = "a4p5a7myrkuyhumk1dg41hicmjr37d" 
MT5_SYMBOL         = "XAUUSD" 
LONG_THRESHOLD     = 0.70     # Módosítva v12.0+
SHORT_THRESHOLD    = 0.70     # Módosítva v12.0+
MAX_DAILY_LOSS     = 400.0    # Kőkemény szoftveres napi korlát ($)
MAX_SPREAD_POINTS  = 80
```
### 4. Bot indítása
```
python Transformers.py
```
📈 Kereskedési logika – döntési fa
```
Minden hurokfutáskor (másodperces tick alapon):
│
├── Hétvége? → Szünetelés (Szombat/Vasárnap)
├── FTMO limit túllépve? (Floating + Realizált <= -400$) → Bulldózer kényszerzárás + leállás éjfélig
├── MT5 kapcsolat hiba? → Újrapróbálás 5 másodperc múlva
│
├── 1. VÉDELEM: Hétköznapi napvégi szűrés (Hétfő - Csütörtök)
│   ├── Idő >= 23:30 (Terminál idő) → DAILY HARD CLOSE (Minden pozi zár piacról) → 'DAILY_HARD_CLOSE' mód
│   └── Idő >= 22:30 (Terminál idő) → Pozíció van? → Menedzsment fut tovább | Pozíció nincs? → 'DAILY_BLOCK_ENTRY' (Új nyitás tiltva)
│
├── 2. VÉDELEM: Péntek esti hétvégi szűrés (Péntek)
│   ├── Idő >= 23:30 (Terminál idő) → FRIDAY HARD CLOSE (Minden pozi zár piacról) → 'HARD_CLOSE' mód
│   └── Idő >= 22:45 (Terminál idő) → Profitos pozíciók mentése (Soft Close) | Pozíció nincs? → 'SOFT_CLOSE' (Új nyitás tiltva)
│
├── VAN NYITOTT POZÍCIÓ?
│   ├── 60 percen belüli Piros USD Hír? → manage_open_position_near_news() hírkezelő állapotgép futtatása
│   │   ├── Fiatal pozíció hír előtt 15 perccel? → Satufék piaci zárás
│   │   └── Öreg pozíció hír előtt 15 perccel? → Break-Even aktív? → Átengedve | Veszteséges? → Szelektív vészfék zárás
│   ├── Eredeti SL rögzítése a memóriába (első észleléskor)
│   └── 1:1 RRR elérve a piacról? → 50% Risk Lock aktiválása (SL rántás az eredeti kockázat felére)
│
└── NINCS NYITOTT POZÍCIÓ?
    ├── Cooldown aktív? (Zárás óta eltelt < 1 óra) → Passzív várakozás (Nincs push spamelés)
    ├── Hírszűrő belépési kapu ellenőrzés (is_news_entry_blocked) → Piros USD hír ±60 perc tartományban? → Belépés tiltva
    ├── Gyertyában már volt kötés? (utolso_kötés_gyertya_ideje == jelenlegi gyertya) → Új nyitás letiltva
    ├── Transformer AI jóslat lekérése (LOOKBACK=24, M15 live adatok)
    │   ├── Órás AI Monitor push küldése (Fixen 60 percenként egyszer, ha nincs pozi)
    │   ├── AI Long >= 70% ÉS EMA50 Trend LONG ÉS Új nyitás engedélyezve ÉS Spread OK? → LONG POZÍCIÓ NYITÁS
    │   └── AI Short >= 70% ÉS EMA50 Trend SHORT ÉS Új nyitás engedélyezve ÉS Spread OK? → SHORT POZÍCIÓ NYITÁS
    └── Ciklus alvás (15 másodperc)
```
## 📊 CSV Napló struktúra

A bot minden éles piaci eseményt rögzít a `FTMO_Bot_Aktiv_Log_2026.csv` fájlban, pontosvesszővel (`;`) elválasztott formátumban:

| Oszlop | Leírás |
| :--- | :--- |
| **Dátum** | Az esemény napja (ÉÉÉÉ-HH-NN) |
| **Idő** | Az esemény pontos helyi időpontja (ÓÓ:PP:MP) |
| **Esemény** | A piaci akció típusa (`TRADE_OPEN`, `TRADE_CLOSE_PROFIT`, `TRADE_CLOSE_LOSS`, `50%_RISK_LOCKED`, `NEWS_MARKET_CLOSE`) |
| **Ticket_ID** | A MetaTrader 5 pozíció egyedi, bróker által kiosztott azonosító száma |
| **Árfolyam** | A tranzakció nyitó vagy záró piaci árfolyama |
| **Lot_Méret** | Az alkalmazott kötésméret (a tesztfázisban fixen `0.06`) |
| **SL_Ár** | Az aktuális vagy a módosított Stop Loss szint értéke |
| **TP_Ár** | Az elhelyezett Take Profit szint értéke |
| **AI_Long_%** | A Transformer háló által számolt vételi valószínűség a belépés másodpercében |
| **AI_Short_%** | A Transformer háló által számolt eladási valószínűség a belépés másodpercében |
| **Trend_Irány** | Az M15 EMA50 alapján számolt hibrid főtrend (`LONG`, `SHORT` vagy `NEUTRAL`) |
| **Spread_Pont** | Az aktuális bróker spread a tranzakció pillanatában (pontokban mérve) |
| **ATR_Érték** | A nyitáskori ATR(14) volatilitási mérőszám az elmozdulás becsléséhez |
| **Gyertya_Volumen** | Az adott 15 perces gyertya belső tick volumene a belépéskor |
| **Egyenleg_\$** | Az aktuális realizált számlaegyenleg az esemény után |
| **Napi_PnL_\$** | Az adott napon addig realizált nettó eredmény dollárban (swap és jutalék levonva) |
| **Megjegyzés** | Részletes kiegészítő adatok (pl. zárás pontos oka, hírszűrő fázis megnevezése) |

## 🔧 Technikai részletek
AI Modell architektúra
Input: 24 × 6 (LOOKBACK × features)

Features: open, high, low, close, volume, ATR(14)

Transformer Encoder #1: head_size=64, num_heads=4, ff_dim=64

Transformer Encoder #2: head_size=32, num_heads=2, ff_dim=32

Flatten → Dense(32, ReLU) → Dropout(0.1) → Dense(1, Sigmoid)

Output: Keletkező Long valószínűség [0.0 – 1.0] tartományban. (Short esély = 1.0 - Long esély)

Kockázati szintek (ATR-alapú RRR)
SL távolság = ATR(14) × 1.3

TP távolság = ATR(14) × 2.1

Matematikai RRR arány = 1 : 1.615

50% Risk Lock aktiválási szint: nyitóár ± (SL távolság × 1.0)

Új módosított SL szint: nyitóár ∓ (SL távolság × 0.5)

## ⚠️ Fontos figyelmeztetések
KOCKÁZATI NYILATKOZAT: Ez a szoftver kizárólag oktatási, kutatási és egyéni fejlesztési célokat szolgál. Az automatizált nagyfrekvenciás kereskedés rendkívül magas anyagi kockázattal jár. A múltbeli szimulált teljesítmény nem jelent garanciát a jövőbeli éles eredményekre. A szoftver használatából vagy esetleges logikai hibáiból eredő tőkecsökkenésért és számlabukásokért a fejlesztő semmilyen felelősséget nem vállal.

A botot éles prop firm vizsgán való futtatás előtt mindig legalább 2-4 hétig teszteld demo környezetben.

A Pushover API tokeneket és felhasználói kulcsokat szigorúan tilos publikus vagy megosztott GitHub repository-ba feltölteni. (Használj környezeti változókat vagy tartsd lokálisan a kódot).

A Funding Pips és az FTMO hírkereskedési, illetve rollover szabályzatai időszakosan változhatnak – a bot konstansait mindig az aktuális prop cég feltételeihez kell igazítani.

