"""
Crypto Bot - Analyse technique + Fibonacci + Alertes
Version améliorée : score de confluence multi-indicateurs, gestion des limites
d'API, sécurité des identifiants, et Fibonacci calculé sur un swing réel.

Lancement local :
    pip install -r requirements.txt
    streamlit run crypto_bot_streamlit.py
"""

import streamlit as st
import requests
import pandas as pd
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
import time
from datetime import datetime
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os

# ===================== CONFIGURATION =====================
st.set_page_config(page_title="Crypto Bot - Analyse & Alertes", layout="wide")

# Les secrets ne doivent JAMAIS être écrits en dur dans le code.
# Sur Streamlit Cloud : Settings > Secrets, format TOML :
#   EMAIL_FROM = "toi@gmail.com"
#   EMAIL_TO = "toi@gmail.com"
#   EMAIL_PASSWORD = "xxxx xxxx xxxx xxxx"   # mot de passe d'application Gmail, pas ton mot de passe normal
EMAIL_FROM = st.secrets.get("EMAIL_FROM", "")
EMAIL_TO = st.secrets.get("EMAIL_TO", "")
EMAIL_PASSWORD = st.secrets.get("EMAIL_PASSWORD", "")
EMAIL_CONFIGURED = bool(EMAIL_FROM and EMAIL_TO and EMAIL_PASSWORD)

RSI_PERIOD = 14
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30
FIB_PROXIMITY = 0.015  # 1.5%
SCAN_LIMIT = 20         # nombre de coins scannés par run (au lieu de 50 -> évite le rate-limit gratuit)
REQUEST_PAUSE = 1.3     # secondes entre appels API historiques (CoinGecko free ~10-30/min)

CHART_DIR = "charts"
os.makedirs(CHART_DIR, exist_ok=True)


# ===================== DONNÉES =====================
@st.cache_data(ttl=60)
def get_top_coins(limit=50):
    url = (
        "https://api.coingecko.com/api/v3/coins/markets"
        f"?vs_currency=usd&order=market_cap_desc&per_page={limit}&page=1"
    )
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Erreur API CoinGecko (liste des coins) : {e}")
        return []


def get_historical_data(coin_id, days=30, retries=2):
    url = (
        f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart"
        f"?vs_currency=usd&days={days}"
    )
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, timeout=10)
            if r.status_code == 429:
                time.sleep(3 * (attempt + 1))  # backoff progressif
                continue
            r.raise_for_status()
            data = r.json()
            prices = pd.DataFrame(data["prices"], columns=["timestamp", "price"])
            prices["timestamp"] = pd.to_datetime(prices["timestamp"], unit="ms")
            return prices
        except Exception:
            time.sleep(1)
    return pd.DataFrame()


# ===================== INDICATEURS =====================
def calculate_fib_levels(series):
    """
    Calcule les niveaux de Fibonacci sur le dernier swing significatif
    (du plus bas au plus haut le plus récent dans les 30 jours), plutôt
    que sur le min/max brut de toute la période -- plus représentatif
    d'un vrai retracement en cours.
    """
    recent = series.tail(60)  # ~ derniers 60 points (30j en données ~horaires/2)
    high_idx = recent.idxmax()
    low_idx = recent.idxmin()
    high = recent[high_idx]
    low = recent[low_idx]
    diff = high - low
    if diff == 0:
        return {}
    uptrend = high_idx > low_idx  # le plus haut est venu après le plus bas
    if uptrend:
        levels = {
            "0%": low, "23.6%": low + 0.236 * diff, "38.2%": low + 0.382 * diff,
            "50%": low + 0.5 * diff, "61.8%": low + 0.618 * diff,
            "78.6%": low + 0.786 * diff, "100%": high,
        }
    else:
        levels = {
            "0%": high, "23.6%": high - 0.236 * diff, "38.2%": high - 0.382 * diff,
            "50%": high - 0.5 * diff, "61.8%": high - 0.618 * diff,
            "78.6%": high - 0.786 * diff, "100%": low,
        }
    return levels


def analyze_coin(coin_data, historical):
    """
    Score de confluence : chaque indicateur vote +1 / -1 / 0.
    Un signal fort nécessite l'accord de plusieurs indicateurs,
    pas un seul critère isolé comme dans la version précédente.
    """
    symbol = coin_data["symbol"].upper()
    price = coin_data.get("current_price")
    change_24h = coin_data.get("price_change_percentage_24h", 0) or 0

    if historical.empty or len(historical) < RSI_PERIOD + 5:
        return None

    closes = historical["price"]
    votes = []

    # RSI
    rsi_val = RSIIndicator(closes, window=RSI_PERIOD).rsi().iloc[-1]
    if pd.notna(rsi_val):
        if rsi_val < RSI_OVERSOLD:
            votes.append((1, f"RSI {rsi_val:.1f} — survente"))
        elif rsi_val > RSI_OVERBOUGHT:
            votes.append((-1, f"RSI {rsi_val:.1f} — surachat"))
        else:
            votes.append((0, f"RSI {rsi_val:.1f} — neutre"))
    else:
        rsi_val = None

    # MACD
    macd_ind = MACD(closes)
    hist = macd_ind.macd_diff()
    if len(hist.dropna()) >= 2:
        h_last, h_prev = hist.iloc[-1], hist.iloc[-2]
        if h_last > 0 and h_prev <= 0:
            votes.append((1, "MACD — croisement haussier"))
        elif h_last < 0 and h_prev >= 0:
            votes.append((-1, "MACD — croisement baissier"))
        elif h_last > 0:
            votes.append((1, "MACD — momentum haussier"))
        else:
            votes.append((-1, "MACD — momentum baissier"))

    # Moyennes mobiles 10/30
    if len(closes) >= 30:
        sma_fast = SMAIndicator(closes, window=10).sma_indicator().iloc[-1]
        sma_slow = SMAIndicator(closes, window=30).sma_indicator().iloc[-1]
        if pd.notna(sma_fast) and pd.notna(sma_slow):
            if sma_fast > sma_slow:
                votes.append((1, "MA10 > MA30 — tendance haussière"))
            else:
                votes.append((-1, "MA10 < MA30 — tendance baissière"))

    # Variation 24h (signal faible seul, mais contribue au score)
    if change_24h > 5:
        votes.append((1, f"Variation 24h {change_24h:.1f}%"))
    elif change_24h < -5:
        votes.append((-1, f"Variation 24h {change_24h:.1f}%"))
    else:
        votes.append((0, f"Variation 24h {change_24h:.1f}%"))

    # Fibonacci — proximité d'un niveau clé
    fib_levels = calculate_fib_levels(closes)
    fib_note = ""
    for level, fib_price in fib_levels.items():
        if fib_price and abs(price - fib_price) / price < FIB_PROXIMITY:
            fib_note = f"Proche du niveau Fib {level} ({fib_price:.4f} USD)"
            if level in ("61.8%", "50%", "38.2%"):
                votes.append((1 if price >= fib_price else -1, fib_note))
            break

    bull = sum(1 for v, _ in votes if v == 1)
    bear = sum(1 for v, _ in votes if v == -1)
    total = len(votes)
    score = round(((bull - bear) / total) * 100) if total else 0

    verdict = "NEUTRE"
    if score >= 40:
        verdict = "ACHAT"
    elif score <= -40:
        verdict = "VENTE"

    if verdict == "NEUTRE":
        return None  # on ne remonte que les signaux exploitables

    strength = "Forte" if abs(score) >= 70 else "Modérée"

    return {
        "symbol": symbol,
        "price": price,
        "change_24h": change_24h,
        "rsi": rsi_val,
        "verdict": verdict,
        "score": score,
        "strength": strength,
        "votes": votes,
        "fib_levels": fib_levels,
        "fib_note": fib_note,
        "historical": historical,
    }


def generate_graph(coin_id, result):
    historical = result["historical"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(historical["timestamp"], historical["price"], color="#3b82f6", linewidth=1.4, label="Prix")

    for level, value in result["fib_levels"].items():
        ax.axhline(y=value, color="#999", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.text(historical["timestamp"].iloc[0], value, f" {level}", fontsize=7, color="#777", va="bottom")

    ax.set_title(f"{result['symbol']} — 30 jours — Fibonacci")
    ax.set_xlabel("Date")
    ax.set_ylabel("Prix (USD)")
    ax.grid(alpha=0.2)
    fig.tight_layout()

    filename = os.path.join(CHART_DIR, f"{coin_id}_chart.png")
    fig.savefig(filename, dpi=110)
    plt.close(fig)
    return filename


def send_email_alert(subject, body):
    if not EMAIL_CONFIGURED:
        return False, "Email non configuré (voir Streamlit Secrets)."
    try:
        msg = MIMEMultipart()
        msg["From"] = EMAIL_FROM
        msg["To"] = EMAIL_TO
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587, timeout=10)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        server.quit()
        return True, "Email envoyé."
    except Exception as e:
        return False, f"Échec envoi email : {e}"


# ===================== INTERFACE =====================
st.title("🚀 Crypto Bot — Analyse technique & alertes")
st.caption(
    "Signaux basés sur la confluence de plusieurs indicateurs (RSI, MACD, "
    "moyennes mobiles, Fibonacci, variation 24h). Ce n'est pas un conseil "
    "financier — le score mesure l'accord entre indicateurs, pas une "
    "probabilité de gain réelle. Décide toujours toi-même."
)

if not EMAIL_CONFIGURED:
    st.warning(
        "Alertes email désactivées : ajoute EMAIL_FROM, EMAIL_TO et EMAIL_PASSWORD "
        "dans les Secrets de ton app (Streamlit Cloud → Settings → Secrets), avec un "
        "**mot de passe d'application** Gmail — jamais ton mot de passe principal."
    )

col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    manual = st.text_input("Ajouter un coin manuellement (id CoinGecko, ex: bitcoin, solana)")
with col2:
    scan_limit = st.number_input("Coins à scanner", min_value=5, max_value=50, value=SCAN_LIMIT, step=5)
with col3:
    send_emails = st.checkbox("Envoyer les alertes par email", value=False, disabled=not EMAIL_CONFIGURED)

if "manual_coins" not in st.session_state:
    st.session_state.manual_coins = []

if st.button("Ajouter ce coin") and manual:
    coin_id = manual.lower().strip()
    if coin_id and coin_id not in st.session_state.manual_coins:
        st.session_state.manual_coins.append(coin_id)
        st.success(f"{coin_id} ajouté à la liste manuelle.")

if st.session_state.manual_coins:
    st.info("Coins manuels suivis : " + ", ".join(st.session_state.manual_coins))

run_scan = st.button("🔄 Lancer le scan", type="primary")

if run_scan:
    market_data = get_top_coins(limit=int(scan_limit))
    ids_seen = {c["id"] for c in market_data}

    # Ajoute les coins manuels absents du top scanné
    for extra_id in st.session_state.manual_coins:
        if extra_id not in ids_seen:
            single = requests.get(
                f"https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd&ids={extra_id}",
                timeout=10,
            )
            if single.ok and single.json():
                market_data.extend(single.json())

    results = []
    progress = st.progress(0, text="Analyse en cours…")
    total = len(market_data)

    for i, coin in enumerate(market_data):
        historical = get_historical_data(coin["id"])
        result = analyze_coin(coin, historical)
        if result:
            results.append((coin["id"], result))
        progress.progress((i + 1) / total, text=f"Analyse {coin['symbol'].upper()} ({i+1}/{total})")
        time.sleep(REQUEST_PAUSE)  # respecte le rate-limit gratuit CoinGecko

    progress.empty()

    if not results:
        st.info("Aucun signal fort (ACHAT/VENTE) détecté sur ce scan. Réessaie plus tard ou élargis le nombre de coins scannés.")
    else:
        st.subheader(f"🚨 {len(results)} signal(aux) détecté(s)")

        # Tri par force du signal décroissante
        results.sort(key=lambda r: abs(r[1]["score"]), reverse=True)

        email_lines = []
        for coin_id, result in results:
            badge_color = "#0d3b2e" if result["verdict"] == "ACHAT" else "#3b0d16"
            text_color = "#4ade80" if result["verdict"] == "ACHAT" else "#f87171"

            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                with c1:
                    st.markdown(
                        f"### {result['symbol']} — "
                        f"<span style='color:{text_color}'>{result['verdict']}</span> "
                        f"({result['strength']}, score {result['score']:+d})",
                        unsafe_allow_html=True,
                    )
                    st.write(f"Prix actuel : **{result['price']:.4f} USD** · 24h : {result['change_24h']:+.2f}%")
                    if result["fib_note"]:
                        st.write(f"📐 {result['fib_note']}")
                    with st.expander("Détail des indicateurs"):
                        for v, note in result["votes"]:
                            icon = "▲" if v == 1 else "▼" if v == -1 else "—"
                            st.write(f"{icon} {note}")
                with c2:
                    graph_path = generate_graph(coin_id, result)
                    st.image(graph_path)

            email_lines.append(
                f"{result['symbol']} : {result['verdict']} ({result['strength']}, score {result['score']:+d}) "
                f"— {result['price']:.4f} USD, 24h {result['change_24h']:+.2f}%"
            )

        if send_emails and EMAIL_CONFIGURED:
            ok, msg = send_email_alert("🚨 Alertes Crypto Bot", "\n".join(email_lines))
            (st.success if ok else st.error)(msg)

st.caption(f"Dernier scan : {datetime.now().strftime('%H:%M:%S')}")
