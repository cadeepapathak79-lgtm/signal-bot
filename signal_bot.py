"""
Big Player + SMC Signal Bot v2 (free)
- Entry: 15m candle pe signal (sweep + FVG + structure break + volume + footprint)
- Confirmation: bade timeframe (1H, 4H, 1D, 1W, 1M) ka trend signal ki direction me ho
- Data: Yahoo Finance (yfinance), Alert: Telegram

Commands:
  python signal_bot.py            -> signals check karo aur Telegram pe bhejo
  python signal_bot.py --test     -> Telegram test message bhejo
  python signal_bot.py --history  -> purane signal ginti + abhi ka bade timeframe bias
"""
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ===================== SETTINGS (yahan badlo) =====================
SYMBOLS = {
    "Bitcoin": "BTC-USD",
    "Gold": "GC=F",
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
}
INTERVAL = "15m"          # entry timeframe
PERIOD = "14d"            # 15m ka kitna purana data lena hai
MODE = os.getenv("MODE", "Balanced")   # Strict / Balanced / Loose
COOLDOWN = 5              # ek signal ke baad itne bars tak doosra nahi
VOL_LEN = 20
VOL_MULT = 2.0            # forex/gold me kam alert aaye to 1.5 karo
ATR_LEN = 14
SWING = 5
SWEEP_LOOK = 20
CONF_WINDOW = 10
FVG_WINDOW = 5
FVG_MIN_ATR = 0.1
FP_WINDOW = 10

# ---- Bade timeframe confirmation ----
HTF_LIST = ["1h", "4h", "1d", "1wk", "1mo"]   # 1h, 4h, daily, weekly, monthly
MIN_HTF_ALIGN = 3         # 5 me se kam se kam itne timeframe signal ki direction me ho
MUST_ALIGN = []           # jaise ["4h"] likho to 4H ka align hona zaroori hoga
HTF_SWING = 3             # bade timeframe pe swing ki length

# ---- Late alert se bachav ----
MAX_AGE_BARS = 6          # GitHub schedule late chalta hai, isliye last 6 bars dekho
LATE_R = 0.5              # price entry se SL-doori ke aadhe se zyada bhaag gaya to skip

STATE_FILE = "state.json"
IST = timezone(timedelta(hours=5, minutes=30))
# ==================================================================

INTERVAL_MIN = int("".join(ch for ch in INTERVAL if ch.isdigit()))

HTF_CFG = {   # timeframe: (yahoo interval, period)
    "1h": ("60m", "60d"),
    "4h": ("60m", "60d"),     # 1h data se 4h banta hai
    "1d": ("1d", "3y"),
    "1wk": ("1wk", "10y"),
    "1mo": ("1mo", "10y"),
}
HTF_DELTA = {
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
    "1wk": timedelta(days=7),
    "1mo": timedelta(days=31),
}
HTF_LABEL = {"1h": "1H", "4h": "4H", "1d": "1D", "1wk": "1W", "1mo": "1M"}
EMOJI = {1: "🟢", -1: "🔴", 0: "⚪"}


def drop_forming(df, delta):
    """Chal rahi (adhoori) candle hata do."""
    if df is None or df.empty:
        return df
    last = df.index[-1]
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    if last + delta > pd.Timestamp.now(tz="UTC"):
        return df.iloc[:-1]
    return df


def clean(df):
    if df is None or df.empty:
        return None
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna()


def get_data(ticker):
    df = clean(yf.Ticker(ticker).history(period=PERIOD, interval=INTERVAL))
    if df is None:
        return None, False
    df = drop_forming(df, timedelta(minutes=INTERVAL_MIN))
    proxy = False
    if df["Volume"].sum() == 0:
        # Forex me volume nahi milta -> candle range ko volume ki jagah use karo
        df["Volume"] = df["High"] - df["Low"]
        proxy = True
    return df, proxy


# ===================== BADE TIMEFRAME TREND =====================
def structure_trend(df, swing=HTF_SWING):
    """+1 = bullish structure, -1 = bearish structure, 0 = pata nahi."""
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    last_sh = last_sl = None
    trend = 0
    for i in range(len(df)):
        if i >= 2 * swing:
            j = i - swing
            if h[j] == h[j - swing:i + 1].max() and h[j] > h[j - swing:j].max():
                last_sh = h[j]
            if l[j] == l[j - swing:i + 1].min() and l[j] < l[j - swing:j].min():
                last_sl = l[j]
        if last_sh is not None and c[i] > last_sh:
            trend = 1
        elif last_sl is not None and c[i] < last_sl:
            trend = -1
    return trend


def get_htf_bias(ticker):
    out = {}
    cache = {}
    for tf in HTF_LIST:
        try:
            interval, period = HTF_CFG[tf]
            if interval not in cache:
                cache[interval] = clean(yf.Ticker(ticker).history(period=period, interval=interval))
            df = cache[interval]
            if df is None:
                out[tf] = 0
                continue
            if tf == "4h":
                df = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min",
                                            "Close": "last", "Volume": "sum"}).dropna()
            df = drop_forming(df, HTF_DELTA[tf])
            out[tf] = structure_trend(df) if len(df) >= 2 * HTF_SWING + 5 else 0
        except Exception as e:
            print(f"  {ticker} {tf} bias error -> {e}")
            out[tf] = 0
    return out


def bias_text(bias):
    return " | ".join(f"{HTF_LABEL[tf]} {EMOJI[bias.get(tf, 0)]}" for tf in HTF_LIST)


# ===================== 15m ENTRY SIGNAL =====================
def find_signals(df):
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    v = df["Volume"].values.astype(float)
    n = len(df)

    vs = pd.Series(v)
    avgv = vs.rolling(VOL_LEN).mean().values
    sma5 = vs.rolling(5).mean().values
    prev_c = np.r_[np.nan, c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).ewm(alpha=1 / ATR_LEN, adjust=False).mean().values

    min_score = {"Strict": 4, "Balanced": 3, "Loose": 2}.get(MODE, 3)

    last_sh = last_sl = None
    trend = 0
    NEG = -999
    last_fp_buy = last_fp_sell = NEG
    last_bsweep = last_ssweep = NEG
    last_bfvg = last_sfvg = NEG
    last_sig = NEG
    out = []
    start = max(VOL_LEN, SWEEP_LOOK, 2 * SWING) + 2

    for i in range(n):
        prev_sh, prev_sl = last_sh, last_sl

        # ---- swing points (pivot) ----
        if i >= 2 * SWING:
            j = i - SWING
            win_h = h[j - SWING:i + 1]
            win_l = l[j - SWING:i + 1]
            if h[j] == win_h.max() and h[j] > h[j - SWING:j].max():
                last_sh = h[j]
            if l[j] == win_l.min() and l[j] < l[j - SWING:j].min():
                last_sl = l[j]

        if i < start or np.isnan(avgv[i]) or np.isnan(sma5[i - 1]):
            continue

        body = abs(c[i] - o[i])
        rng = h[i] - l[i]
        spike = v[i] > avgv[i] * VOL_MULT

        # ---- footprint ----
        inst_buy = spike and c[i] > o[i] and body > atr[i] * 0.8 and c[i] > h[i] - rng * 0.25
        inst_sell = spike and c[i] < o[i] and body > atr[i] * 0.8 and c[i] < l[i] + rng * 0.25
        hi10 = h[i - 10:i].max()
        lo10 = l[i - 10:i].min()
        tight = (hi10 - lo10) < atr[i] * 3
        dry = sma5[i - 1] < avgv[i] * 0.7
        dry_up_break = tight and dry and spike and c[i] > hi10
        dry_dn_break = tight and dry and spike and c[i] < lo10
        if inst_buy or dry_up_break:
            last_fp_buy = i
        if inst_sell or dry_dn_break:
            last_fp_sell = i

        # ---- liquidity sweep ----
        low_lvl = l[i - SWEEP_LOOK:i].min()
        high_lvl = h[i - SWEEP_LOOK:i].max()
        bull_sweep = (last_sl is not None and l[i] < last_sl and c[i] > last_sl) or \
                     (l[i] < low_lvl and c[i] > low_lvl)
        bear_sweep = (last_sh is not None and h[i] > last_sh and c[i] < last_sh) or \
                     (h[i] > high_lvl and c[i] < high_lvl)
        if bull_sweep:
            last_bsweep = i
        if bear_sweep:
            last_ssweep = i

        # ---- market structure break ----
        bull_break = (last_sh is not None and prev_sh is not None
                      and c[i] > last_sh and c[i - 1] <= prev_sh)
        bear_break = (last_sl is not None and prev_sl is not None
                      and c[i] < last_sl and c[i - 1] >= prev_sl)
        bull_choch = bull_break and trend == -1
        bear_choch = bear_break and trend == 1
        if bull_break:
            trend = 1
        if bear_break:
            trend = -1

        # ---- FVG ----
        if l[i] > h[i - 2] and (l[i] - h[i - 2]) > atr[i] * FVG_MIN_ATR:
            last_bfvg = i
        if h[i] < l[i - 2] and (l[i - 2] - h[i]) > atr[i] * FVG_MIN_ATR:
            last_sfvg = i

        # ---- volume confirmation ----
        vol_conf = v[i - 2:i + 1].max() > avgv[i] * VOL_MULT

        # ---- score ----
        buy_score = int(i - last_bsweep <= CONF_WINDOW) + int(i - last_bfvg <= FVG_WINDOW) \
            + int(vol_conf) + int(i - last_fp_buy <= FP_WINDOW)
        sell_score = int(i - last_ssweep <= CONF_WINDOW) + int(i - last_sfvg <= FVG_WINDOW) \
            + int(vol_conf) + int(i - last_fp_sell <= FP_WINDOW)

        cool = (i - last_sig) >= COOLDOWN
        buy = bull_break and buy_score >= min_score and cool
        sell = bear_break and sell_score >= min_score and cool and not buy

        if buy or sell:
            last_sig = i
            if buy:
                sl = l[max(0, i - CONF_WINDOW + 1):i + 1].min()
                out.append(dict(i=i, time=df.index[i], side="BUY", score=buy_score,
                                kind="CHoCH" if bull_choch else "BOS", price=c[i], sl=sl))
            else:
                sl = h[max(0, i - CONF_WINDOW + 1):i + 1].max()
                out.append(dict(i=i, time=df.index[i], side="SELL", score=sell_score,
                                kind="CHoCH" if bear_choch else "BOS", price=c[i], sl=sl))
    return out


def still_valid(df, s):
    """Signal late pahunchne par check: SL toot gaya ya price bahut bhaag gaya?"""
    i = s["i"]
    risk = abs(s["price"] - s["sl"])
    if risk <= 0:
        return False, "SL doori zero"
    lows = df["Low"].values[i + 1:]
    highs = df["High"].values[i + 1:]
    cur = df["Close"].values[-1]
    if s["side"] == "BUY":
        if len(lows) and lows.min() <= s["sl"]:
            return False, "SL pehle hi toot gaya"
        if cur - s["price"] > LATE_R * risk:
            return False, "price entry se aage nikal gaya"
    else:
        if len(highs) and highs.max() >= s["sl"]:
            return False, "SL pehle hi toot gaya"
        if s["price"] - cur > LATE_R * risk:
            return False, "price entry se aage nikal gaya"
    return True, ""


# ===================== MESSAGE / TELEGRAM =====================
def fmt(x):
    if x < 10:
        return f"{x:.5f}"
    if x < 500:
        return f"{x:.3f}"
    return f"{x:,.2f}"


def build_message(name, ticker, s, proxy, bias, aligned):
    risk = abs(s["price"] - s["sl"])
    tp = s["price"] + 2 * risk if s["side"] == "BUY" else s["price"] - 2 * risk
    icon = "🟢" if s["side"] == "BUY" else "🔴"
    t = s["time"].astimezone(IST).strftime("%d %b, %I:%M %p IST")
    close_time = s["time"].to_pydatetime() + timedelta(minutes=INTERVAL_MIN)
    age = int((datetime.now(timezone.utc) - close_time).total_seconds() // 60)
    msg = (
        f"{icon} {s['side']} | {name} ({ticker})\n"
        f"Entry TF: {INTERVAL} | Score: {s['score']}/4 ({s['kind']})\n"
        f"Bade TF: {bias_text(bias)}\n"
        f"Confirmation: {len(aligned)}/{len(HTF_LIST)} timeframe sahi side me\n"
        f"Price: {fmt(s['price'])}\n"
        f"SL: {fmt(s['sl'])}\n"
        f"TP (1:2): {fmt(tp)}\n"
        f"Candle close: {t} ({max(age, 0)} min pehle)"
    )
    if proxy:
        msg += "\n(Volume nahi mila, candle range use hua)"
    return msg


def send_telegram(text):
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("[Telegram set nahi hai] Message:\n" + text + "\n")
        return
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data={"chat_id": chat_id, "text": text},
        timeout=20,
    )
    if r.status_code != 200:
        print("Telegram error:", r.status_code, r.text)


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(state):
    keys = list(state.keys())[-300:]
    with open(STATE_FILE, "w") as f:
        json.dump({k: state[k] for k in keys}, f)


def main():
    args = sys.argv[1:]
    if "--test" in args:
        send_telegram("✅ Signal bot chal raha hai! Signal aate hi yahin message aayega.")
        return

    history = "--history" in args
    state = load_state()

    for name, ticker in SYMBOLS.items():
        try:
            df, proxy = get_data(ticker)
            if df is None or len(df) < 60:
                print(f"{name}: data nahi mila")
                continue
            sigs = find_signals(df)

            if history:
                bias = get_htf_bias(ticker)
                print(f"{name}: {len(sigs)} signals in {len(df)} bars ({MODE}) | Abhi: {bias_text(bias)}")
                continue

            for s in sigs:
                if s["i"] < len(df) - MAX_AGE_BARS:
                    continue
                key = f"{name}|{s['side']}|{s['time'].isoformat()}"
                if key in state:
                    continue

                ok, why = still_valid(df, s)
                if not ok:
                    print(f"{name}: {s['side']} skip ({why})")
                    state[key] = "skip: " + why
                    continue

                bias = get_htf_bias(ticker)
                want = 1 if s["side"] == "BUY" else -1
                aligned = [tf for tf in HTF_LIST if bias.get(tf) == want]
                if len(aligned) < MIN_HTF_ALIGN or any(m not in aligned for m in MUST_ALIGN):
                    print(f"{name}: {s['side']} skip (bade timeframe sath nahi: {len(aligned)}/{len(HTF_LIST)})")
                    state[key] = "skip: htf"
                    continue

                send_telegram(build_message(name, ticker, s, proxy, bias, aligned))
                state[key] = "sent " + datetime.now(timezone.utc).isoformat()
        except Exception as e:
            print(f"{name}: error -> {e}")

    if not history:
        save_state(state)


if __name__ == "__main__":
    main()
