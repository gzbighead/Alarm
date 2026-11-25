#!/usr/bin/env python3
"""
Gary Oscillator (GO) 引擎 - 美股超卖反弹(GBUY)扫描

通达信公式:
  D1 按Pine版（真实最高/最低参考昨收）:
    high_ = max(high, close[1]);  low_ = min(low, close[1])
    BP   := close - low_
    TR   := high_ - low_
    AVG7/14/28 := SUM(BP,n) / SUM(TR,n)
    D1   := 100 * (AVG7*4 + AVG14*2 + AVG28) / 7

  (TNUM部分同GWAVE: 三层EMA(4)的变化率J, D=J, K=MA(J,3), TNUM=金叉/死叉后的K线计数)

  AA0  := HHV(D1, BARSLAST(D1<30))            超卖结束以来、截至今日的D1最高值
  AA1  := REF(AA0, 1)                         截至昨日的最高值
  AA2  := D1 > AA1 AND REF(D1,1) < AA1        D1向上突破该前高(昨日D1须低于今日的AA1)
  AA3  := COUNT(AA2, BARSLAST(D1<30))         超卖结束以来突破的次数
  AA4  := AA2 AND AA3=1                       第1次突破
  GBUY := AA4 AND TNUM>0

注意：
  - D1 以Pine公式为准（含昨收修正），通达信里写成 C-L / H-L 的版本是不一致的。
  - 最高点 = 跌破30(最后一次D1<30)之后的最高D1，AA1只统计到"昨天"(REF(AA0,1))。
    超卖当天 BARSLAST=0、HHV周期为0：默认视为无定义(HHV_ZERO_ALL_HISTORY=False)，
    这样超卖次日AA1无定义、不会出信号；加上AA2要求昨日D1<今日AA1，
    超卖后紧接着的第一下冲高本身也不会被算作一次"突破"——第一次有效突破
    (AA3=1)最早出现在超卖后的第3根K线(冲高→回踩→再向上突破)。
  - 历史上从未出现过 D1<30 时 BARSLAST 无定义，一律不出信号。
"""

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("go")

# ─── 参数 ──────────────────────────────────────────────────────────────────
HISTORY_PERIOD = "5y"     # AA1/AA3 依赖"上次超卖以来"的历史，尽量多拉
MIN_BARS       = 60
MAX_RETRIES    = 1
RETRY_SLEEP    = 1.5
OVERSOLD_LEVEL = 30.0
TARGET_AA3     = 1               # AA4 := AA2 AND AA3=1，取超卖后的第1次突破
HHV_ZERO_ALL_HISTORY = False   # True: 超卖当天HHV(D1,0)取全部历史(旧行为，会多算一次反弹)
REQUIRE_TNUM   = False          # True: 要求日线TNUM>0；False: 不要求


# ─── 通达信函数 ────────────────────────────────────────────────────────────
def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=2.0 / (n + 1), adjust=False).mean()


def _barslast(cond) -> np.ndarray:
    """BARSLAST: 距上一次条件成立的K线数，本根成立为0，从未成立为NaN"""
    cond = np.asarray(cond, dtype=bool)
    out = np.full(len(cond), np.nan)
    last = None
    for i, c in enumerate(cond):
        if c:
            last = i
        if last is not None:
            out[i] = i - last
    return out


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CROSS(A,B): 本根 A>=B 且上一根 A<B"""
    a_prev = np.roll(a, 1)
    b_prev = np.roll(b, 1)
    with np.errstate(invalid="ignore"):
        res = (a >= b) & (a_prev < b_prev)
    res[0] = False
    return res


# ─── D1 ────────────────────────────────────────────────────────────────────
def calc_d1(df: pd.DataFrame) -> pd.Series:
    """
    Pine版 D1:
      high_ = max(high, close[1]);  low_ = min(low, close[1])
      bp = close - low_;            tr_ = high_ - low_
    第一根K线没有close[1]，high_/low_ 为NaN（与Pine的na行为一致）。
    """
    prev_close = df["Close"].shift(1)
    high_ = np.maximum(df["High"], prev_close)
    low_ = np.minimum(df["Low"], prev_close)
    bp = df["Close"] - low_
    tr = high_ - low_

    def avg(n):
        s_tr = tr.rolling(n, min_periods=n).sum()
        return bp.rolling(n, min_periods=n).sum() / s_tr.where(s_tr != 0)

    return 100.0 * (4 * avg(7) + 2 * avg(14) + avg(28)) / 7.0


# ─── TNUM ──────────────────────────────────────────────────────────────────
def calc_tnum(df: pd.DataFrame) -> np.ndarray:
    var1 = (2 * df["Close"] + df["High"] + df["Low"]) / 4.0
    var2 = _ema(_ema(_ema(var1, 4), 4), 4)
    j = (var2 - var2.shift(1)) / var2.shift(1) * 100.0
    dv = j.values
    kv = j.rolling(3, min_periods=3).mean().values

    bars_tu = _barslast(_cross(dv, kv))
    bars_td = _barslast(_cross(kv, dv))
    with np.errstate(invalid="ignore"):
        d_gt_k = dv > kv
    return np.where(d_gt_k, bars_tu + 1, -(bars_td + 1))


# ─── AA1 / AA2 / AA3 ───────────────────────────────────────────────────────
def calc_aa(d1: np.ndarray):
    n = len(d1)
    with np.errstate(invalid="ignore"):
        oversold = d1 < OVERSOLD_LEVEL
    bl = _barslast(oversold)

    # HHV(D1, BARSLAST(D1<30))
    hh = np.full(n, np.nan)
    for t in range(n):
        if np.isnan(bl[t]):
            continue
        k = int(bl[t])
        if k == 0:
            if not HHV_ZERO_ALL_HISTORY:
                continue                  # 超卖当天本身，没有"超卖以来"的K线
            window = d1[: t + 1]
        else:
            window = d1[t - k + 1: t + 1]  # 超卖之后到当前
        if not np.all(np.isnan(window)):
            hh[t] = np.nanmax(window)

    aa1 = np.roll(hh, 1)
    aa1[0] = np.nan
    # AA2 := D1 > AA1 AND REF(D1,1) < AA1    与通达信最新公式逐字一致(严格大于/小于；
    # 注意第二项比的是"今日的AA1"，不是 REF(AA1,1))
    d1_prev = np.roll(d1, 1)
    with np.errstate(invalid="ignore"):
        aa2 = (d1 > aa1) & (d1_prev < aa1)
    aa2[0] = False

    # COUNT(AA2, BARSLAST(D1<30))
    aa3 = np.full(n, np.nan)
    for t in range(n):
        if np.isnan(bl[t]):
            continue
        k = int(bl[t])
        aa3[t] = 0 if k == 0 else aa2[t - k + 1: t + 1].sum()

    return aa1, aa2, aa3


def calc_gbuy(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d1 = calc_d1(out).values
    tnum = calc_tnum(out)
    aa1, aa2, aa3 = calc_aa(d1)
    with np.errstate(invalid="ignore"):
        aa4 = aa2 & (aa3 == TARGET_AA3)
        gbuy = aa4
#        gbuy = d1 < OVERSOLD_LEVEL
        if REQUIRE_TNUM:
            gbuy = gbuy & (tnum > 0)   # TNUM 只取 ±整数或NaN，>0 与 >=0 等价
    out["D1"] = d1
    out["TNUM"] = tnum
    out["AA1"] = aa1
    out["AA2"] = aa2
    out["AA3"] = aa3
    out["AA4"] = aa4
    out["GBUY"] = gbuy
    return out


# ─── 数据拉取 ──────────────────────────────────────────────────────────────
def _fetch_with_retry(symbol: str) -> Optional[pd.DataFrame]:
    last_err = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            df = yf.Ticker(symbol).history(period=HISTORY_PERIOD, interval="1d")
            if df is None or df.empty:
                last_err = "empty dataframe"
                continue
            for col in ["High", "Low", "Close"]:
                if col in df.columns:
                    df[col] = df[col].astype(float)
            df = df.dropna(subset=["High", "Low", "Close"])
            if len(df) < MIN_BARS:
                last_err = f"数据不足({len(df)}根)"
                continue
            time.sleep(0.3)
            return df
        except Exception as e:  # noqa: BLE001
            last_err = str(e)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP)
    logger.warning(f"{symbol} 拉取失败: {last_err}")
    return None


# ─── 单标的扫描结果 ────────────────────────────────────────────────────────
@dataclass
class GOResult:
    symbol: str
    name: str
    ok: bool = False
    error: Optional[str] = None
    is_signal: bool = False
    last_close: Optional[float] = None
    last_go: Optional[float] = None      # 最新 D1 值
    last_tnum: Optional[float] = None
    last_aa3: Optional[float] = None
    last_date: Optional[str] = None


def _f(v, digits=2):
    return round(float(v), digits) if pd.notna(v) else None


def scan_symbol(symbol: str, name: str) -> GOResult:
    df = _fetch_with_retry(symbol)
    if df is None:
        return GOResult(symbol=symbol, name=name, ok=False, error="数据拉取失败")

    try:
        result = calc_gbuy(df)
    except Exception as e:  # noqa: BLE001
        return GOResult(symbol=symbol, name=name, ok=False, error=f"计算异常: {e}")

    last = result.iloc[-1]
    return GOResult(
        symbol=symbol,
        name=name,
        ok=True,
        is_signal=bool(last["GBUY"]),
        last_close=round(float(last["Close"]), 3),
        last_go=_f(last["D1"]),
        last_tnum=_f(last["TNUM"], 0),
        last_aa3=_f(last["AA3"], 0),
        last_date=result.index[-1].strftime("%Y-%m-%d"),
    )


def scan_watchlist(watchlist: list[tuple[str, str]]) -> list[GOResult]:
    results: list[GOResult] = []
    total = len(watchlist)
    for idx, (symbol, name) in enumerate(watchlist, start=1):
        logger.info(f"[{idx}/{total}] 扫描 {symbol} ({name})")
        res = scan_symbol(symbol, name)
        if not res.ok:
            logger.warning(f"  -> 跳过 {symbol}: {res.error}")
        else:
            mark = " ✓ GBUY信号!" if res.is_signal else ""
            logger.info(f"  -> D1={res.last_go} TNUM={res.last_tnum} AA3={res.last_aa3}{mark}")
        results.append(res)
    return results


def get_signal_list(results: list[GOResult]) -> list[GOResult]:
    return [r for r in results if r.ok and r.is_signal]


def get_failed_list(results: list[GOResult]) -> list[GOResult]:
    return [r for r in results if not r.ok]
