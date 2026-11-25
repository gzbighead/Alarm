#!/usr/bin/env python3
"""
综合监控报警 (market alarm) —— 在 alarm_vix.py 基础上扩充

监控对象：标普500(^GSPC)、纳指100(^NDX)、SPY、QQQ，以及 VIX/VIX3M
监控信号（每种都可以在 ENABLE 里单独开关）：
  1. VIX > VIX3M 倒挂                 （alarm_vix：连续倒挂天数）
  2. 超卖        D1 < 30               （engine_go.calc_d1，日线，附连续超卖天数）
  3. 超卖反弹    GBUY                  （engine_go.calc_gbuy，日线）
  4. Supertrend  买入(空转多)/卖出(多转空)  （engine.calc_supertrend，日线，只看最新一根K线的翻转）
  5. 启动        GDK                   （engine_gdk.calc_gdk，默认周线，见 GDK_INTERVAL）

运行方式：盘后运行一次，把所有触发的信号汇总成一封邮件；没有任何信号触发时不发邮件。
某个数据源获取失败时：其余信号照常检查，邮件里注明失败项，程序最后以非0退出码结束，
这样 GitHub Actions 里会显示失败，不会"静默地不报警"。

依赖仓库内文件：alarm_vix.py / engine.py / engine_go.py / engine_gdk.py
环境变量：RESEND_API_KEY
"""

import datetime
import logging
import sys
import time
from dataclasses import dataclass
from html import escape
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import alarm_vix
from engine import ST_MULTIPLIER, ST_PERIOD, calc_supertrend
from engine_gdk import calc_gdk
from engine_go import OVERSOLD_LEVEL, calc_gbuy

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("market_alarm")

# ─── 配置 ──────────────────────────────────────────────────────────────────
SYMBOLS = [
    ("^GSPC", "标普500"),
    ("^NDX",  "纳指100"),
    ("SPY",   "SPY"),
    ("QQQ",   "QQQ"),
    ("000001.SS", "上证指数"),
    ("399001.SZ", "深圳成指"),
    ("000300.SS", "沪深300"),
    ("000906.SS", "中证800"),
    ("399673.SZ", "创业板50"),
    ("000688.SS", "科创50"),
]

ENABLE = {
    "vix":        True,   # VIX > VIX3M 倒挂
    "oversold":   True,   # D1 < 30（超卖状态，每天都报，附连续天数）
    "gbuy":       True,   # 超卖反弹 GBUY（事件，只在触发当天报）
    "supertrend": True,   # Supertrend 买入/卖出翻转（事件）
    "gdk":        True,   # GDK 启动（事件）
}

GDK_INTERVAL = "1wk"      # "1wk" 周线 / "1d" 日线
GDK_LABEL    = "周线" if GDK_INTERVAL == "1wk" else "日线"

FETCH_PERIOD = "5y"
MIN_BARS     = {"1d": 60, "1wk": 70}
MAX_RETRIES  = 1
RETRY_SLEEP  = 1.5

RESEND_API_URL = "https://api.resend.com/emails"
EMAIL_TO   = ["garyfocus@hotmail.com"]
EMAIL_FROM = "市场监控报警 <messenger@ceic.ca>"

GROUP_ORDER = ["VIX期限结构", "超卖", "超卖反弹", "Supertrend", "启动"]
TONE_COLOR  = {"buy": "#1a9e5c", "sell": "#c0392b", "warn": "#e67e22"}


# ─── 报警项 ────────────────────────────────────────────────────────────────
@dataclass
class Alert:
    group:  str    # 分组（邮件里的小标题）
    name:   str    # 标的
    tag:    str    # 信号名
    tone:   str    # buy / sell / warn（决定标签颜色）
    detail: str    # 说明

    @property
    def label(self) -> str:
        return f"{self.name} {self.tag}"


# ─── 数据 ──────────────────────────────────────────────────────────────────
_cache: dict = {}
_dates: list = []


def get_df(symbol: str, interval: str) -> pd.DataFrame:
    """拉取并缓存 OHLC，同一标的同一周期只请求一次"""
    key = (symbol, interval)
    if key in _cache:
        return _cache[key]

    last_err = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            df = yf.Ticker(symbol).history(period=FETCH_PERIOD, interval=interval)
            if df is None or df.empty:
                raise RuntimeError("空数据")
            df = df.dropna(subset=["High", "Low", "Close"])
            if len(df) < MIN_BARS[interval]:
                raise RuntimeError(f"数据不足({len(df)}根)")
            _cache[key] = df
            if interval == "1d":
                _dates.append(df.index[-1].strftime("%Y-%m-%d"))
            return df
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP)
    raise RuntimeError(f"{symbol} {interval} 拉取失败: {last_err}")


def _streak(flags) -> int:
    n = 0
    for f in reversed(list(flags)):
        if f:
            n += 1
        else:
            break
    return n


# ─── 各类信号检查（只看最新一根K线）────────────────────────────────────────
def check_vix() -> list:
    info = alarm_vix.analyze(alarm_vix.load_data())
    _dates.append(info["date"])
    logger.info(f"VIX={info['vix']:.2f} VIX3M={info['vix3m']:.2f} 连续倒挂 {info['streak']} 天")
    if not info["alarm"]:
        return []
    days = f"{info['streak']}+" if info["streak_capped"] else str(info["streak"])
    return [Alert("VIX期限结构", "VIX / VIX3M", "倒挂", "warn",
                  f"VIX {info['vix']:.2f} > VIX3M {info['vix3m']:.2f}，连续倒挂 {days} 天")]


def check_daily(symbol: str, name: str) -> list:
    """日线信号：超卖(D1<30)、超卖反弹(GBUY)、Supertrend买卖"""
    if not (ENABLE["oversold"] or ENABLE["gbuy"] or ENABLE["supertrend"]):
        return []
    df = get_df(symbol, "1d")
    alerts = []

    if ENABLE["oversold"] or ENABLE["gbuy"]:
        res = calc_gbuy(df)
        last = res.iloc[-1]
        d1 = last["D1"]
        logger.info(f"{name}: D1={d1:.1f} TNUM={last['TNUM']:.0f} AA3={last['AA3']} GBUY={bool(last['GBUY'])}")

        if ENABLE["oversold"] and pd.notna(d1) and d1 < OVERSOLD_LEVEL:
            n = _streak((res["D1"] < OVERSOLD_LEVEL).tolist())
            alerts.append(Alert("超卖", name, "超卖", "warn",
                                f"D1 {d1:.1f} < {OVERSOLD_LEVEL:.0f}，已连续超卖 {n} 天"))
        if ENABLE["gbuy"] and bool(last["GBUY"]):
            alerts.append(Alert("超卖反弹", name, "超卖反弹", "buy",
                                f"D1 {d1:.1f} 第{int(last['AA3'])}次突破前高 {last['AA1']:.1f}，TNUM={last['TNUM']:.0f}"))

    if ENABLE["supertrend"]:
        trend, st = calc_supertrend(df, ST_PERIOD, ST_MULTIPLIER)
        t, p = trend[-1], trend[-2]
        close = float(df["Close"].iloc[-1])
        logger.info(f"{name}: Supertrend trend={t} 前一日={p} 收盘={close:.2f} ST={st[-1]:.2f}")
        if not (np.isnan(t) or np.isnan(p)):
            if p == -1 and t == 1:
                alerts.append(Alert("Supertrend", name, "ST买入", "buy",
                                    f"空转多：收盘 {close:.2f}，Supertrend {st[-1]:.2f}"))
            elif p == 1 and t == -1:
                alerts.append(Alert("Supertrend", name, "ST卖出", "sell",
                                    f"多转空：收盘 {close:.2f}，Supertrend {st[-1]:.2f}"))
    return alerts


def check_gdk(symbol: str, name: str) -> list:
    df = get_df(symbol, GDK_INTERVAL)
    res = calc_gdk(df)
    last = res.iloc[-1]
    hit = bool(last["GDK"]) if pd.notna(last["GDK"]) else False
    logger.info(f"{name}: GDK({GDK_LABEL}) 幅度={last['幅度']:.3f}% 信号={hit}")
    if not hit:
        return []
    return [Alert("启动", name, "启动", "buy",
                  f"{GDK_LABEL}幅度 {last['幅度']:.3f}%，EMA8 刚突破 EMA(EMA8,20)")]


def collect():
    alerts: list = []
    errors: list = []

    def run(label, fn, *args):
        try:
            alerts.extend(fn(*args))
        except Exception as e:  # noqa: BLE001
            logger.error(f"{label}: {e}")
            errors.append(f"{label}: {e}")

    if ENABLE["vix"]:
        run("VIX/VIX3M", check_vix)
    for symbol, name in SYMBOLS:
        run(f"{name}({symbol}) 日线", check_daily, symbol, name)
        if ENABLE["gdk"]:
            run(f"{name}({symbol}) {GDK_LABEL}", check_gdk, symbol, name)
    return alerts, errors


# ─── 邮件 ──────────────────────────────────────────────────────────────────
def build_html(alerts: list, errors: list, date_str: str) -> str:
    style = """
    <style>
        body { font-family: -apple-system, "Microsoft YaHei", sans-serif; background:#f5f5f7; margin:0; padding:16px; }
        .container { max-width:600px; margin:0 auto; background:#fff; border-radius:10px; overflow:hidden; }
        .header { background:#2c3e50; color:#fff; padding:16px; }
        .header h2 { margin:0; font-size:18px; }
        .header p { margin:4px 0 0; font-size:12px; opacity:0.85; }
        .body { padding:8px 16px 16px; }
        .sec-title { font-size:13px; font-weight:700; color:#555; margin:14px 0 4px; }
        table { width:100%; border-collapse:collapse; font-size:14px; }
        td { padding:8px 4px; border-bottom:1px solid #eee; vertical-align:top; }
        .sym { font-weight:600; white-space:nowrap; }
        .tag { display:inline-block; color:#fff; border-radius:4px; padding:2px 8px; font-size:12px; white-space:nowrap; }
        .det { color:#444; }
        .err { background:#fff4e5; color:#8a5a00; font-size:12px; padding:10px; border-radius:6px; margin-top:14px; line-height:1.6; }
        .footer { padding:12px 16px; font-size:11px; color:#999; border-top:1px solid #eee; line-height:1.7; }
    </style>
    """

    sections = ""
    for group in GROUP_ORDER:
        items = [a for a in alerts if a.group == group]
        if not items:
            continue
        rows = "".join(
            f'<tr><td class="sym">{escape(a.name)}</td>'
            f'<td><span class="tag" style="background:{TONE_COLOR[a.tone]}">{escape(a.tag)}</span></td>'
            f'<td class="det">{escape(a.detail)}</td></tr>'
            for a in items
        )
        sections += f'<div class="sec-title">{escape(group)}</div><table>{rows}</table>'

    err_note = ""
    if errors:
        lines = "<br>".join(escape(e) for e in errors)
        err_note = f'<div class="err">⚠ 以下数据获取失败，本次未检查：<br>{lines}</div>'

    gdk_note = ""
    if GDK_INTERVAL == "1wk" and any(a.group == "启动" for a in alerts):
        gdk_note = "<br>启动信号为周线，按本周最新价计算，周五收盘后才最终确定"

    return f"""
    <html>
    <head><meta charset="utf-8">{style}</head>
    <body>
        <div class="container">
            <div class="header">
                <h2>市场综合报警</h2>
                <p>数据日期 {escape(date_str)}　|　共 {len(alerts)} 项触发</p>
            </div>
            <div class="body">
                {sections}
                {err_note}
            </div>
            <div class="footer">
                VIX倒挂：VIX &gt; VIX3M　超卖：D1 &lt; 30　超卖反弹：GBUY（D1跌破30后向上突破前高）<br>
                Supertrend：最新一根K线发生趋势翻转　启动：GDK{gdk_note}
            </div>
        </div>
    </body>
    </html>
    """


def make_subject(alerts: list, date_str: str) -> str:
    labels = [a.label for a in alerts]
    head = "、".join(labels[:3]) + (f" 等{len(labels)}项" if len(labels) > 3 else "")
    return f"市场报警 {date_str}　{head}"


def send_email(html: str, subject: str) -> bool:
    import os
    resend_api_key = os.environ.get("RESEND_API_KEY")
    if not resend_api_key:
        logger.error("缺少必需的环境变量 RESEND_API_KEY，无法发送邮件")
        return False

    payload = {"from": EMAIL_FROM, "to": EMAIL_TO, "subject": subject, "html": html}
    headers = {"Authorization": f"Bearer {resend_api_key}", "Content-Type": "application/json"}
    try:
        resp = requests.post(RESEND_API_URL, json=payload, headers=headers, timeout=20)
        if resp.status_code in (200, 201):
            logger.info("报警邮件发送成功")
            return True
        logger.error(f"邮件发送失败: HTTP {resp.status_code} - {resp.text}")
        return False
    except Exception as e:  # noqa: BLE001
        logger.error(f"邮件发送异常: {e}")
        return False


# ─── 主流程 ────────────────────────────────────────────────────────────────
def main() -> int:
    alerts, errors = collect()
    date_str = max(_dates) if _dates else \
        datetime.datetime.now(ZoneInfo("America/Vancouver")).strftime("%Y-%m-%d")
    logger.info(f"检查完成: 触发 {len(alerts)} 项, 数据获取失败 {len(errors)} 项")

    if not alerts:
        logger.info("没有触发任何信号，不发送邮件")
        return 1 if errors else 0

    ok = send_email(build_html(alerts, errors, date_str), make_subject(alerts, date_str))
    return 0 if (ok and not errors) else 1


if __name__ == "__main__":
    sys.exit(main())
