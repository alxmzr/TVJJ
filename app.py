"""
Trading OS — Streamlit Dashboard (Этап 3)
Запуск: streamlit run dashboard/app.py
"""

import sys, os
import json
from core.repository import TradeRepository
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, date, timedelta
from core.repository import TradeRepository
from core.parser import TradeParser
from database.models import TradeStatus, Direction
from charts.data_engine import ChartDataEngine
from charts.chart_builder import build_trade_chart, build_multi_chart
from services.gdrive_backup import GoogleDriveBackup
from services.ai_analyzer import AIAnalyzer, _detect_tilt_signals
from core.metrics import compute_advanced_metrics, build_calendar_data, HardcodedAI

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Trading OS",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=Space+Grotesk:wght@300;400;600;700&display=swap');

:root {
    --bg:        #0d0f14;
    --surface:   #151820;
    --border:    #1f2433;
    --accent:    #00e5a0;
    --accent2:   #3d7fff;
    --red:       #ff4d6d;
    --green:     #00e5a0;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --mono:      'IBM Plex Mono', monospace;
    --sans:      'Space Grotesk', sans-serif;
}

html, body, [class*="css"] { background: var(--bg); color: var(--text); font-family: var(--sans); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* Metric cards */
[data-testid="stMetric"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.2rem !important;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 0.72rem; letter-spacing: .08em; text-transform: uppercase; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-family: var(--mono); font-size: 1.6rem; }
[data-testid="stMetricDelta"] { font-family: var(--mono); font-size: 0.8rem; }

/* Tabs */
[data-testid="stTabs"] button { font-family: var(--sans); font-weight: 600; color: var(--muted); border: none; }
[data-testid="stTabs"] button[aria-selected="true"] { color: var(--accent); border-bottom: 2px solid var(--accent); }

/* DataFrames */
[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 8px; }

/* Text inputs */
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    font-family: var(--mono);
}

/* Buttons */
[data-testid="stButton"] button {
    background: var(--accent) !important;
    color: #0d0f14 !important;
    font-weight: 700;
    border: none;
    border-radius: 6px;
    font-family: var(--sans);
}
[data-testid="stButton"] button:hover { opacity: .85; }

/* Divider */
hr { border-color: var(--border) !important; }

/* Section headers */
.section-title {
    font-size: .68rem;
    font-weight: 600;
    letter-spacing: .15em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: .5rem;
}
.stat-badge {
    display: inline-block;
    padding: .2rem .6rem;
    border-radius: 4px;
    font-family: var(--mono);
    font-size: .8rem;
    font-weight: 600;
}
.green-badge { background: rgba(0,229,160,.12); color: var(--green); }
.red-badge   { background: rgba(255,77,109,.12); color: var(--red); }
</style>
""", unsafe_allow_html=True)

# ── DB ───────────────────────────────────────────────────────────────────────
DB_PATH = os.getenv("DB_PATH", "trading_journal.db")

@st.cache_resource
def get_repo():
    return TradeRepository(DB_PATH)

repo = get_repo()

@st.cache_resource
def get_chart_engine():
    return ChartDataEngine()

chart_engine = get_chart_engine()

@st.cache_resource
def get_backup():
    return GoogleDriveBackup(
        db_path=DB_PATH,
        credentials_file=os.getenv("GDRIVE_CREDENTIALS", "credentials.json"),
        token_file=os.getenv("GDRIVE_TOKEN", "token.json"),
        max_versions=int(os.getenv("GDRIVE_MAX_VERSIONS", "10")),
    )

@st.cache_resource
def get_ai():
    return AIAnalyzer(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
    )

backup_svc = get_backup()
ai_svc     = get_ai()
hardcoded_ai = HardcodedAI()

# ── Helpers ──────────────────────────────────────────────────────────────────
DAYS_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
DAY_RU     = {"Monday":"Пн","Tuesday":"Вт","Wednesday":"Ср",
               "Thursday":"Чт","Friday":"Пт","Saturday":"Сб","Sunday":"Вс"}

def trades_to_df(trades) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([t.to_dict() for t in trades])

def plotly_dark_layout(fig, height=320):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Mono", color="#e2e8f0", size=11),
        margin=dict(l=8, r=8, t=28, b=8),
        legend=dict(bgcolor="rgba(0,0,0,0)", font_size=10),
        xaxis=dict(gridcolor="#1f2433", linecolor="#1f2433", tickfont_color="#64748b"),
        yaxis=dict(gridcolor="#1f2433", linecolor="#1f2433", tickfont_color="#64748b"),
    )
    return fig

# ────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Trading OS")
    st.markdown('<div class="section-title">Навигация</div>', unsafe_allow_html=True)

    page = st.radio(
        "", ["🏠  Дашборд", "➕  Добавить сделку", "📋  Журнал", "📊  Аналитика", "🔥  Тепловая карта", "📈  Графики сделок", "🤖  AI Анализ", "📅  Календарь", "☁️  Бэкап"],
        label_visibility="collapsed"
    )
    st.divider()

    # ── Quick add form in sidebar ──
    st.markdown('<div class="section-title">Быстрый ввод</div>', unsafe_allow_html=True)
    quick_text = st.text_input("", placeholder="EURUSD buy 1.085 SL 1.08 TP 1.095 0.1",
                               label_visibility="collapsed")
    if st.button("Добавить сделку", use_container_width=True):
        if quick_text.strip():
            result = repo.add_from_text(quick_text.strip(), source="web")
            if result["success"]:
                st.success(f"✅ #{result['trade']['id']}  {result['trade']['symbol']}  {result['trade']['direction'].upper()}")
                st.cache_data.clear()
            else:
                st.error("Не удалось распарсить: " + "; ".join(result.get("errors", [])))

    st.divider()
    st.markdown(f'<div class="section-title">База данных</div>', unsafe_allow_html=True)
    stats = repo.get_summary_stats()
    st.caption(f"Всего сделок: **{stats.get('total_trades', 0)}**")
    st.caption(f"DB: `{os.path.basename(DB_PATH)}`")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ════════════════════════════════════════════════════════════════════════════
if "Дашборд" in page:
    st.markdown("## Дашборд")

    # ── KPI row ──────────────────────────────────────────────────────────────
    all_trades = repo.get_all(limit=2000)
    df = trades_to_df(all_trades)
    s = stats

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        st.metric("Сделок", s.get("total_trades", 0))
    with col2:
        wr = s.get("win_rate", 0)
        st.metric("Win Rate", f"{wr}%", delta=f"{wr-50:.1f}% от 50%")
    with col3:
        pnl = s.get("total_net_pnl", 0)
        st.metric("Net P&L", f"{pnl:+.2f}$", delta_color="normal")
    with col4:
        pf = s.get("profit_factor")
        pf_str = f"{pf:.2f}" if isinstance(pf, float) else "∞"
        st.metric("Profit Factor", pf_str)
    with col5:
        st.metric("Avg Win", f"{s.get('avg_win', 0):+.2f}$")
    with col6:
        st.metric("Avg Loss", f"{s.get('avg_loss', 0):+.2f}$")

    st.markdown("")

    # ── Equity Curve + Recent trades ─────────────────────────────────────────
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown('<div class="section-title">Кривая доходности</div>', unsafe_allow_html=True)
        eq = repo.get_equity_curve()
        if eq:
            eq_df = pd.DataFrame(eq)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=eq_df["date"], y=eq_df["cumulative"],
                mode="lines", name="Net P&L",
                line=dict(color="#00e5a0", width=2),
                fill="tozeroy",
                fillcolor="rgba(0,229,160,0.06)",
            ))
            # Drawdown marker
            max_val = eq_df["cumulative"].cummax()
            drawdown = eq_df["cumulative"] - max_val
            fig.add_trace(go.Scatter(
                x=eq_df["date"], y=drawdown,
                mode="lines", name="Просадка",
                line=dict(color="#ff4d6d", width=1, dash="dot"),
                fill="tozeroy", fillcolor="rgba(255,77,109,0.06)",
            ))
            plotly_dark_layout(fig, height=300)
            fig.update_layout(xaxis_title="", yaxis_title="USD")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Нет закрытых сделок для equity curve.")

    with col_right:
        st.markdown('<div class="section-title">Последние сделки</div>', unsafe_allow_html=True)
        recent = repo.get_all(limit=8)
        for t in recent:
            d = t.to_dict()
            pnl_val = d.get("net_pnl")
            badge_class = "green-badge" if (pnl_val or 0) >= 0 else "red-badge"
            pnl_disp = f"{pnl_val:+.2f}$" if pnl_val is not None else "open"
            dir_emoji = "▲" if d.get("direction") == "buy" else "▼"
            st.markdown(
                f"`{d['symbol']}` {dir_emoji} "
                f'<span class="stat-badge {badge_class}">{pnl_disp}</span>',
                unsafe_allow_html=True
            )

    st.divider()

    # ── P&L by Symbol + by Day ────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="section-title">P&L по инструментам</div>', unsafe_allow_html=True)
        sym_data = repo.get_pnl_by_symbol()
        if sym_data:
            sym_df = pd.DataFrame(sym_data).sort_values("total_pnl")
            colors = ["#ff4d6d" if v < 0 else "#00e5a0" for v in sym_df["total_pnl"]]
            fig = go.Figure(go.Bar(
                x=sym_df["total_pnl"], y=sym_df["symbol"],
                orientation="h", marker_color=colors,
                text=[f"{v:+.2f}$" for v in sym_df["total_pnl"]],
                textposition="outside",
            ))
            plotly_dark_layout(fig, height=280)
            fig.update_layout(xaxis_title="Net P&L, $", yaxis_title="")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Нет данных.")

    with col_b:
        st.markdown('<div class="section-title">P&L по дням недели</div>', unsafe_allow_html=True)
        day_data = repo.get_pnl_by_day()
        if day_data:
            day_df = pd.DataFrame(day_data)
            day_df["day_ru"] = day_df["day"].map(lambda d: DAY_RU.get(d, d))
            day_df["order"] = day_df["day"].map(
                lambda d: DAYS_ORDER.index(d) if d in DAYS_ORDER else 99
            )
            day_df = day_df.sort_values("order")
            colors = ["#ff4d6d" if v < 0 else "#00e5a0" for v in day_df["total_pnl"]]
            fig = go.Figure(go.Bar(
                x=day_df["day_ru"], y=day_df["total_pnl"],
                marker_color=colors,
                text=[f"{v:+.2f}$" for v in day_df["total_pnl"]],
                textposition="outside",
            ))
            plotly_dark_layout(fig, height=280)
            fig.update_layout(xaxis_title="", yaxis_title="Net P&L, $")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Нет данных.")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: ADD TRADE
# ════════════════════════════════════════════════════════════════════════════
elif "Добавить" in page:
    st.markdown("## ➕ Добавить сделку")

    tab1, tab2 = st.tabs(["📝 Текстовый ввод", "📋 Форма вручную"])

    # ── Text input ────────────────────────────────────────────────────────────
    with tab1:
        st.markdown("""
**Поддерживаемые форматы:**
```
EURUSD buy 1.0850 SL 1.0800 TP 1.0950 lot 0.1 #Rebound
2024.01.15 14:30 EURUSD buy 0.10 1.08500 sl: 1.0800 tp: 1.0950
Long BTCUSD @ 42000 | Stop 41000 | Target 44000 | Size 0.5
GOLD buy 1920 SL 1900 TP 1960 0.2
USDJPY sell 149.50/150.00/148.50 0.2
```
""")
        text_in = st.text_area("Введи строку сделки:", height=80, placeholder="EURUSD buy 1.0850 SL 1.0800 TP 1.0950 lot 0.1")
        dep_in  = st.number_input("Депозит на момент входа ($)", min_value=0.0, value=0.0, step=100.0)

        if st.button("✅ Добавить", key="add_text"):
            if text_in.strip():
                result = repo.add_from_text(text_in.strip(), source="web",
                                            deposit=dep_in if dep_in > 0 else None)
                if result["success"]:
                    t = result["trade"]
                    st.success(f"✅ Сделка #{t['id']} добавлена")
                    cols = st.columns(4)
                    cols[0].metric("Инструмент", t["symbol"])
                    cols[1].metric("Направление", t["direction"].upper())
                    cols[2].metric("Вход", t["entry_price"])
                    cols[3].metric("Плановый R:R", result.get("planned_rr") or "—")
                    st.cache_data.clear()
                else:
                    st.error("Ошибка парсинга: " + "; ".join(result.get("errors", [])))

        # CSV upload
        st.divider()
        st.markdown("**Или загрузи CSV файл:**")
        st.caption("Заголовки: `symbol, direction, entry, sl, tp, lot, open_time, pnl, tag`")
        csv_file = st.file_uploader("CSV файл", type=["csv"])
        if csv_file and st.button("📥 Импортировать CSV"):
            import csv as csv_mod, io
            text = csv_file.read().decode("utf-8", errors="replace")
            reader = csv_mod.DictReader(io.StringIO(text))
            added, errs = 0, 0
            for row in reader:
                r = {k.lower().strip(): v.strip() for k, v in row.items() if v}
                sym  = r.get("symbol") or r.get("pair") or ""
                dirn = r.get("direction") or r.get("type") or ""
                entr = r.get("entry") or r.get("open") or r.get("entry_price") or ""
                sl   = r.get("sl") or ""
                tp   = r.get("tp") or ""
                lot  = r.get("lot") or r.get("size") or ""
                pnl  = r.get("pnl") or r.get("profit") or ""
                tag  = r.get("tag") or r.get("strategy") or ""
                if not (sym and dirn and entr):
                    errs += 1; continue
                parts = [sym, dirn, entr]
                if sl:  parts.append(f"sl:{sl}")
                if tp:  parts.append(f"tp:{tp}")
                if lot: parts.append(f"lot:{lot}")
                if pnl: parts.append(f"pnl:{pnl}")
                if tag: parts.append(f"#{tag}")
                res = repo.add_from_text(" ".join(parts), source="csv")
                if res["success"]: added += 1
                else: errs += 1
            st.success(f"✅ Импортировано: {added} сделок, ошибок: {errs}")
            st.cache_data.clear()

    # ── Manual form ───────────────────────────────────────────────────────────
    with tab2:
        # ─ Broker text parser ─
        st.markdown("**Вставь строку от брокера (или заполни форму ниже):**")
        broker_text = st.text_area(
            "", height=70,
            placeholder="Close short position for symbol FX:EURUSD at price 1.15843 for 72000 units. Position AVG Price was 1.160800, currency: USD",
            label_visibility="collapsed"
        )
        if broker_text.strip() and st.button("⚡ Распарсить от брокера"):
            res = repo.add_from_text(broker_text.strip(), source="broker")
            if res["success"]:
                t = res["trade"]
                st.success(f"✅ #{t['id']} {t['symbol']} {(t.get('direction') or '').upper()}  "
                           f"Entry={t['entry_price']}  Exit={t.get('exit_price') or '—'}  "
                           f"Lot={t.get('lot_size')}  PnL={t.get('gross_pnl') or '?'}$")
                st.cache_data.clear()
            else:
                st.error("Не удалось распарсить: " + "; ".join(res.get("errors", [])))

        st.divider()
        st.markdown("**Или заполни вручную:**")

        c1, c2, c3 = st.columns(3)
        symbol_f = c1.text_input("Инструмент", placeholder="EURUSD")
        dirn_f   = c2.selectbox("Направление", ["buy", "sell"])
        lot_f    = c3.number_input("Лот", min_value=0.001, value=0.01, step=0.01, format="%.3f")

        c4, c5, c6 = st.columns(3)
        entry_f  = c4.number_input("Цена входа", min_value=0.0, value=0.0, format="%.5f")
        sl_f     = c5.number_input("Stop Loss", min_value=0.0, value=0.0, format="%.5f")
        tp_f     = c6.number_input("Take Profit", min_value=0.0, value=0.0, format="%.5f")

        c7, c8 = st.columns(2)
        open_time_f  = c7.date_input("Дата входа", value=date.today())
        open_hour_f  = c8.time_input("Время входа (UTC)")

        cA, cB = st.columns(2)
        tag_f        = cA.text_input("Тег стратегии", placeholder="#Rebound  #Breakout  #SMC")
        dep_f        = cB.number_input("Депозит ($)", min_value=0.0, value=0.0, step=100.0)
        comment_f    = st.text_area("Комментарий", height=60)

        # ── TradingView ссылка + скриншот ──
        st.markdown("**📎 Скриншот и ссылка (опционально):**")
        cS1, cS2 = st.columns(2)
        tv_url_f     = cS1.text_input("Ссылка на график TradingView", placeholder="https://www.tradingview.com/chart/...")
        screenshot_f = cS2.file_uploader("Скриншот сделки", type=["png","jpg","jpeg","webp"])

        # Показываем превью скриншота
        if screenshot_f is not None:
            st.image(screenshot_f, caption="Превью скриншота", width=400)

        if st.button("✅ Сохранить сделку", key="add_form"):
            if symbol_f and entry_f > 0:
                open_dt = datetime.combine(open_time_f, open_hour_f)
                parts = [symbol_f, dirn_f, str(entry_f)]
                if sl_f > 0: parts.append(f"sl:{sl_f}")
                if tp_f > 0: parts.append(f"tp:{tp_f}")
                parts.append(f"lot:{lot_f}")
                parts.append(open_dt.strftime("%Y-%m-%d %H:%M"))
                if tag_f: parts.append(tag_f)
                res = repo.add_from_text(" ".join(parts), source="web",
                                         deposit=dep_f if dep_f > 0 else None)
                if res["success"]:
                    trade_id = res["trade"]["id"]
                    # Сохраняем скриншот на диск
                    screenshot_url = None
                    if screenshot_f is not None:
                        import pathlib
                        screenshots_dir = pathlib.Path("screenshots")
                        screenshots_dir.mkdir(exist_ok=True)
                        ext = screenshot_f.name.split(".")[-1]
                        fname = f"trade_{trade_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}"
                        fpath = screenshots_dir / fname
                        with open(fpath, "wb") as fout:
                            fout.write(screenshot_f.getbuffer())
                        screenshot_url = str(fpath)
                    # Сохраняем комментарий, TV ссылку и скриншот через update
                    if comment_f or tv_url_f or screenshot_url:
                        with repo._session() as db:
                            from database.models import Trade
                            trade_obj = db.query(Trade).filter(Trade.id == trade_id).first()
                            if trade_obj:
                                if comment_f:     trade_obj.comment = comment_f
                                if tv_url_f:      trade_obj.screenshot_url = tv_url_f
                                elif screenshot_url: trade_obj.screenshot_url = screenshot_url
                                db.commit()
                    st.success(f"✅ Сделка #{trade_id} добавлена")
                    if tv_url_f:
                        st.markdown(f"🔗 [Открыть график TradingView]({tv_url_f})")
                    if screenshot_url:
                        st.success(f"📸 Скриншот сохранён: `{screenshot_url}`")
                    st.cache_data.clear()
                else:
                    st.error("Ошибка: " + str(res.get("errors")))
            else:
                st.warning("Заполни инструмент и цену входа.")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: JOURNAL
# ════════════════════════════════════════════════════════════════════════════
elif "Журнал" in page:
    st.markdown("## 📋 Журнал сделок")

    # Filters
    fc1, fc2, fc3, fc4 = st.columns(4)
    all_tr = repo.get_all(limit=2000)
    df_all = trades_to_df(all_tr)

    if df_all.empty:
        st.info("Журнал пуст. Добавь первую сделку!")
    else:
        symbols = ["Все"] + sorted(df_all["symbol"].dropna().unique().tolist())
        filt_sym = fc1.selectbox("Инструмент", symbols)
        filt_dir = fc2.selectbox("Направление", ["Все", "buy", "sell"])
        filt_tag = fc3.text_input("Тег", placeholder="#Rebound")
        filt_status = fc4.selectbox("Статус", ["Все", "closed", "open"])

        df_show = df_all.copy()
        if filt_sym != "Все":
            df_show = df_show[df_show["symbol"] == filt_sym]
        if filt_dir != "Все":
            df_show = df_show[df_show["direction"] == filt_dir]
        if filt_tag:
            df_show = df_show[df_show["strategy_tag"].fillna("").str.contains(filt_tag, case=False)]
        if filt_status != "Все":
            df_show = df_show[df_show["status"] == filt_status]

        # Display columns
        show_cols = ["id","symbol","direction","entry_price","exit_price",
                     "sl_price","tp_price","lot_size","net_pnl","pips",
                     "planned_rr","trading_session","day_of_week","strategy_tag",
                     "open_time","status","source"]
        show_cols = [c for c in show_cols if c in df_show.columns]

        def color_pnl(val):
            if pd.isna(val): return ""
            return "color: #00e5a0" if val > 0 else "color: #ff4d6d" if val < 0 else ""

        st.caption(f"Показано: {len(df_show)} сделок")
        st.dataframe(
            df_show[show_cols].style.applymap(color_pnl, subset=["net_pnl"])
                              .format({"net_pnl": "{:+.2f}", "entry_price": "{:.5f}",
                                       "exit_price": "{:.5f}", "planned_rr": "{:.2f}"},
                                      na_rep="—"),
            use_container_width=True, height=480
        )

        # Close trade form
        st.divider()
        st.markdown("#### Закрыть сделку")
        cc1, cc2, cc3, cc4 = st.columns(4)
        close_id  = cc1.number_input("ID сделки", min_value=1, step=1)
        close_px  = cc2.number_input("Цена выхода", min_value=0.0, format="%.5f")
        close_com = cc3.number_input("Комиссия ($)", min_value=0.0, value=0.0)
        close_sl  = cc4.number_input("Проскальзывание ($)", min_value=0.0, value=0.0)
        if st.button("Закрыть сделку"):
            t = repo.close_trade(int(close_id), close_px,
                                 commission=close_com, slippage=close_sl)
            if t:
                d = t.to_dict()
                pnl_v = d.get("net_pnl") or 0
                st.success(f"✅ #{close_id} закрыта. Net PnL: {pnl_v:+.2f}$  Pips: {d.get('pips','—')}")
                st.cache_data.clear()
            else:
                st.error(f"Сделка #{close_id} не найдена.")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
elif "Аналитика" in page:
    st.markdown("## 📊 Аналитика")
    s = repo.get_summary_stats()

    if s.get("total_trades", 0) == 0:
        st.info("Нет закрытых сделок для анализа.")
    else:
        # ── Stats grid ──────────────────────────────────────────────────────
        st.markdown("### Ключевые метрики")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Win Rate",      f"{s['win_rate']}%")
        m2.metric("Profit Factor", f"{s['profit_factor']:.2f}" if isinstance(s['profit_factor'], float) else "∞")
        m3.metric("Avg R:R",       f"{s.get('avg_rr') or '—'}")
        m4.metric("Total Net P&L", f"{s['total_net_pnl']:+.2f}$")

        st.divider()

        # ── Win/Loss distribution ────────────────────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-title">Win / Loss distribution</div>', unsafe_allow_html=True)
            fig = go.Figure(go.Pie(
                labels=["Прибыльные", "Убыточные"],
                values=[s["winners"], s["losers"]],
                marker_colors=["#00e5a0", "#ff4d6d"],
                hole=0.55,
                textinfo="label+percent",
                textfont_size=11,
            ))
            plotly_dark_layout(fig, height=260)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with col2:
            st.markdown('<div class="section-title">P&L по сессиям</div>', unsafe_allow_html=True)
            all_tr = repo.get_all(limit=2000)
            df = trades_to_df(all_tr)
            if not df.empty and "trading_session" in df.columns:
                sess_df = df.groupby("trading_session")["net_pnl"].sum().reset_index()
                sess_df = sess_df.dropna()
                colors  = ["#00e5a0" if v >= 0 else "#ff4d6d" for v in sess_df["net_pnl"]]
                fig = go.Figure(go.Bar(
                    x=sess_df["trading_session"], y=sess_df["net_pnl"],
                    marker_color=colors,
                    text=[f"{v:+.2f}$" for v in sess_df["net_pnl"]],
                    textposition="outside",
                ))
                plotly_dark_layout(fig, height=260)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        # ── P&L by Hour ──────────────────────────────────────────────────────
        st.markdown('<div class="section-title">P&L по часам (UTC)</div>', unsafe_allow_html=True)
        hour_data = repo.get_pnl_by_hour()
        if hour_data:
            h_df = pd.DataFrame(hour_data)
            all_hours = pd.DataFrame({"hour": list(range(24))})
            h_df = all_hours.merge(h_df, on="hour", how="left").fillna(0)
            colors = ["#00e5a0" if v >= 0 else "#ff4d6d" for v in h_df["total_pnl"]]
            fig = go.Figure(go.Bar(
                x=h_df["hour"], y=h_df["total_pnl"],
                marker_color=colors,
            ))
            plotly_dark_layout(fig, height=220)
            fig.update_layout(
                xaxis=dict(tickmode="linear", tick0=0, dtick=1, title="Час (UTC)"),
                yaxis_title="Net P&L, $"
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        # ── Strategy tags ─────────────────────────────────────────────────────
        all_tr = repo.get_all(limit=2000)
        df = trades_to_df(all_tr)
        if not df.empty and "strategy_tag" in df.columns:
            tagged = df[df["strategy_tag"].notna() & (df["strategy_tag"] != "")]
            if not tagged.empty:
                st.markdown('<div class="section-title">Стратегии</div>', unsafe_allow_html=True)
                tag_stats = tagged.groupby("strategy_tag").agg(
                    count=("id","count"),
                    total_pnl=("net_pnl","sum"),
                    win_rate=("net_pnl", lambda x: round((x > 0).sum() / len(x) * 100, 1))
                ).reset_index().sort_values("total_pnl", ascending=False)

                colors = ["#00e5a0" if v >= 0 else "#ff4d6d" for v in tag_stats["total_pnl"]]
                fig = go.Figure(go.Bar(
                    x=tag_stats["strategy_tag"], y=tag_stats["total_pnl"],
                    marker_color=colors,
                    text=[f"{v:+.2f}$ ({w}%)" for v, w in zip(tag_stats["total_pnl"], tag_stats["win_rate"])],
                    textposition="outside",
                ))
                plotly_dark_layout(fig, height=250)
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ════════════════════════════════════════════════════════════════════════════
# PAGE: HEATMAP
# ════════════════════════════════════════════════════════════════════════════
elif "Тепловая" in page:
    st.markdown("## 🔥 Тепловая карта — День / Час")

    all_tr = repo.get_all(limit=2000)
    df = trades_to_df(all_tr)

    if df.empty or "day_of_week" not in df.columns:
        st.info("Нет данных для тепловой карты.")
    else:
        df = df[df["net_pnl"].notna()]
        if df.empty:
            st.info("Нет закрытых сделок с PnL.")
        else:
            metric_opt = st.radio(
                "Метрика:", ["Net P&L ($)", "Кол-во сделок", "Win Rate (%)"],
                horizontal=True
            )

            # Build pivot
            df["day_order"] = df["day_of_week"].map(
                lambda d: DAYS_ORDER.index(d) if d in DAYS_ORDER else 99
            )
            df["day_ru"] = df["day_of_week"].map(lambda d: DAY_RU.get(d, d))

            if metric_opt == "Net P&L ($)":
                pivot = df.pivot_table(index="day_ru", columns="hour_of_day",
                                       values="net_pnl", aggfunc="sum")
                colorscale = [[0, "#ff4d6d"], [0.5, "#151820"], [1, "#00e5a0"]]
                zmid = 0
            elif metric_opt == "Кол-во сделок":
                pivot = df.pivot_table(index="day_ru", columns="hour_of_day",
                                       values="net_pnl", aggfunc="count")
                colorscale = "Blues"
                zmid = None
            else:
                pivot = df.pivot_table(index="day_ru", columns="hour_of_day",
                                       values="net_pnl",
                                       aggfunc=lambda x: round((x > 0).sum() / len(x) * 100, 1))
                colorscale = [[0, "#ff4d6d"], [0.5, "#151820"], [1, "#00e5a0"]]
                zmid = 50

            # Reorder rows
            day_order_map = {v: i for i, v in enumerate(DAY_RU.values())}
            pivot = pivot.reindex(
                sorted(pivot.index, key=lambda d: day_order_map.get(d, 99))
            )
            # Ensure all 24 hours
            for h in range(24):
                if h not in pivot.columns:
                    pivot[h] = None
            pivot = pivot[sorted(pivot.columns)]

            fig = go.Figure(go.Heatmap(
                z=pivot.values,
                x=[f"{h:02d}:00" for h in pivot.columns],
                y=pivot.index.tolist(),
                colorscale=colorscale,
                zmid=zmid,
                showscale=True,
                hoverongaps=False,
                hovertemplate="День: %{y}<br>Час: %{x}<br>Значение: %{z:.2f}<extra></extra>",
            ))
            fig.update_layout(
                height=340,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="IBM Plex Mono", color="#e2e8f0", size=11),
                margin=dict(l=8, r=8, t=28, b=8),
                xaxis=dict(title="Час (UTC)", tickangle=-45),
                yaxis=dict(title="День недели", autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            st.caption("🟢 Прибыльные периоды  🔴 Убыточные периоды  ⬛ Нет сделок")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: CHARTS
# ════════════════════════════════════════════════════════════════════════════
elif "Графики" in page:
    st.markdown("## 📈 Графики сделок")

    all_tr = repo.get_all(limit=2000)
    if not all_tr:
        st.info("Нет сделок в базе. Добавь первую сделку!")
        st.stop()

    df_all = pd.DataFrame([t.to_dict() for t in all_tr])

    # ── Режим просмотра ──────────────────────────────────────────────────────
    view_mode = st.radio(
        "Режим:", ["Одна сделка", "Все сделки по инструменту"],
        horizontal=True
    )

    st.divider()

    # ── Параметры ────────────────────────────────────────────────────────────
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 1, 1, 1])

    if view_mode == "Одна сделка":
        # Список сделок для выбора
        trade_labels = [
            f"#{t['id']}  {t['symbol']}  {t['direction'].upper()}  "
            f"@ {t['entry_price']}  "
            f"{'✅' if (t.get('net_pnl') or 0) > 0 else '❌' if t.get('net_pnl') is not None else '⏳'}"
            f"  {(t.get('net_pnl') or 0):+.2f}$" if t.get('net_pnl') is not None else
            f"#{t['id']}  {t['symbol']}  {t['direction'].upper()}  @ {t['entry_price']}  ⏳ open"
            for t in df_all.to_dict("records")
        ]
        selected_label = ctrl1.selectbox("Сделка:", trade_labels)
        selected_idx   = int(selected_label.split("#")[1].split(" ")[0]) - 1
        # Найти нужную сделку по id
        sel_id = int(selected_label.lstrip("#").split(" ")[0])
        trade_row = df_all[df_all["id"] == sel_id].iloc[0].to_dict()

    else:
        symbols = sorted(df_all["symbol"].dropna().unique().tolist())
        sel_sym = ctrl1.selectbox("Инструмент:", symbols)
        trade_row = None  # multi mode

    timeframe = ctrl2.selectbox(
        "Таймфрейм:", ["5m", "15m", "30m", "1h", "4h", "1d"],
        index=3  # default 1h
    )
    bars = ctrl3.select_slider(
        "Свечей:", options=[100, 150, 200, 300, 500], value=200
    )
    show_vol = ctrl4.checkbox("Объём", value=True)

    # ── Загрузка данных ──────────────────────────────────────────────────────
    symbol_to_load = trade_row["symbol"] if view_mode == "Одна сделка" else sel_sym
    open_time_val  = trade_row.get("open_time") if view_mode == "Одна сделка" else None
    around = pd.to_datetime(open_time_val).to_pydatetime() if open_time_val else None

    with st.spinner(f"Загружаю свечи {symbol_to_load} [{timeframe}]..."):
        candle_data = chart_engine.get_candles(
            symbol=symbol_to_load,
            timeframe=timeframe,
            bars=bars,
            around_time=around,
        )

    # ── Статус источника данных ──────────────────────────────────────────────
    source_colors = {"yfinance": "🟢", "tvdatafeed": "🔵", "synthetic": "🟡"}
    source_emoji  = source_colors.get(candle_data.source, "⚪")
    st.caption(
        f"{source_emoji} Источник: **{candle_data.source}**  ·  "
        f"Загружено свечей: **{len(candle_data.df)}**  ·  "
        f"Инструмент: **{symbol_to_load}** [{timeframe}]"
    )
    if candle_data.source == "synthetic":
        st.warning(
            "⚠️ Показаны **синтетические** свечи — реальные данные недоступны. "
            "Установи `yfinance` (`pip install yfinance`) для реальных котировок.",
            icon="⚠️"
        )

    # ── Построение графика ───────────────────────────────────────────────────
    if view_mode == "Одна сделка":
        fig = build_trade_chart(
            df=candle_data.df,
            trade=trade_row,
            source=candle_data.source,
            show_volume=show_vol,
        )
        fig.update_layout(height=520)
        st.plotly_chart(fig, use_container_width=True,
                        config={"scrollZoom": True, "displayModeBar": True,
                                "modeBarButtonsToRemove": ["lasso2d", "select2d"]})

        # ── Карточка сделки под графиком ─────────────────────────────────────
        st.divider()
        st.markdown("#### Детали сделки")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Символ",    trade_row.get("symbol", "—"))
        c2.metric("Направление", (trade_row.get("direction") or "—").upper())
        c3.metric("Вход",      f"{trade_row.get('entry_price', '—')}")
        c4.metric("SL",        f"{trade_row.get('sl_price') or '—'}")
        c5.metric("TP",        f"{trade_row.get('tp_price') or '—'}")

        pnl_val = trade_row.get("net_pnl")
        rr_val  = trade_row.get("risk_reward") or trade_row.get("planned_rr")
        c6.metric("Net P&L",   f"{pnl_val:+.2f}$" if pnl_val is not None else "—")

        c7, c8, c9, c10 = st.columns(4)
        c7.metric("Pips",    trade_row.get("pips") or "—")
        c8.metric("R:R",     f"{rr_val:.2f}" if rr_val else "—")
        c9.metric("Сессия",  trade_row.get("trading_session") or "—")
        c10.metric("Тег",    trade_row.get("strategy_tag") or "—")

        if trade_row.get("comment"):
            st.markdown(f"**Комментарий:** {trade_row['comment']}")

    else:
        # Multi-trade view
        sym_trades = df_all[df_all["symbol"] == sel_sym].to_dict("records")
        closed_trades = [t for t in sym_trades if t.get("exit_price")]

        fig = build_multi_chart(
            df=candle_data.df,
            trades=closed_trades,
            source=candle_data.source,
        )
        fig.update_layout(
            height=560,
            title=dict(
                text=f"{sel_sym}  ·  {len(sym_trades)} сделок  ·  "
                     f"{len(closed_trades)} закрытых",
                font=dict(size=12, color="#e2e8f0", family="IBM Plex Mono"),
            )
        )
        st.plotly_chart(fig, use_container_width=True,
                        config={"scrollZoom": True, "displayModeBar": True,
                                "modeBarButtonsToRemove": ["lasso2d", "select2d"]})

        # Мини-таблица сделок под графиком
        st.divider()
        st.markdown(f"#### Сделки по {sel_sym}")
        show_cols = ["id", "direction", "entry_price", "exit_price",
                     "sl_price", "tp_price", "lot_size", "net_pnl",
                     "pips", "planned_rr", "trading_session", "open_time"]
        show_cols = [c for c in show_cols if c in df_all.columns]
        sym_df    = df_all[df_all["symbol"] == sel_sym][show_cols]

        def _color_pnl(val):
            if pd.isna(val): return ""
            return "color: #00e5a0" if val > 0 else "color: #ff4d6d"

        st.dataframe(
            sym_df.style.applymap(_color_pnl, subset=["net_pnl"])
                        .format({"net_pnl": "{:+.2f}", "entry_price": "{:.5f}",
                                 "exit_price": "{:.5f}", "planned_rr": "{:.2f}"},
                                na_rep="—"),
            use_container_width=True, height=300,
        )

    # ── Подсказка по установке ────────────────────────────────────────────────
    with st.expander("ℹ️ Как подключить реальные котировки"):
        st.markdown("""
**Вариант 1 — yfinance (рекомендуется):**
```bash
pip install yfinance
```
Покрывает: форекс, крипто, акции, индексы, фьючерсы. Бесплатно, без регистрации.

---

**Вариант 2 — tvdatafeed (больше инструментов):**
```bash
pip install tvdatafeed
```
Использует гостевой режим TradingView. Иногда требует авторизации:
```python
# В файле .env добавь:
TV_USERNAME=your_tradingview_login
TV_PASSWORD=your_tradingview_password
```
Покрывает: всё что есть на TradingView (фьючерсы, криптобиржи, CFD).

---

**Поддерживаемые символы yfinance:**

| Наш формат | yfinance тикер |
|---|---|
| EURUSD | EURUSD=X |
| XAUUSD (GOLD) | GC=F |
| BTCUSD | BTC-USD |
| SPX500 | ^GSPC |
| NAS100 | ^NDX |
""")

# ════════════════════════════════════════════════════════════════════════════
# PAGE: AI ANALYSIS  (HardcodedAI + OpenAI/Ollama optional)
# ════════════════════════════════════════════════════════════════════════════
elif "AI Анализ" in page:
    st.markdown("## 🤖 AI Анализ")

    all_tr_ai = repo.get_all(limit=2000)
    all_dicts  = [t.to_dict() for t in all_tr_ai]
    closed_dicts = [t for t in all_dicts if t.get("net_pnl") is not None]

    # ── Провайдер ────────────────────────────────────────────────────────────
    if ai_svc.is_configured:
        st.success(f"✅ LLM подключён: **{ai_svc.provider_name}**", icon="🤖")
    else:
        st.info("🔧 Режим: **Hardcoded Rules** (без API). Добавь `OPENAI_API_KEY` в `.env` для AI.", icon="ℹ️")

    st.divider()
    ai_tab1, ai_tab2, ai_tab3 = st.tabs(["🔍 Одна сделка", "📊 Портфель + метрики", "⚠️ Риск-монитор"])

    # ── Tab 1: одна сделка ───────────────────────────────────────────────────
    with ai_tab1:
        if not closed_dicts:
            st.info("Нет закрытых сделок.")
        else:
            deposit_setting = st.number_input("Депозит ($) для расчёта риска", min_value=0.0, value=10000.0, step=500.0)

            labels = [
                f"#{t['id']}  {t['symbol']}  {(t.get('direction') or '').upper()}"
                f"  {(t.get('net_pnl') or 0):+.2f}$  {t.get('strategy_tag') or ''}"
                for t in closed_dicts
            ]
            sel_label = st.selectbox("Сделка:", labels)
            sel_id    = int(sel_label.lstrip("#").split(" ")[0])
            sel_trade = next(t for t in closed_dicts if t["id"] == sel_id)
            recent_10 = [t for t in closed_dicts if t["id"] < sel_id][-10:]

            # Карточка сделки
            c1,c2,c3,c4,c5,c6 = st.columns(6)
            c1.metric("Символ",      sel_trade.get("symbol","—"))
            c2.metric("Направление", (sel_trade.get("direction") or "—").upper())
            c3.metric("Вход",        sel_trade.get("entry_price","—"))
            c4.metric("Выход",       sel_trade.get("exit_price") or "—")
            c5.metric("Net PnL",     f"{sel_trade.get('net_pnl') or 0:+.2f}$")
            c6.metric("R:R план",    sel_trade.get("planned_rr") or "—")

            # Скриншот если есть
            sc_url = sel_trade.get("screenshot_url")
            if sc_url:
                import os as _os
                if _os.path.isfile(sc_url):
                    st.image(sc_url, caption="Скриншот сделки", width=600)
                else:
                    st.markdown(f"🔗 [Открыть график]({sc_url})")

            if st.button("🤖 Анализировать", type="primary"):
                with st.spinner("Анализирую..."):
                    if ai_svc.is_configured:
                        result = ai_svc.analyze_trade(sel_trade, recent_10)
                        feedback = result.get("feedback","")
                        tilt     = result.get("tilt_signals",[])
                    else:
                        feedback = hardcoded_ai.analyze_trade(sel_trade, recent_10, deposit_setting)
                        from services.ai_analyzer import _detect_tilt_signals
                        tilt = _detect_tilt_signals(recent_10 + [sel_trade])

                st.markdown("### 💬 Вердикт")
                st.markdown(feedback)

                if tilt:
                    st.markdown("### ⚠️ Риск-сигналы")
                    for s in tilt:
                        st.error(s, icon="⚠️")
                else:
                    st.success("Тильт-сигналов не обнаружено", icon="✅")

                if st.button("💾 Сохранить в БД", key="save_ai"):
                    repo.update_ai_feedback(sel_id, feedback, json.dumps(tilt, ensure_ascii=False))
                    st.success("Сохранено")

            saved = sel_trade.get("ai_feedback")
            if saved:
                with st.expander("📋 Сохранённый анализ"):
                    st.markdown(saved)

    # ── Tab 2: портфель + расширенные метрики ────────────────────────────────
    with ai_tab2:
        if len(closed_dicts) < 3:
            st.info("Нужно минимум 3 закрытые сделки.")
        else:
            metrics = compute_advanced_metrics(closed_dicts)

            # ── KPI Row 1 ──
            st.markdown("### 📐 Расширенные метрики")
            r1c1,r1c2,r1c3,r1c4 = st.columns(4)
            pf = metrics["profit_factor"]
            r1c1.metric("Profit Factor",    f"{pf:.2f}" if isinstance(pf,float) and pf!=float("inf") else "∞")
            r1c2.metric("Win Rate",         f"{metrics['win_rate']}%")
            r1c3.metric("Expectancy",       f"{metrics['expectancy']:+.2f}$",
                        delta=f"{metrics['expectancy_r']:+.3f}R")
            r1c4.metric("Net P&L",          f"{metrics['total_net_pnl']:+.2f}$")

            r2c1,r2c2,r2c3,r2c4 = st.columns(4)
            rf = metrics["recovery_factor"]
            r2c1.metric("Recovery Factor",  f"{rf:.2f}" if isinstance(rf,float) and rf!=float("inf") else "∞")
            r2c2.metric("Max Drawdown",     f"{metrics['max_drawdown']:.2f}$",
                        delta=f"{metrics['max_drawdown_pct']:.1f}% от пика", delta_color="inverse")
            r2c3.metric("Макс. серия +",    f"{metrics['max_win_streak']} побед")
            r2c4.metric("Макс. серия −",    f"{metrics['max_loss_streak']} убытков")

            r3c1,r3c2,r3c3,r3c4 = st.columns(4)
            hw = metrics.get("avg_hold_win_min")
            hl = metrics.get("avg_hold_loss_min")
            from core.metrics import _fmt_minutes
            r3c1.metric("Avg hold (win)",   _fmt_minutes(hw) if hw else "—")
            r3c2.metric("Avg hold (loss)",  _fmt_minutes(hl) if hl else "—")
            cs = metrics["current_streak"]
            streak_label = f"{'▲' if cs['type']=='win' else '▼'} {cs['length']}"
            r3c3.metric("Текущая серия",    streak_label)
            r3c4.metric("Сделок",           metrics["total_trades"])

            st.divider()

            # ── Equity curve with drawdown ──
            eq = metrics["equity_curve"]
            if eq:
                st.markdown("### 📈 Equity Curve + просадка")
                eq_df = pd.DataFrame(eq)
                eq_df["date"] = pd.to_datetime(eq_df["date"])
                eq_df["peak"] = eq_df["cumulative"].cummax()
                eq_df["drawdown"] = eq_df["cumulative"] - eq_df["peak"]

                fig_eq = go.Figure()
                fig_eq.add_trace(go.Scatter(
                    x=eq_df["date"], y=eq_df["cumulative"],
                    mode="lines", name="Equity",
                    line=dict(color="#00e5a0", width=2.5),
                    fill="tozeroy", fillcolor="rgba(0,229,160,0.07)",
                ))
                fig_eq.add_trace(go.Scatter(
                    x=eq_df["date"], y=eq_df["drawdown"],
                    mode="lines", name="Просадка",
                    line=dict(color="#ff4d6d", width=1.5, dash="dot"),
                    fill="tozeroy", fillcolor="rgba(255,77,109,0.07)",
                ))
                # Метка макс. просадки
                min_idx = eq_df["drawdown"].idxmin()
                if min_idx is not None:
                    fig_eq.add_annotation(
                        x=eq_df.loc[min_idx,"date"],
                        y=eq_df.loc[min_idx,"drawdown"],
                        text=f"Max DD: {eq_df.loc[min_idx,'drawdown']:.2f}$",
                        font=dict(color="#ff4d6d", size=9, family="IBM Plex Mono"),
                        showarrow=True, arrowcolor="#ff4d6d", arrowwidth=1,
                    )
                plotly_dark_layout(fig_eq, height=320)
                fig_eq.update_layout(xaxis_title="", yaxis_title="USD")
                st.plotly_chart(fig_eq, use_container_width=True, config={"displayModeBar":False})

            st.divider()

            # ── AI Portfolio analysis button ──
            if st.button("🤖 Сгенерировать анализ портфеля", type="primary"):
                with st.spinner("Анализирую..."):
                    by_sess = []
                    df_p = pd.DataFrame(closed_dicts)
                    if not df_p.empty and "trading_session" in df_p.columns:
                        sg = df_p.groupby("trading_session")["net_pnl"].sum().reset_index()
                        by_sess = [{"session": r["trading_session"], "total_pnl": round(r["net_pnl"],2)} for _,r in sg.iterrows()]

                    if ai_svc.is_configured:
                        analysis = ai_svc.analyze_portfolio(
                            stats=metrics,
                            by_symbol=repo.get_pnl_by_symbol(),
                            by_day=repo.get_pnl_by_day(),
                            by_hour=repo.get_pnl_by_hour(),
                            by_session=by_sess,
                            recent_trades=closed_dicts[-50:],
                        )
                    else:
                        analysis = hardcoded_ai.analyze_portfolio(
                            metrics=metrics,
                            by_symbol=repo.get_pnl_by_symbol(),
                            by_day=repo.get_pnl_by_day(),
                            by_hour=repo.get_pnl_by_hour(),
                            by_session=by_sess,
                        )

                st.markdown(analysis)
                ts_str = datetime.now().strftime("%Y%m%d_%H%M")
                st.download_button(
                    "📥 Скачать отчёт (.md)",
                    data=f"# Trading OS — Анализ портфеля\n*{datetime.now().strftime('%d.%m.%Y %H:%M')}*\n\n{analysis}",
                    file_name=f"portfolio_{ts_str}.md", mime="text/markdown",
                )

    # ── Tab 3: Risk monitor ───────────────────────────────────────────────────
    with ai_tab3:
        st.markdown("### ⚠️ Реальный мониторинг рисков")
        deposit_rm = st.number_input("Ваш депозит ($)", min_value=100.0, value=10000.0, step=500.0, key="dep_rm")

        if not closed_dicts:
            st.info("Нет данных.")
        else:
            from services.ai_analyzer import _detect_tilt_signals
            all_signals = _detect_tilt_signals(closed_dicts)

            if all_signals:
                for s in all_signals:
                    st.error(s, icon="🚨")
            else:
                st.success("✅ Активных риск-сигналов нет", icon="✅")

            st.divider()
            metrics_rm = compute_advanced_metrics(closed_dicts)

            # Светофор метрик
            st.markdown("#### 🚦 Светофор системы")
            checks = [
                ("Profit Factor",     metrics_rm["profit_factor"],  1.0, 1.5,   "{:.2f}"),
                ("Win Rate %",        metrics_rm["win_rate"],        40,  55,    "{:.1f}%"),
                ("Expectancy $",      metrics_rm["expectancy"],      0,   5,     "{:+.2f}$"),
                ("Recovery Factor",   metrics_rm["recovery_factor"], 1.0, 2.5,  "{:.2f}"),
                ("Max DD %",         -metrics_rm["max_drawdown_pct"],  -20, -10, "{:.1f}%"),
            ]
            for name, val, red_thresh, green_thresh, fmt in checks:
                if val == float("inf"):
                    color, icon_s = "🟢", "∞"
                else:
                    display = fmt.format(abs(val)) if "DD" in name else fmt.format(val)
                    if val < red_thresh:
                        color, icon_s = "🔴", display
                    elif val < green_thresh:
                        color, icon_s = "🟡", display
                    else:
                        color, icon_s = "🟢", display
                st.markdown(f"{color} **{name}**: `{icon_s}`")

            st.divider()
            # Лимиты дня
            st.markdown("#### 📅 Дневные лимиты")
            today_trades = [t for t in closed_dicts
                            if str(t.get("open_time",""))[:10] == date.today().isoformat()]
            today_pnl = sum(t.get("net_pnl",0) for t in today_trades)
            daily_loss_limit = deposit_rm * 0.03
            c_a, c_b, c_c = st.columns(3)
            c_a.metric("Сделок сегодня", len(today_trades))
            c_b.metric("PnL сегодня",    f"{today_pnl:+.2f}$")
            c_c.metric("Лимит убытка/день", f"-{daily_loss_limit:.2f}$")
            if today_pnl < -daily_loss_limit:
                st.error(f"🛑 СТОП! Превышен дневной лимит убытка (-{daily_loss_limit:.2f}$). Закрой терминал.", icon="🛑")
            elif today_pnl < -daily_loss_limit * 0.7:
                st.warning(f"⚠️ Ты достиг 70% дневного лимита убытка. Будь осторожен.", icon="⚠️")


# ════════════════════════════════════════════════════════════════════════════
# PAGE: CALENDAR
# ════════════════════════════════════════════════════════════════════════════
elif "Календарь" in page:
    st.markdown("## 📅 Календарь сделок")

    all_tr_cal = repo.get_all(limit=2000)
    all_cal_dicts = [t.to_dict() for t in all_tr_cal]

    if not all_cal_dicts:
        st.info("Нет сделок. Добавь первую через раздел 'Добавить сделку'.")
        st.stop()

    cal_data = build_calendar_data(all_cal_dicts)

    # ── Выбор месяца ─────────────────────────────────────────────────────────
    all_dates = sorted(cal_data.keys())
    months_available = sorted(set(d[:7] for d in all_dates), reverse=True)
    sel_month = st.selectbox("Месяц:", months_available) if months_available else date.today().strftime("%Y-%m")

    year, month = int(sel_month[:4]), int(sel_month[5:7])

    import calendar as cal_lib
    month_name = cal_lib.month_name[month]
    st.markdown(f"### {month_name} {year}")

    # ── Месячная статистика ───────────────────────────────────────────────────
    month_days = {k: v for k, v in cal_data.items() if k.startswith(sel_month)}
    month_pnl   = sum(v["total_pnl"] for v in month_days.values())
    month_count = sum(v["count"] for v in month_days.values())
    month_wins  = sum(v["win_count"] for v in month_days.values())

    sm1,sm2,sm3,sm4 = st.columns(4)
    sm1.metric("P&L за месяц", f"{month_pnl:+.2f}$")
    sm2.metric("Сделок",       month_count)
    sm3.metric("Прибыльных",   month_wins)
    sm4.metric("WR месяца",    f"{month_wins/month_count*100:.0f}%" if month_count else "—")

    st.divider()

    # ── Календарная сетка ─────────────────────────────────────────────────────
    # Строим таблицу: строки = недели, столбцы = Пн-Вс
    first_day = date(year, month, 1)
    last_day  = date(year, month, cal_lib.monthrange(year, month)[1])
    # Начинаем с понедельника недели, в которую попадает первый день
    start_day = first_day - timedelta(days=first_day.weekday())

    day_headers = ["Пн","Вт","Ср","Чт","Пт","Сб","Вс"]
    cols = st.columns(7)
    for i, h in enumerate(day_headers):
        cols[i].markdown(f"<div style='text-align:center;color:#64748b;font-size:0.75rem;font-weight:700;letter-spacing:.1em'>{h}</div>", unsafe_allow_html=True)

    cur = start_day
    while cur <= last_day or cur.weekday() != 0:
        week_cols = st.columns(7)
        for wd in range(7):
            d_str = cur.strftime("%Y-%m-%d")
            is_current_month = (cur.month == month)
            day_info = cal_data.get(d_str)

            with week_cols[wd]:
                if not is_current_month:
                    st.markdown(f"<div style='min-height:60px;padding:4px;border-radius:6px;background:#0d0f14;color:#1f2433;font-family:IBM Plex Mono;font-size:0.8rem'>{cur.day}</div>", unsafe_allow_html=True)
                elif day_info:
                    pnl_day  = day_info["total_pnl"]
                    cnt_day  = day_info["count"]
                    bg_color = "rgba(0,229,160,0.15)" if pnl_day >= 0 else "rgba(255,77,109,0.15)"
                    pnl_color= "#00e5a0" if pnl_day >= 0 else "#ff4d6d"
                    pnl_sign = "+" if pnl_day >= 0 else ""
                    border   = "1px solid rgba(0,229,160,0.3)" if pnl_day >= 0 else "1px solid rgba(255,77,109,0.3)"
                    is_today = (cur == date.today())
                    today_border = "2px solid #ffd166" if is_today else border

                    st.markdown(
                        f"""<div style='min-height:64px;padding:5px 6px;border-radius:7px;
                            background:{bg_color};border:{today_border};cursor:pointer;
                            font-family:IBM Plex Mono'>
                            <div style='font-size:0.72rem;color:#64748b'>{cur.day}</div>
                            <div style='font-size:0.85rem;font-weight:700;color:{pnl_color}'>{pnl_sign}{pnl_day:.2f}$</div>
                            <div style='font-size:0.65rem;color:#64748b'>{cnt_day} сд.</div>
                        </div>""",
                        unsafe_allow_html=True
                    )
                else:
                    is_today = (cur == date.today())
                    border_t = "1px solid #ffd166" if is_today else "1px solid #1f2433"
                    st.markdown(
                        f"""<div style='min-height:64px;padding:5px 6px;border-radius:7px;
                            background:#151820;border:{border_t};font-family:IBM Plex Mono'>
                            <div style='font-size:0.72rem;color:#64748b'>{cur.day}</div>
                        </div>""",
                        unsafe_allow_html=True
                    )
            cur += timedelta(days=1)
            if cur.weekday() == 0 and cur > last_day:
                break

    st.divider()

    # ── Детализация по выбранному дню ─────────────────────────────────────────
    st.markdown("### 🔍 Детализация дня")
    trading_days = sorted([d for d in cal_data if d.startswith(sel_month)], reverse=True)

    if trading_days:
        sel_day = st.selectbox(
            "Выбери день:",
            trading_days,
            format_func=lambda d: f"{d}  ·  PnL {cal_data[d]['total_pnl']:+.2f}$  ·  {cal_data[d]['count']} сделок"
        )
        day_trades = cal_data[sel_day]["trades"]

        # Итог дня
        dp1, dp2, dp3, dp4 = st.columns(4)
        dp1.metric("P&L дня",        f"{cal_data[sel_day]['total_pnl']:+.2f}$")
        dp2.metric("Сделок",         cal_data[sel_day]["count"])
        dp3.metric("Прибыльных",     cal_data[sel_day]["win_count"])
        day_wr = cal_data[sel_day]["win_count"] / max(cal_data[sel_day]["count"],1) * 100
        dp4.metric("WR дня",         f"{day_wr:.0f}%")

        # Список сделок дня
        for t in sorted(day_trades, key=lambda x: str(x.get("open_time",""))):
            pnl  = t.get("net_pnl") or 0
            emj  = "🟢" if pnl >= 0 else "🔴"
            rr   = t.get("planned_rr")
            tag  = t.get("strategy_tag") or ""
            sc   = t.get("screenshot_url")
            tv_link = f"  [🔗 TV]({sc})" if sc and sc.startswith("http") else ""

            with st.expander(f"{emj} #{t['id']}  {t['symbol']}  {(t.get('direction') or '').upper()}  {pnl:+.2f}$  {tag}{tv_link}"):
                ec1,ec2,ec3,ec4,ec5 = st.columns(5)
                ec1.metric("Вход",  t.get("entry_price","—"))
                ec2.metric("Выход", t.get("exit_price") or "—")
                ec3.metric("SL",    t.get("sl_price") or "—")
                ec4.metric("TP",    t.get("tp_price") or "—")
                ec5.metric("R:R",   f"{rr:.2f}" if rr else "—")

                col_info1, col_info2 = st.columns(2)
                col_info1.caption(f"Сессия: {t.get('trading_session') or '—'}  ·  Лот: {t.get('lot_size')}")
                col_info2.caption(f"Pips: {t.get('pips') or '—'}")

                if t.get("comment"):
                    st.markdown(f"💬 *{t['comment']}*")

                # Показываем скриншот если файл
                import os as _os2
                if sc:
                    if _os2.path.isfile(sc):
                        st.image(sc, use_column_width=True)
                    elif sc.startswith("http"):
                        st.markdown(f"[🔗 Открыть график TradingView]({sc})")

                # Быстрый AI-анализ прямо из календаря
                if st.button(f"🤖 Анализ", key=f"cal_ai_{t['id']}"):
                    recent_ctx = [x for x in all_cal_dicts if x.get("id",0) < t["id"]][-10:]
                    verdict = hardcoded_ai.analyze_trade(t, recent_ctx)
                    st.markdown(verdict)
    else:
        st.info("В этом месяце нет сделок.")

    # ── Мини equity за месяц ──────────────────────────────────────────────────
    if month_days:
        st.divider()
        st.markdown("### 📈 Доходность по дням месяца")
        sorted_mdays = sorted(month_days.items())
        cum = 0.0
        day_labels, day_pnls, cum_pnls, colors = [], [], [], []
        for d, v in sorted_mdays:
            cum += v["total_pnl"]
            day_labels.append(d[8:])
            day_pnls.append(v["total_pnl"])
            cum_pnls.append(round(cum, 2))
            colors.append("#00e5a0" if v["total_pnl"] >= 0 else "#ff4d6d")

        fig_cal = go.Figure()
        fig_cal.add_trace(go.Bar(
            x=day_labels, y=day_pnls,
            marker_color=colors, name="PnL/день",
            text=[f"{p:+.2f}" for p in day_pnls], textposition="outside",
        ))
        fig_cal.add_trace(go.Scatter(
            x=day_labels, y=cum_pnls,
            mode="lines+markers", name="Накопленный PnL",
            line=dict(color="#ffd166", width=2),
            yaxis="y2",
        ))
        plotly_dark_layout(fig_cal, height=300)
        fig_cal.update_layout(
            yaxis2=dict(overlaying="y", side="right",
                        gridcolor="#1f2433", tickfont_color="#64748b"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        st.plotly_chart(fig_cal, use_container_width=True, config={"displayModeBar":False})

# ════════════════════════════════════════════════════════════════════════════
# PAGE: BACKUP
# ════════════════════════════════════════════════════════════════════════════
elif "Бэкап" in page:
    st.markdown("## ☁️ Google Drive Бэкап")

    status = backup_svc.status

    # ── Статус ──────────────────────────────────────────────────────────────
    col_st1, col_st2 = st.columns(2)

    with col_st1:
        st.markdown("### Статус подключения")
        if status["configured"]:
            st.success("✅ Google Drive настроен", icon="☁️")
        else:
            st.error("❌ Не настроен", icon="☁️")
            st.markdown("""
**Инструкция по настройке:**

1. Зайди на [console.cloud.google.com](https://console.cloud.google.com)
2. Создай новый проект
3. Включи **Google Drive API**
4. Создай **OAuth 2.0 credentials** (Desktop App)
5. Скачай файл → переименуй в `credentials.json`
6. Положи его в корень проекта рядом с `.env`
7. Запусти `python -c "from services.gdrive_backup import GoogleDriveBackup; GoogleDriveBackup().backup_now(async_mode=False)"`
8. Откроется браузер → авторизуйся → создастся `token.json`

После этого бэкапы работают автоматически.
""")

    with col_st2:
        st.markdown("### Последний бэкап")
        last = status.get("last_backup")
        last_status = status.get("last_status", "never")

        if last:
            st.metric("Время", last.replace("T", " ")[:19])
        else:
            st.metric("Время", "—")

        if last_status == "success":
            st.success(f"Статус: {last_status}")
        elif last_status == "never":
            st.info("Бэкапов ещё не было в этой сессии")
        else:
            st.error(f"Статус: {last_status}")

        st.caption(f"Папка: **{status['folder_name']}**")
        st.caption(f"БД: `{status['db_path']}`")

    st.divider()

    # ── Ручной бэкап ─────────────────────────────────────────────────────────
    col_b1, col_b2 = st.columns(2)

    with col_b1:
        st.markdown("### Ручной бэкап")
        if st.button("☁️ Загрузить в Drive сейчас", disabled=not status["configured"], type="primary"):
            with st.spinner("Загружаю БД в Google Drive..."):
                ok = backup_svc.backup_now(async_mode=False)
            if ok:
                st.success("✅ Бэкап успешно загружен!")
            else:
                st.error("❌ Ошибка бэкапа. Проверь логи.")

    with col_b2:
        st.markdown("### Восстановление")
        if st.button("📥 Скачать последний бэкап", disabled=not status["configured"]):
            with st.spinner("Скачиваю из Drive..."):
                ok = backup_svc.restore_latest()
            if ok:
                import os as _os
                restored = _os.path.abspath("trading_journal.restored.db")
                st.success(f"✅ Восстановлено → `{restored}`")
                st.warning("⚠️ Чтобы использовать — скопируй файл как `trading_journal.db` и перезапусти приложение.")
            else:
                st.error("❌ Ошибка восстановления.")

    st.divider()

    # ── Список версий ─────────────────────────────────────────────────────────
    st.markdown("### Версии в Google Drive")
    if status["configured"]:
        if st.button("🔄 Обновить список"):
            with st.spinner("Получаю список..."):
                versions = backup_svc.list_backups()
            if versions:
                v_df = pd.DataFrame(versions)[["name", "createdTime", "size"]].copy()
                v_df["size_kb"] = v_df["size"].apply(
                    lambda x: f"{int(x)/1024:.1f} KB" if x else "—"
                )
                v_df = v_df.rename(columns={"name": "Файл", "createdTime": "Создан", "size_kb": "Размер"})
                st.dataframe(v_df[["Файл", "Создан", "Размер"]], use_container_width=True)
                st.caption(f"Хранится до {backup_svc.max_versions} последних версий")
            else:
                st.info("Бэкапов в Drive нет или папка пуста.")
    else:
        st.info("Настрой Google Drive для просмотра версий.")

    st.divider()

    # ── Настройки ─────────────────────────────────────────────────────────────
    with st.expander("⚙️ Настройки бэкапа"):
        st.markdown("""
**Переменные окружения (.env):**
```env
# Google Drive credentials
GDRIVE_CREDENTIALS=credentials.json
GDRIVE_TOKEN=token.json
GDRIVE_MAX_VERSIONS=10

# Service Account (для серверов/VPS без браузера):
# GDRIVE_SERVICE_ACCOUNT_FILE=service_account.json
```

**Автоматический бэкап:**
Чтобы бэкап запускался автоматически при каждом изменении БД,
добавь вызов `backup_svc.backup_after_change()` в конец методов
`add_from_text` и `close_trade` в `core/repository.py`.

**Cron-бэкап (альтернатива):**
```bash
# Каждый час:
0 * * * * cd /path/to/trading_os && python -c "
from services.gdrive_backup import GoogleDriveBackup
GoogleDriveBackup().backup_now(async_mode=False)
"
```
""")

