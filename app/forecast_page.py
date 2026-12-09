"""Страница «Прогноз»: станция (из списка или кликом по карте) и дата — сутки по часам, «часы» загруженности, неделя."""

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D

# цвета линий метро (как на схеме MTA)
LINE_COLORS = {**dict.fromkeys("123", "#EE352E"), **dict.fromkeys("456", "#00933C"), "7": "#B933AD",
               **dict.fromkeys("ACE", "#0039A6"), **dict.fromkeys("BDFM", "#FF6319"), "G": "#6CBE45",
               **dict.fromkeys("JZ", "#996633"), "L": "#A7A9AC", **dict.fromkeys("NQRW", "#FCCC0A"), "S": "#808183"}
LINE_ORDER = "1234567ACEBDFMGJZLNQRWS"
MAP_LINE = {"#0039A6": "#2f6fe0", "#996633": "#b07a43"}          # чуть ярче на тёмном фоне
LEVELS = [(0.25, "свободно", "#cfe8d4"), (0.55, "умеренно", "#f6dc93"), (0.85, "людно", "#f2a15f"), (9.0, "очень людно", "#d64a3b")]
HOLIDAYS = {"2026-07-03": "выходной в честь Дня независимости", "2026-07-04": "День независимости",
            "2026-09-07": "День труда"}
BG = "#0e1621"
CSS = """
<style>
.bullets span {display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px;
  border-radius:50%; color:#fff; font-weight:700; font-size:15px; margin:0 5px 5px 0;}
.chip {display:inline-block; padding:4px 12px; border-radius:14px; background:#f1f0eb; color:#3a3934;
  font-size:0.9rem; margin:0 6px 6px 0;}
.chip.hot {background:#fde3dc; color:#8f2a1d;}
.hero {font-size:2.4rem; font-weight:700; line-height:1.15; margin:2px 0; color:#1f1f1f;}
.hero-sub {color:#77756c; font-size:0.95rem;}
.levels span {display:inline-block; width:14px; height:14px; border-radius:3px; margin:0 5px -2px 12px;}
.card {border:1px solid #e6e4dd; border-radius:14px; padding:18px 20px 10px 20px; background:#fff;}
.st-name {font-size:1.6rem; font-weight:700; line-height:1.2; margin-bottom:8px;}
</style>
"""


def bullets(lines: str) -> str:
    out = []
    for ln in [x.strip() for x in str(lines).split(",") if x.strip()]:
        col = LINE_COLORS.get(ln, "#808183")
        fg = "#1f1f1f" if col == "#FCCC0A" else "#fff"
        out.append(f'<span style="background:{col};color:{fg}">{ln}</span>')
    return '<div class="bullets">' + "".join(out) + "</div>"


def level_of(v, ref):
    r = v / max(ref, 1.0)
    for thr, name, col in LEVELS:
        if r < thr:
            return name, col
    return LEVELS[-1][1], LEVELS[-1][2]


def num(x):
    return f"{x:,.0f}".replace(",", " ")


@st.cache_data
def colored_edges():
    """Рёбра схемы, раскрашенные по общей линии двух станций: {цвет: (xs, ys)}."""
    stn, e = D.stations(), D.edges()
    lines = [set(x.strip() for x in str(v).split(",") if x.strip()) for v in stn["lines"]]
    out = {}
    for i, j in e:
        common = lines[i] & lines[j]
        ln = min(common, key=LINE_ORDER.find) if common else None
        col = MAP_LINE.get(LINE_COLORS.get(ln, "#5a6473"), LINE_COLORS.get(ln, "#5a6473"))
        xs, ys = out.setdefault(col, ([], []))
        xs += [stn["lon"].iat[i], stn["lon"].iat[j], None]
        ys += [stn["lat"].iat[i], stn["lat"].iat[j], None]
    return out


def _pick_station():
    """Клик по карте: выбрать станцию в списке (вызывается до перерисовки страницы)."""
    ev = st.session_state.get("fc_map")
    sel = ev.get("selection", {}) if isinstance(ev, dict) else getattr(ev, "selection", {})
    pts = (sel.get("points", []) if isinstance(sel, dict) else getattr(sel, "points", [])) or []
    for pt in pts:
        cd = pt.get("customdata")
        if cd:
            sid = cd[0] if isinstance(cd, (list, tuple)) else cd
            st.session_state["fc_station"] = sid
            st.session_state["station_id"] = sid
            return


def station_map(day, j_sel):
    """Тёмная схема метро: линии в цветах MTA, станции светятся по ожидаемой загрузке дня к обычной."""
    s, stn = D.series(), D.stations()
    sl = D.day_slice(day)
    tot = np.nansum(s["da_hyb"][sl], 0)
    usual = np.nansum(s["norm"][sl], 0)
    rel = 100 * (tot / np.maximum(usual, 1) - 1)
    size = 3.5 + 11 * np.sqrt(tot / max(tot.max(), 1))
    scale = [[0, "#3b82f6"], [0.5, "#f3f0e6"], [1, "#ff5a3c"]]
    fig = go.Figure()
    for col, (xs, ys) in colored_edges().items():
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=col, width=3.2), opacity=0.9,
                        hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=stn["lon"], y=stn["lat"], mode="markers", hoverinfo="skip", showlegend=False,       # свечение
                    marker=dict(size=size * 2.0, color=rel, colorscale=scale, cmin=-40, cmax=40, opacity=0.13, line=dict(width=0)))
    fig.add_scatter(x=stn["lon"], y=stn["lat"], mode="markers", showlegend=False,
                    customdata=np.stack([stn["id"], stn["short"], np.round(tot), rel.round()], 1),
                    hovertemplate="<b>%{customdata[1]}</b><br>прогноз на день: %{customdata[2]:,.0f} входов"
                                  "<br>к обычному: %{customdata[3]:+.0f}%<extra></extra>",
                    marker=dict(size=size, color=rel, colorscale=scale, cmin=-40, cmax=40, line=dict(width=0.6, color=BG),
                                colorbar=dict(title=dict(text="к обычному", font=dict(color="#c9ced6")), ticksuffix="%",
                                              tickfont=dict(color="#c9ced6"), thickness=10, len=0.5, x=0.98)))
    x0, y0 = stn["lon"].iat[j_sel], stn["lat"].iat[j_sel]
    for sz, op in ((46, 0.12), (30, 0.25)):
        fig.add_scatter(x=[x0], y=[y0], mode="markers", hoverinfo="skip", showlegend=False,
                        marker=dict(size=sz, color="#ffffff", opacity=op, line=dict(width=0)))
    fig.add_scatter(x=[x0], y=[y0], mode="markers", hoverinfo="skip", showlegend=False,
                    marker=dict(size=14, color="#ffffff", line=dict(width=3, color="#ffd23f")))
    fig.add_annotation(x=x0, y=y0, text=stn["short"].iat[j_sel], showarrow=True, arrowcolor="#ffd23f", arrowwidth=1.5,
                       ax=60 if x0 < -73.9 else -60, ay=-40, bgcolor="#1d2733", bordercolor="#ffd23f", borderpad=5,
                       font=dict(color="#ffffff", size=13))
    fig.update_xaxes(visible=False, range=[-74.07, -73.73])
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.32, range=[40.55, 40.92])
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor=BG, paper_bgcolor=BG,
                      dragmode="pan", hoverlabel=dict(bgcolor="#1d2733", font_color="#fff"))
    return fig


def clock(p, ref):
    """«Часы» загруженности: 24 сектора, длина — прогноз, цвет — уровень загруженности."""
    cols = [level_of(v, ref)[1] for v in p]
    fig = go.Figure(go.Barpolar(r=p, theta=np.arange(len(p)) * 15 + 7.5, width=[14] * len(p),
                                marker=dict(color=cols, line=dict(color="white", width=1)), customdata=np.arange(len(p)),
                                hovertemplate="%{customdata:02d}:00 — %{r:.0f} входов<extra></extra>"))
    fig.update_layout(height=360, margin=dict(l=30, r=30, t=20, b=20), showlegend=False,
                      polar=dict(bgcolor="white",
                                 angularaxis=dict(direction="clockwise", rotation=90, tickmode="array",
                                                  tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                                                  ticktext=["0", "3", "6", "9", "12", "15", "18", "21"],
                                                  gridcolor="#ecebe6", linecolor="#d9d7cf"),
                                 radialaxis=dict(showticklabels=False, gridcolor="#f1f0eb", linecolor="#f1f0eb")))
    return fig


def page():
    st.markdown(CSS, unsafe_allow_html=True)
    s, stn = D.series(), D.stations()
    days = D.days()
    first, last = days[0].date(), days[-1].date()
    ids = list(stn.sort_values("name")["id"])
    if "fc_station" not in st.session_state:
        st.session_state["fc_station"] = st.session_state.get("station_id", stn.loc[stn["weekday_entries"].idxmax(), "id"])

    st.title("Прогноз для станции")
    c1, c2 = st.columns([3, 2])
    with c1:
        sid = st.selectbox("Станция — выберите в списке или нажмите на неё на карте", ids,
                           format_func=lambda i: stn.set_index("id").loc[i, "name"], key="fc_station")
        st.session_state["station_id"] = sid
    with c2:
        d = st.date_input("Дата", value=date(2026, 7, 14), min_value=first, max_value=last, format="DD.MM.YYYY", key="fc_date")
    day = pd.Timestamp(d)
    j = int(np.where(stn["id"] == sid)[0][0])
    row = stn.iloc[j]

    sl = D.day_slice(day)
    hrs = np.arange(sl.stop - sl.start)
    p = np.nan_to_num(s["da_hyb"][sl, j])
    y = s["actual"][sl, j]
    n = s["norm"][sl, j]
    lo_r, hi_r = s["band_da"][:, j]
    lo, hi = np.clip((p + D.EPS) * lo_r - D.EPS, 0, None), np.clip((p + D.EPS) * hi_r - D.EPS, 0, None)
    ref = float(np.nanpercentile(s["da_hyb"][:, j], 97))                 # «очень людно» — около обычного пика станции
    total, usual = p.sum(), np.nansum(n)

    m1, m2 = st.columns([3, 2], gap="medium")
    with m1:
        st.plotly_chart(station_map(day, j), use_container_width=True, key="fc_map", on_select=_pick_station,
                        selection_mode="points", config={"displayModeBar": False, "scrollZoom": True})
        st.caption("Цвет станции — ожидаемая загрузка дня относительно обычной (красный — больше, синий — меньше), "
                   "размер — число входов. Колесо мыши — масштаб, перетаскивание — сдвиг, двойной клик — исходный вид.")
    with m2:
        peak = int(np.argmax(p))
        win, dh = 3, np.arange(6, min(23, len(p)))
        sums = [p[h:h + win].sum() for h in dh[:-win + 1]] if len(dh) >= win else [0]
        calm = int(dh[int(np.argmin(sums))]) if len(dh) >= win else 0
        chips = [f'<span class="chip">{D.fmt_day(day)}</span>', f'<span class="chip">{row["borough"]}</span>']
        key = f"{day:%Y-%m-%d}"
        if key in HOLIDAYS:
            chips.append(f'<span class="chip hot">{HOLIDAYS[key]}</span>')
        elif day.dayofweek >= 5:
            chips.append('<span class="chip">выходной</span>')
        ev = D.events()
        if row["venue"] and len(ev):
            e = ev[(ev["kind"].map(D.KIND_VENUE) == row["venue"]) & (ev["start"].dt.normalize() == day)]
            for _, r in e.iterrows():
                chips.append(f'<span class="chip hot">{row["venue"]}: событие в {r["start"]:%H:%M}'
                             + ("" if r["status"] == "final" else " (перенесено)") + "</span>")
        chg = f"{(total / max(usual, 1) - 1) * 100:+.0f}%".replace("-", "−")
        st.markdown(
            f'<div class="card"><div class="st-name">{row["short"]}</div>{bullets(row["lines"])}{"".join(chips)}'
            f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px 18px;margin:14px 0 8px 0">'
            f'<div><div class="hero-sub">Ожидается за сутки</div><div class="hero">{num(total)}</div><div class="hero-sub">входов</div></div>'
            f'<div><div class="hero-sub">К обычному дню</div><div class="hero">{chg}</div><div class="hero-sub">обычно ≈ {num(usual)}</div></div>'
            f'<div><div class="hero-sub">Пик</div><div class="hero">{peak:02d}:00</div><div class="hero-sub">≈ {num(p[peak])} входов за час</div></div>'
            f'<div><div class="hero-sub">Спокойнее всего днём</div><div class="hero">{calm:02d}–{calm + win:02d}</div>'
            f'<div class="hero-sub">между 6 и 23 часами</div></div></div></div>', unsafe_allow_html=True)
        st.plotly_chart(clock(p, ref), use_container_width=True, config={"displayModeBar": False})
        st.markdown('<div class="hero-sub" style="text-align:center">Сутки по кругу, как на циферблате: '
                    'длина сектора — прогноз входов за час</div>', unsafe_allow_html=True)

    st.subheader("Сутки по часам")
    show_actual = st.toggle("Показать, что было на самом деле", value=True)
    cols = [level_of(v, ref)[1] for v in p]
    names = [level_of(v, ref)[0] for v in p]
    fig = go.Figure()
    fig.add_bar(x=hrs, y=p, marker=dict(color=cols, cornerradius=4), name="прогноз", showlegend=False,
                error_y=dict(type="data", symmetric=False, array=hi - p, arrayminus=p - lo, color="#8d8b83", thickness=1, width=3),
                customdata=np.stack([names, lo.round(), hi.round()], 1),
                hovertemplate="%{x}:00 — прогноз %{y:.0f} (%{customdata[1]}–%{customdata[2]}), %{customdata[0]}<extra></extra>")
    fig.add_scatter(x=hrs, y=n, mode="lines", name="обычный день", line=dict(color="#9a988f", dash="dot", width=1.5, shape="hvh"),
                    hovertemplate="обычно %{y:.0f}<extra></extra>")
    if show_actual:
        fig.add_scatter(x=hrs, y=y, mode="lines+markers", name="было на самом деле", line=dict(color="#1f1f1f", width=2),
                        marker=dict(size=6), hovertemplate="факт %{y:.0f}<extra></extra>")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", bargap=0.15,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="x unified", font=dict(size=13))
    fig.update_xaxes(title="час", tickvals=list(range(0, 24, 2)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)])
    fig.update_yaxes(title="входов в час", gridcolor="#ecebe6", rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="levels hero-sub">Загруженность — по сравнению с обычным пиком станции:'
                + "".join(f'<span style="background:{c}"></span>{nm}' for _, nm, c in LEVELS) +
                ' · усы — 80%-интервал прогноза · прогноз сделан в 00:00 этого дня</div>', unsafe_allow_html=True)
    if show_actual and np.nansum(y) > 0:
        err = abs(total - np.nansum(y)) / np.nansum(y)
        st.caption(f"Факт за сутки: {num(np.nansum(y))} входов — прогноз на сутки ошибся на {err * 100:.1f}%".replace(".", ",") + ".")

    st.subheader("Неделя на этой станции")
    mon = day - pd.Timedelta(days=day.dayofweek)
    z, labels = [], []
    for k in range(7):
        w = mon + pd.Timedelta(days=k)
        if w < days[0] or w > days[-1]:
            continue
        ws = D.day_slice(w)
        v = np.full(24, np.nan)
        v[:ws.stop - ws.start] = s["da_hyb"][ws, j]
        z.append(v)
        labels.append(("▶ " if w == day else "") + D.fmt_day(w))
    hm = go.Figure(go.Heatmap(z=z, x=[f"{h:02d}" for h in range(24)], y=labels,
                              colorscale=[[0, "#f4f8fd"], [0.5, "#7fb0e6"], [1, "#123f7a"]],
                              hovertemplate="%{y}, %{x}:00 — %{z:.0f} входов<extra></extra>", xgap=2, ygap=2,
                              colorbar=dict(title="входов<br>в час", thickness=12)))
    hm.update_layout(height=60 + 38 * len(z), margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", font=dict(size=13))
    hm.update_yaxes(autorange="reversed")
    hm.update_xaxes(tickvals=[f"{h:02d}" for h in range(0, 24, 2)], ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)])
    st.plotly_chart(hm, use_container_width=True, config={"displayModeBar": False})
    st.caption("Доступны дни тестового периода (1 июля – 24 сентября 2026): модель их не видела, "
               "поэтому прогноз можно сравнить с тем, что было на самом деле.")
