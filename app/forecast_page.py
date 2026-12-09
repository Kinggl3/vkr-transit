"""Страница «Прогноз»: выбранная станция и дата — сутки по часам, загруженность, неделя вокруг."""

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D

# цвета линий метро (как на схеме MTA) — для значков линий
LINE_COLORS = {**dict.fromkeys("123", "#EE352E"), **dict.fromkeys("456", "#00933C"), "7": "#B933AD",
               **dict.fromkeys("ACE", "#0039A6"), **dict.fromkeys("BDFM", "#FF6319"), "G": "#6CBE45",
               **dict.fromkeys("JZ", "#996633"), "L": "#A7A9AC", **dict.fromkeys("NQRW", "#FCCC0A"), "S": "#808183"}
LEVELS = [(0.25, "свободно", "#cfe8d4"), (0.55, "умеренно", "#f6dc93"), (0.85, "людно", "#f2a15f"), (9.0, "очень людно", "#d64a3b")]
HOLIDAYS = {"2026-07-03": "выходной в честь Дня независимости", "2026-07-04": "День независимости",
            "2026-09-07": "День труда"}
CSS = """
<style>
.bullets span {display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px;
  border-radius:50%; color:#fff; font-weight:700; font-size:15px; margin-right:5px;}
.chip {display:inline-block; padding:4px 12px; border-radius:14px; background:#f1f0eb; color:#3a3934;
  font-size:0.9rem; margin:0 6px 6px 0;}
.chip.hot {background:#fde3dc; color:#8f2a1d;}
.hero {font-size:2.6rem; font-weight:700; line-height:1.15; margin:2px 0; color:#1f1f1f;}
.hero-sub {color:#77756c; font-size:0.95rem;}
.levels span {display:inline-block; width:14px; height:14px; border-radius:3px; margin:0 5px -2px 12px;}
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


def mini_map(j):
    stn = D.stations()
    fig = go.Figure()
    from views import network_trace
    fig.add_trace(network_trace())
    fig.add_scatter(x=stn["lon"], y=stn["lat"], mode="markers", marker=dict(size=4, color="#bdbbb3"),
                    hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[stn["lon"].iat[j]], y=[stn["lat"].iat[j]], mode="markers",
                    marker=dict(size=22, color="rgba(42,120,214,0.25)", line=dict(width=0)), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[stn["lon"].iat[j]], y=[stn["lat"].iat[j]], mode="markers",
                    marker=dict(size=10, color="#2a78d6", line=dict(width=2, color="white")), hoverinfo="skip", showlegend=False)
    fig.update_xaxes(visible=False, range=[-74.06, -73.74])
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.32, range=[40.56, 40.91])
    fig.update_layout(height=240, margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="white")
    return fig


def page():
    st.markdown(CSS, unsafe_allow_html=True)
    s, stn = D.series(), D.stations()
    days = D.days()
    first, last = days[0].date(), days[-1].date()

    st.title("Прогноз для станции")
    c1, c2 = st.columns([3, 2])
    with c1:
        order = stn.sort_values("name")
        ids = list(order["id"])
        default = st.session_state.get("station_id", stn.loc[stn["weekday_entries"].idxmax(), "id"])
        sid = st.selectbox("Станция", ids, index=ids.index(default) if default in ids else 0,
                           format_func=lambda i: stn.set_index("id").loc[i, "name"], key="fc_station")
        st.session_state["station_id"] = sid
    with c2:
        d = st.date_input("Дата", value=date(2026, 7, 14), min_value=first, max_value=last, format="DD.MM.YYYY", key="fc_date")
    st.markdown('<div class="hero-sub">Доступны дни тестового периода (1 июля – 24 сентября 2026): модель их не видела, '
                'поэтому прогноз можно сравнить с тем, что было на самом деле. Прогноз сделан в 00:00 этого дня на 24 часа вперёд.</div>',
                unsafe_allow_html=True)

    j = int(np.where(stn["id"] == sid)[0][0])
    row = stn.iloc[j]
    day = pd.Timestamp(d)
    sl = D.day_slice(day)
    hrs = np.arange(sl.stop - sl.start)
    p = np.nan_to_num(s["da_hyb"][sl, j])
    y = s["actual"][sl, j]
    n = s["norm"][sl, j]
    lo_r, hi_r = s["band_da"][:, j]
    lo, hi = np.clip((p + D.EPS) * lo_r - D.EPS, 0, None), np.clip((p + D.EPS) * hi_r - D.EPS, 0, None)
    ref = float(np.nanpercentile(s["da_hyb"][:, j], 97))                 # «очень людно» — около обычного пика станции

    # шапка: станция, линии, контекст дня
    st.markdown("&nbsp;", unsafe_allow_html=True)
    h1, h2 = st.columns([3, 2])
    with h1:
        st.subheader(row["short"])
        st.markdown(bullets(row["lines"]), unsafe_allow_html=True)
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
                txt = f'{row["venue"]}: событие в {r["start"]:%H:%M}'
                txt += "" if r["status"] == "final" else " (перенесено)"
                chips.append(f'<span class="chip hot">{txt}</span>')
        st.markdown("".join(chips), unsafe_allow_html=True)
    with h2:
        st.plotly_chart(mini_map(j), use_container_width=True, config={"displayModeBar": False})

    # главные цифры
    total, usual = p.sum(), np.nansum(n)
    peak = int(np.argmax(p))
    day_hours = np.arange(6, min(23, len(p)))
    win = 3
    sums = [p[h:h + win].sum() for h in day_hours[:-win + 1]] if len(day_hours) >= win else [0]
    calm = int(day_hours[int(np.argmin(sums))]) if len(day_hours) >= win else 0
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f'<div class="hero-sub">Ожидается за сутки</div><div class="hero">{D_num(total)}</div>'
                f'<div class="hero-sub">входов</div>', unsafe_allow_html=True)
    chg = f"{(total / max(usual, 1) - 1) * 100:+.0f}%".replace("-", "−")
    k2.markdown(f'<div class="hero-sub">К обычному дню</div><div class="hero">{chg}</div>'
                f'<div class="hero-sub">обычно ≈ {D_num(usual)}</div>', unsafe_allow_html=True)
    k3.markdown(f'<div class="hero-sub">Пик</div><div class="hero">{peak:02d}:00</div>'
                f'<div class="hero-sub">≈ {D_num(p[peak])} входов за час</div>', unsafe_allow_html=True)
    k4.markdown(f'<div class="hero-sub">Спокойнее всего днём</div><div class="hero">{calm:02d}–{calm + win:02d}</div>'
                f'<div class="hero-sub">между 6 и 23 часами</div>', unsafe_allow_html=True)

    # сутки по часам: столбики загруженности, интервал, факт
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
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", bargap=0.15,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="x unified", font=dict(size=13))
    fig.update_xaxes(title="час", dtick=1, tickvals=list(range(0, 24, 2)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)])
    fig.update_yaxes(title="входов в час", gridcolor="#ecebe6", rangemode="tozero")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<div class="levels hero-sub">Загруженность — по сравнению с обычным пиком станции:'
                + "".join(f'<span style="background:{c}"></span>{nm}' for _, nm, c in LEVELS) +
                ' · усы — 80%-интервал прогноза</div>', unsafe_allow_html=True)
    if show_actual and np.nansum(y) > 0:
        err = abs(total - np.nansum(y)) / np.nansum(y)
        st.caption(f"Факт за сутки: {D_num(np.nansum(y))} входов — прогноз на сутки ошибся на {err * 100:.1f}%."
                   .replace(".", ",", 1))

    # неделя вокруг даты: тепловая карта день × час
    st.subheader("Неделя на этой станции")
    mon = day - pd.Timedelta(days=day.dayofweek)
    week = [mon + pd.Timedelta(days=k) for k in range(7)]
    z, labels = [], []
    for w in week:
        if w < days[0] or w > days[-1]:
            continue
        ws = D.day_slice(w)
        v = np.full(24, np.nan)
        v[:ws.stop - ws.start] = s["da_hyb"][ws, j]
        z.append(v)
        labels.append(("▶ " if w == day else "") + D.fmt_day(w))
    hm = go.Figure(go.Heatmap(z=z, x=[f"{h:02d}" for h in range(24)], y=labels, colorscale=[[0, "#f4f8fd"], [0.5, "#7fb0e6"], [1, "#123f7a"]],
                              hovertemplate="%{y}, %{x}:00 — %{z:.0f} входов<extra></extra>", xgap=2, ygap=2,
                              colorbar=dict(title="входов<br>в час", thickness=12)))
    hm.update_layout(height=60 + 38 * len(z), margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", font=dict(size=13))
    hm.update_yaxes(autorange="reversed")
    hm.update_xaxes(tickvals=[f"{h:02d}" for h in range(0, 24, 2)], ticktext=[f"{h:02d}:00" for h in range(0, 24, 2)])
    st.plotly_chart(hm, use_container_width=True, config={"displayModeBar": False})
    st.caption("Прогноз гибридной модели на сутки для каждого дня недели. Чем темнее, тем больше людей.")


def D_num(x):
    return f"{x:,.0f}".replace(",", " ")
