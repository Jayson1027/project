"""互動式馬克維茲子彈圖（Dash）：python app.py，然後開啟 http://127.0.0.1:8050"""
import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, ctx, dcc, html

from core.optimizer import (
    SAFE_HAVENS, compute_stats, efficient_frontier, feasible_region, load_bounds, load_prices,
    load_risk_free_rate, max_drawdown, max_sharpe, nav_history, performance, random_portfolios,
)

GOLD, BG, PANEL, TEXT, EDGE = "#ffbd59", "#000000", "#141414", "#f3f3f7", "#d0d0d0"
NAV_DAYS = 126  # 約半年的交易日

# ---------- 啟動時先算好所有資料 ----------
stats = compute_stats(load_prices(), load_risk_free_rate())
TICKERS = stats.tickers
ai = load_bounds()
AI_BOUNDS, AI_SHM = ai["bounds"], ai["safe_haven_min"]

VIEWS = {
    "plain": {"label": "無 AI（傳統馬克維茲）", "bounds": None, "shm": 0.0},
    "ai": {"label": "AI 上下限", "bounds": AI_BOUNDS, "shm": AI_SHM},
}
for v in VIEWS.values():
    v["random"] = random_portfolios(stats, bounds=v["bounds"], safe_haven_min=v["shm"])
    v["frontier"] = efficient_frontier(stats, v["bounds"], v["shm"])
    v["outline"] = feasible_region(stats, v["bounds"], v["shm"])
    v["best"] = max_sharpe(stats, v["bounds"], v["shm"])


def _points(weights: list[np.ndarray]) -> tuple[list, list, np.ndarray]:
    perf = [performance(w, stats) for w in weights]
    custom = np.array([list(w) + [p[2]] for w, p in zip(weights, perf)])
    return [p[1] for p in perf], [p[0] for p in perf], custom


HOVER = (
    "年化報酬 %{y:.2%}<br>年化波動 %{x:.2%}<br>夏普值 %{customdata[4]:.2f}<br>"
    + "<br>".join(f"{t} %{{customdata[{i}]:.1%}}" for i, t in enumerate(TICKERS))
    + "<extra>%{fullData.name}</extra>"
)

# 兩張圖用同一組座標範圍，切換時才看得出 AI 把範圍縮小了多少
_ox, _oy = VIEWS["plain"]["outline"]
X_RANGE = [min(_ox) - 0.01, max(_ox) + 0.01]
Y_RANGE = [min(_oy) - 0.02, max(_oy) + 0.02]
SHARPES = np.concatenate([_points(list(v["random"]))[2][:, 4] for v in VIEWS.values()])


def bullet_figure(key: str) -> go.Figure:
    view = VIEWS[key]
    fig = go.Figure()
    x, y, c = _points(list(view["random"]))
    # 用一般 Scatter（SVG）而非 Scattergl：WebGL 圖層會蓋在線條上方
    fig.add_trace(go.Scatter(
        x=x, y=y, customdata=c, mode="markers", name="隨機配置", hovertemplate=HOVER,
        marker=dict(size=4, color=c[:, 4], colorscale="Viridis", opacity=0.4,
                    cmin=SHARPES.min(), cmax=SHARPES.max(), colorbar=dict(title="夏普值", x=1.02)),
    ))
    ox, oy = view["outline"]
    fig.add_trace(go.Scatter(x=ox, y=oy, mode="lines", name="所有可行配置的範圍", hoverinfo="skip",
                             line=dict(color=EDGE, width=1)))
    x, y, c = _points(view["frontier"])
    fig.add_trace(go.Scatter(x=x, y=y, customdata=c, mode="lines+markers", name="效率前緣", hovertemplate=HOVER,
                             line=dict(color=GOLD, width=1.5), marker=dict(size=4)))
    x, y, c = _points([view["best"]])
    fig.add_trace(go.Scatter(x=x, y=y, customdata=c, mode="markers", name="最高夏普點", hovertemplate=HOVER,
                             marker=dict(symbol="star", size=22, color=GOLD, line=dict(color="white", width=1))))
    x, y, c = _points([np.eye(len(TICKERS))[i] for i in range(len(TICKERS))])
    fig.add_trace(go.Scatter(x=x, y=y, customdata=c, mode="markers+text", text=TICKERS, textposition="top center",
                             name="單一資產（參考）", hovertemplate=HOVER,
                             marker=dict(symbol="diamond", size=11, color="#e8eaed")))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=620, clickmode="event",
        title=dict(text=f"馬克維茲子彈圖｜{view['label']}：點選任一點查看該配置", font=dict(color=GOLD, size=22)),
        xaxis=dict(title="年化波動度（風險）", tickformat=".0%", range=X_RANGE),
        yaxis=dict(title="年化報酬率", tickformat=".0%", range=Y_RANGE),
        legend=dict(orientation="h", y=-0.15), margin=dict(l=60, r=40, t=70, b=60),
    )
    return fig


FIGURES = {key: bullet_figure(key) for key in VIEWS}
TRACE_NAMES = {key: [trace.name for trace in fig.data] for key, fig in FIGURES.items()}


def bounds_panel() -> html.Div:
    rows = [html.Tr([html.Th("資產"), html.Th("下限"), html.Th("上限")])]
    for t in TICKERS:
        lo, hi = AI_BOUNDS[t]
        rows.append(html.Tr([html.Td(t), html.Td(f"{lo:.0%}"), html.Td(f"{hi:.0%}")]))
    reasons = [html.Details([html.Summary(f"{t} 的理由"), html.P(ai["reasons"][t])]) for t in TICKERS]
    return html.Div([
        html.H3("Agent 2 上下限", style={"color": GOLD}),
        html.P(f"產生時間：{ai.get('generated_at', '—')}"),
        html.Table(rows, style={"width": "100%", "textAlign": "center"}),
        html.P(f"避險（{' + '.join(SAFE_HAVENS)}）合計至少 {AI_SHM:.0%}"),
        *reasons,
        html.Details([html.Summary("整體配置邏輯"), html.P(ai["reasoning"])]),
        html.Hr(),
        html.P(f"資料期間：{stats.prices.index[0]:%Y-%m-%d} ~ {stats.prices.index[-1]:%Y-%m-%d}"),
        html.P(f"無風險利率（^IRX）：{stats.rf:.2%}"),
    ], style={"background": PANEL, "padding": "16px", "borderRadius": "8px"})


def within_ai_bounds(w: np.ndarray) -> bool:
    ok = all(AI_BOUNDS[t][0] - 1e-4 <= x <= AI_BOUNDS[t][1] + 1e-4 for t, x in zip(TICKERS, w))
    safe = sum(x for t, x in zip(TICKERS, w) if t in SAFE_HAVENS)
    return ok and safe >= AI_SHM - 1e-4


app = Dash(__name__, title="馬克維茲子彈圖")
app.layout = html.Div([
    dcc.RadioItems(
        id="view", value="ai", inline=True,
        options=[{"label": v["label"], "value": k} for k, v in VIEWS.items()],
        inputStyle={"marginRight": "6px"},
        labelStyle={"marginRight": "12px", "padding": "8px 16px", "border": f"1px solid {GOLD}",
                    "borderRadius": "6px", "cursor": "pointer", "fontSize": "18px", "color": TEXT},
        style={"marginBottom": "12px"},
    ),
    html.Div([
        html.Div(dcc.Graph(id="bullet", figure=FIGURES["ai"]), style={"flex": "3"}),
        html.Div(bounds_panel(), style={"flex": "1", "minWidth": "280px"}),
    ], style={"display": "flex", "gap": "16px"}),
    html.Div(id="summary", style={"background": PANEL, "padding": "12px 16px", "borderRadius": "8px",
                                  "margin": "12px 0", "fontSize": "18px"}),
    html.Div([
        html.Div(dcc.Graph(id="pie"), style={"flex": "1"}),
        html.Div(dcc.Graph(id="nav"), style={"flex": "2"}),
    ], style={"display": "flex", "gap": "16px"}),
], style={"background": BG, "color": TEXT, "padding": "16px", "fontFamily": "Microsoft JhengHei, sans-serif"})


@app.callback(Output("bullet", "figure"), Input("view", "value"))
def switch_view(key):
    return FIGURES[key]


@app.callback(Output("summary", "children"), Output("pie", "figure"), Output("nav", "figure"),
              Input("view", "value"), Input("bullet", "clickData"))
def show_portfolio(key, click):
    if click and ctx.triggered_id == "bullet":
        point = click["points"][0]
        w = np.array(point["customdata"][:len(TICKERS)])
        label = point.get("text") or TRACE_NAMES[key][point["curveNumber"]]
    else:  # 剛載入或切換圖表時，顯示該圖的最高夏普點
        w, label = VIEWS[key]["best"], "最高夏普點"
    label = f"{VIEWS[key]['label']}｜{label}"
    ret, vol, sr = performance(w, stats)
    fit = "符合" if within_ai_bounds(w) else "不符合"
    summary = [html.B(label, style={"color": GOLD}),
               f"｜年化報酬 {ret:.2%}｜年化波動 {vol:.2%}｜夏普值 {sr:.2f}｜{fit} AI 上下限"]

    pie = go.Figure(go.Pie(labels=TICKERS, values=w, hole=0.45, sort=False, textinfo="label+percent"))
    pie.update_layout(template="plotly_dark", paper_bgcolor=BG, height=380, showlegend=False,
                      title=dict(text="資產配置比例", font=dict(color=GOLD)))

    nav = nav_history(stats.prices, w, NAV_DAYS)
    spy = nav_history(stats.prices, np.eye(len(TICKERS))[TICKERS.index("SPY")], NAV_DAYS)
    nav_fig = go.Figure()
    nav_fig.add_trace(go.Scatter(x=nav.index, y=nav, name=f"所選配置（最大回撤 {max_drawdown(nav):.1%}）",
                                 line=dict(color=GOLD, width=3)))
    nav_fig.add_trace(go.Scatter(x=spy.index, y=spy, name=f"100% SPY（最大回撤 {max_drawdown(spy):.1%}）",
                                 line=dict(color="#9aa0a6", dash="dash")))
    nav_fig.update_layout(template="plotly_dark", paper_bgcolor=BG, plot_bgcolor=BG, height=380,
                          title=dict(text="過去半年淨值走勢（期初 = 1，期間不再平衡）", font=dict(color=GOLD)),
                          yaxis=dict(tickformat=".2f"), legend=dict(orientation="h", y=-0.2))
    return summary, pie, nav_fig


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)
