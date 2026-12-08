import streamlit as st
import pandas as pd
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

st.set_page_config(page_title="BIDM Section 6 - Association Mining", layout="wide")
st.title("Association Rule Mining & Market Basket Analysis")

transactions = [
    ["Book1", "Book3", "Book2", "Book4"],
    ["Book2", "Book3", "Book1"],
    ["Book5", "Book2"],
    ["Book2", "Book3", "Book4", "Book5"],
    ["Book5", "Book3"],
    ["Book2", "Book4", "Book3"],
    ["Book3", "Book4"],
    ["Book2", "Book1", "Book4"],
    ["Book4", "Book3"],
    ["Book3", "Book2", "Book1"],
]

te = TransactionEncoder()
df = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)

min_sup = st.sidebar.slider("Minimum Support", 0.1, 0.8, 0.30, 0.05)
min_conf = st.sidebar.slider("Minimum Confidence", 0.1, 1.0, 0.60, 0.05)

freq_ap = apriori(df, min_support=min_sup, use_colnames=True)
freq_fp = fpgrowth(df, min_support=min_sup, use_colnames=True)

rules = association_rules(freq_fp, metric="confidence", min_threshold=min_conf)
strong_rules = rules[rules["lift"] > 1.0].sort_values("lift", ascending=False).copy()

strong_rules["Rule"] = (
    strong_rules["antecedents"].apply(lambda s: ", ".join(list(s)))
    + " => "
    + strong_rules["consequents"].apply(lambda s: ", ".join(list(s)))
)

st.subheader("Strong Association Rules (Lift > 1)")
st.dataframe(strong_rules[["Rule", "support", "confidence", "lift"]], use_container_width=True)

if not strong_rules.empty:
    fig_bubble = px.scatter(
        strong_rules,
        x="support",
        y="confidence",
        size="lift",
        color="lift",
        color_continuous_scale="Tealgrn",
        hover_name="Rule",
        template="plotly_dark",
        title="1. Support vs Confidence (Bubble Size & Color = Lift)",
    )
    fig_bubble.add_hline(y=min_conf, line_dash="dot", annotation_text=f"Min Conf {int(min_conf*100)}%")
    st.plotly_chart(fig_bubble, use_container_width=True)

    G = nx.DiGraph()
    for _, row in strong_rules.iterrows():
        src = ", ".join(list(row["antecedents"]))
        dst = ", ".join(list(row["consequents"]))
        G.add_edge(src, dst, conf=row["confidence"], lift=row["lift"])

    pos = nx.spring_layout(G, seed=42)
    edge_x, edge_y = [], []
    for u, v in G.edges():
        edge_x += [pos[u][0], pos[v][0], None]
        edge_y += [pos[u][1], pos[v][1], None]

    fig_net = go.Figure([
        go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(color="#34d399", width=2.5), hoverinfo="none"),
        go.Scatter(
            x=[pos[n][0] for n in G.nodes()],
            y=[pos[n][1] for n in G.nodes()],
            mode="markers+text",
            text=list(G.nodes()),
            textposition="top center",
            marker=dict(size=24, color="#3b82f6"),
        ),
    ])
    fig_net.update_layout(template="plotly_dark", title="2. Product Association Network Graph", showlegend=False)
    st.plotly_chart(fig_net, use_container_width=True)

    lhs_labels = list(dict.fromkeys("Buy: " + ", ".join(list(s)) for s in strong_rules["antecedents"]))
    rhs_labels = list(dict.fromkeys("With: " + ", ".join(list(s)) for s in strong_rules["consequents"]))
    all_nodes = lhs_labels + rhs_labels

    sources = [all_nodes.index("Buy: " + ", ".join(list(a))) for a in strong_rules["antecedents"]]
    targets = [all_nodes.index("With: " + ", ".join(list(c))) for c in strong_rules["consequents"]]
    values = list(strong_rules["support"])

    fig_sankey = go.Figure(go.Sankey(
        node=dict(pad=18, thickness=20, label=all_nodes, color="#60a5fa"),
        link=dict(source=sources, target=targets, value=values, color="rgba(52, 211, 153, 0.45)"),
    ))
    fig_sankey.update_layout(template="plotly_dark", title="3. Basket Purchase Flow (Sankey)")
    st.plotly_chart(fig_sankey, use_container_width=True)