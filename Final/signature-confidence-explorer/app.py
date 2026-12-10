"""Signature Confidence Explorer: how far can you trust an OCTAD 2.0 disease signature, and which diseases look alike?

Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

DATA = Path(__file__).parent / "data" / "processed"
CAP = 50  # -log10(adjusted p) is capped here for display; raw values are untouched
TIER_ORDER = ["low", "medium", "high"]
TIER_LABEL = {"low": "Low (1 dataset)", "medium": "Medium (2 to 5 datasets)", "high": "High (6 or more datasets)"}
# Three points taken from the Viridis scale so tiers match the colour of the k_datasets scale used in the volcano plot.
TIER_COLOR = {"low": "#440154", "medium": "#21918c", "high": "#7ad151"}
DEFAULT_DISEASE = "Diabetic-Nephropathies"

st.set_page_config(page_title="Signature Confidence Explorer", page_icon=":dna:", layout="wide")


# ----------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading data...")
def load():
    ds = pd.read_csv(DATA / "disease_summary.csv")
    tested = ds["n_genes"] * (1 - ds["pct_genes_untested"] / 100)
    ds["pct_sig_of_tested"] = ds["n_sig"] / tested * 100
    ds["tier_label"] = ds["tier"].map(TIER_LABEL)
    tg = pd.read_csv(DATA / "top_genes.csv")
    tg["neglog10_padj"] = (-np.log10(tg["padj_meta"].clip(lower=1e-300))).clip(upper=CAP)
    tg["at_cap"] = tg["neglog10_padj"] >= CAP
    audit = json.loads((DATA / "audit.json").read_text())
    gs = pd.read_csv(DATA / "gene_sample.csv", usecols=["log2FoldChange_meta", "padj_meta", "k_datasets"])
    gs["abs_lfc"] = gs["log2FoldChange_meta"].abs()
    gs["tier"] = pd.cut(gs["k_datasets"], [0, 1, 5, np.inf], labels=TIER_ORDER).astype(str)
    return ds, tg, audit, gs


@st.cache_data(show_spinner="Loading analysis results...")
def load_final():
    dm = pd.read_csv(DATA / "disease_map.csv")
    nb = pd.read_csv(DATA / "neighbors.csv")
    area = pd.read_csv(DATA / "area_support_table.csv")
    res = json.loads((DATA / "results_summary.json").read_text())
    mod = json.loads((DATA / "model_summary.json").read_text())
    cv = pd.read_csv(DATA / "cv_predictions_sample.csv")
    af = json.loads((DATA / "audit_final.json").read_text())
    z = np.load(DATA / "rbf_model.npz")
    return dm, nb, area, res, mod, cv, af, {k: z[k] for k in z.files}


def rbf_predict(m, k, abs_lfc, nlp, area):
    """Predicted I2 (0 to 100) from the RBF model fitted in notebook 05, using NumPy only."""
    num = np.array([np.log10(k), min(abs_lfc, 5.0), nlp])
    x = np.concatenate([(num - m["mu"]) / m["sd"], (m["areas"] == area).astype(float)])
    phi = np.concatenate([[1.0], np.exp(-((m["centers"] - x) ** 2).sum(axis=1) / m["L"] ** 2)])
    return float(np.clip(phi @ m["W"], 0, 100))


AREA_COLORS = px.colors.qualitative.Safe


def pretty(name: str) -> str:
    return name.replace("-", " ")


def i2_label(v) -> str:
    """Higgins et al. (2003) rule of thumb: roughly 25 / 50 / 75 percent."""
    if pd.isna(v):
        return "Not measurable"
    return "Low" if v < 25 else "Moderate" if v < 50 else "Substantial" if v < 75 else "Considerable"


def fmt_p(p: float) -> str:
    return "0 (below display limit)" if p == 0 else f"{p:.2e}"


diseases, top_genes, audit, gene_sample = load()
dmap, nbrs, area_tab, res, mod, cvp, audit_f, rbf = load_final()
n_dis = len(diseases)
tier_counts = diseases["tier"].value_counts().reindex(TIER_ORDER)
pct_low = tier_counts["low"] / n_dis * 100

# ----------------------------------------------------------------------------- header
st.title("Signature Confidence Explorer")
st.markdown("**How many datasets stand behind a disease signature, do they agree, and which diseases look alike?**")

tab_home, tab_disease, tab_compare, tab_areas, tab_sim, tab_model, tab_data, tab_limits = st.tabs(
    ["Start here", "Explore a disease", "Compare diseases", "Disease areas", "Similar diseases", "Why datasets disagree",
     "Data and preparation", "Limitations"]
)

# ----------------------------------------------------------------------------- tab 1
with tab_home:
    st.markdown("**For researchers about to build on a disease signature.** Is it backed by more than one study, and do the studies agree?")
    k1, k2, k3 = st.columns(3)
    k1.metric("Diseases on a single dataset", f"{pct_low:.0f}%")
    k1.caption(f"{tier_counts['low']} of {n_dis}")
    k2.metric("Diseases with 6+ datasets", f"{tier_counts['high'] / n_dis * 100:.0f}%")
    k2.caption(f"{tier_counts['high']} of {n_dis}")
    k3.metric("Gene results analysed", f"{audit['rows'] / 1e6:.1f} million")
    k3.caption(f"{n_dis} diseases")
    st.info("A disease menu makes every disease look equally solid. This app shows which ones are.")
    st.markdown(
        "**Five questions it answers**\n"
        "1. How much evidence stands behind each disease? *(Explore a disease, Compare diseases)*\n"
        "2. Do more datasets bring stronger signals, or more agreement? *(Compare diseases)*\n"
        "3. Does the type of disease relate to how well supported its signature is? *(Disease areas)*\n"
        "4. Which well supported diseases have a similar signature, and can you trust the match? *(Similar diseases)*\n"
        "5. How much of the disagreement between datasets can be predicted? *(Why datasets disagree)*"
    )
    st.markdown("**Start:** open *Explore a disease*, pick a disease, read its confidence card. Then try *Similar diseases*.")
    with st.expander("What do the terms mean?"):
        st.markdown(
            "- **log2FC:** size and direction of change (+1 is about double).\n"
            "- **padj:** significance after correcting for many genes. Smaller is stronger.\n"
            "- **Datasets (k):** how many datasets back a gene's result.\n"
            "- **I²:** how much those datasets disagree (0 to 100%). Needs 2+ datasets."
        )
    st.caption("Data: OCTAD 2.0 random effects meta analysis. Descriptive only; no drug recommendations.")

# ----------------------------------------------------------------------------- tab 2
with tab_disease:
    options = sorted(diseases["disease"])
    c1, c2, c3 = st.columns([2, 1.5, 1.5])
    with c1:
        disease = st.selectbox(
            "Disease (click, then type to search)", options, index=options.index(DEFAULT_DISEASE), format_func=pretty,
            help="All 350 OCTAD 2.0 diseases.",
        )
    row = diseases.loc[diseases["disease"] == disease].iloc[0]
    sub = top_genes[top_genes["disease"] == disease]
    k_best = int(row["k_max"])
    multi = k_best >= 2
    with c2:
        min_k = st.slider(
            "Minimum datasets per gene", 1, max(k_best, 2) if multi else 2, 1, disabled=not multi,
            help="Hide genes supported by fewer datasets. Disabled when every gene has a single dataset.",
        )
    with c3:
        show = st.radio("Direction", ["Both", "Up in disease", "Down in disease"], horizontal=True)

    # Confidence card
    st.markdown(f"#### {pretty(disease)}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence tier", row["tier"].capitalize(), help="Based on the best supported gene: low = 1 dataset, medium = 2 to 5, high = 6 or more.")
    m1.caption(TIER_LABEL[row["tier"]])
    m2.metric("Best supported gene", f"{k_best} dataset{'s' if k_best != 1 else ''}")
    m2.caption(f"A typical gene has {row['k_median']:.0f}")
    m3.metric("Significant genes (padj < 0.05)", f"{int(row['n_sig']):,}")
    m3.caption(f"{row['pct_sig_of_tested']:.0f}% of the genes that were tested")
    m4.metric("Dataset disagreement (I²)", i2_label(row["median_I2_k2plus"]),
              help="Median I² of this disease's multi dataset genes. Low under 25%, moderate 25 to 50%, substantial 50 to 75%, considerable above 75%.")
    m4.caption(f"Median {row['median_I2_k2plus']:.0f}%" if multi else "Needs 2 or more datasets")

    if row["tier"] == "low":
        st.warning("One dataset behind every gene. Nothing has replicated it, and agreement can't be measured.")
    elif row["tier"] == "medium":
        st.info(f"Some replication (best gene: {k_best} datasets), but only {row['pct_genes_k6plus']:.0f}% of genes have 6+. Check your genes.")
    else:
        st.success(f"Well supported: {row['pct_genes_k6plus']:.0f}% of genes have 6+ datasets. Disagreement is {i2_label(row['median_I2_k2plus']).lower()}, so check each gene's I².")
    if row["pct_genes_untested"] > 0:
        st.caption(f"{row['pct_genes_untested']:.0f}% of genes have no adjusted p-value (untested). Left out, not filled in.")

    # Volcano
    view = sub[sub["k_datasets"] >= min_k]
    if show == "Up in disease":
        view = view[view["direction"] == "up"]
    elif show == "Down in disease":
        view = view[view["direction"] == "down"]

    if view.empty:
        st.warning("No genes match these settings. Lower the minimum datasets or change the direction.")
    else:
        v = view.assign(
            direction=view["direction"].map({"up": "Up in disease", "down": "Down in disease"}),
            padj_text=view["padj_meta"].map(fmt_p),
            I2_text=view["I2"].map(lambda x: "n/a (one dataset)" if pd.isna(x) else f"{x:.0f}%"),
        )
        hover = {"gene_symbol": True, "log2FoldChange_meta": ":.2f", "padj_text": True, "I2_text": True, "k_datasets": True,
                 "neglog10_padj": False, "direction": False}
        common = dict(x="log2FoldChange_meta", y="neglog10_padj", symbol="direction", hover_data=hover,
                      symbol_map={"Up in disease": "triangle-up", "Down in disease": "triangle-down"},
                      labels={"log2FoldChange_meta": "log2 fold change (disease vs. comparison)",
                              "neglog10_padj": f"-log10 adjusted p-value (capped at {CAP})",
                              "padj_text": "adjusted p", "I2_text": "I²", "k_datasets": "datasets",
                              "gene_symbol": "gene"})
        title = f"{pretty(disease)}: the {len(v)} most significant genes"
        if multi:
            v = v.assign(log10_k=np.log10(v["k_datasets"]))
            fig = px.scatter(v, color="log10_k", color_continuous_scale="Viridis",
                             title=title + ". Color shows how many datasets support each gene (log scale)", **common)
            ticks = [t for t in (1, 2, 3, 5, 10, 20, 50, 100, 200, 500) if v["k_datasets"].min() <= t <= v["k_datasets"].max()]
            fig.update_coloraxes(colorbar=dict(title="datasets<br>supporting", tickvals=np.log10(ticks), ticktext=[str(t) for t in ticks]))
        else:
            fig = px.scatter(v, color_discrete_sequence=[TIER_COLOR["low"]],
                             title=title + ". All from a single dataset, so color is not used", **common)
        fig.update_traces(marker=dict(size=9, opacity=0.8, line=dict(width=0.5, color="white")))
        fig.add_hline(y=-np.log10(0.05), line_dash="dot", line_color="#c0392b", annotation_text="padj = 0.05",
                      annotation_position="bottom right", annotation_font_color="#c0392b")
        top = float(v["neglog10_padj"].max())
        if n_at_cap := int(v["at_cap"].sum()):
            fig.add_hline(y=CAP, line_dash="dot", line_color="grey", annotation_text="display cap", annotation_position="top left")
        fig.update_yaxes(range=[0, (CAP if n_at_cap else top) * 1.1 + 1])
        fig.update_layout(height=520, title_font_size=15, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=""),
                          margin=dict(t=90), plot_bgcolor="white")
        fig.update_xaxes(zeroline=True, zerolinecolor="lightgrey", gridcolor="#eeeeee")
        fig.update_yaxes(gridcolor="#eeeeee")
        st.plotly_chart(fig, width="stretch")
        n_cap = n_at_cap
        if n_cap:
            st.caption(f"{n_cap} genes sit on the display cap (padj reported as 0), so their order along the top means nothing.")

        with st.expander("Gene table and download"):
            table = v[["gene_symbol", "direction", "log2FoldChange_meta", "padj_meta", "I2", "k_datasets"]].rename(columns={
                "gene_symbol": "Gene", "direction": "Direction", "log2FoldChange_meta": "log2FC", "padj_meta": "Adjusted p",
                "I2": "I² (%)", "k_datasets": "Datasets"})
            st.dataframe(table, hide_index=True, width="stretch")
            st.download_button("Download these genes (CSV)", table.to_csv(index=False), f"{disease}_genes.csv", "text/csv")

    with st.expander("How to read this plot"):
        st.markdown("Right of zero = higher in disease. Higher = stronger evidence. **Dark = few datasets, yellow green = many.** "
                    "Shows the 150 strongest genes per direction.")

# ----------------------------------------------------------------------------- tab 3
with tab_compare:
    st.subheader("Where does a disease sit in the whole catalog?")
    pick = st.selectbox("Highlight a disease on the charts (optional)", ["(none)"] + options, format_func=lambda d: d if d == "(none)" else pretty(d))

    a, b = st.columns(2, gap="large")
    with a:
        bar = pd.DataFrame({"tier": TIER_ORDER, "diseases": tier_counts.values})
        bar["label"] = bar["tier"].map(TIER_LABEL)
        bar["share"] = bar["diseases"] / n_dis * 100
        fig_t = px.bar(bar, x="label", y="diseases", color="tier", color_discrete_map=TIER_COLOR,
                       text=bar.apply(lambda r: f"{r['diseases']} ({r['share']:.0f}%)", axis=1),
                       category_orders={"label": [TIER_LABEL[t] for t in TIER_ORDER]},
                       title=f"{pct_low:.0f}% of diseases have only a single dataset behind them",
                       labels={"label": "Confidence tier (best supported gene)", "diseases": "Number of diseases"})
        fig_t.update_traces(textposition="outside", marker_line_color="#333", marker_line_width=0.8)
        fig_t.update_layout(showlegend=False, height=420, title_font_size=15, plot_bgcolor="white", yaxis_range=[0, tier_counts.max() * 1.15])
        fig_t.update_yaxes(gridcolor="#eeeeee")
        if pick != "(none)":
            fig_t.add_annotation(x=TIER_LABEL[diseases.loc[diseases.disease == pick, "tier"].iloc[0]], y=0, yshift=-52,
                                 text=f"{pretty(pick)} is here", showarrow=False, font=dict(color="#c0392b", size=12))
        st.plotly_chart(fig_t, width="stretch")
    with b:
        rows = audit["rows"]
        g = pd.DataFrame({"tier": TIER_ORDER, "genes": [audit["k1_rows"], audit["k2_5_rows"], audit["k6_rows"]]})
        g["share"] = g["genes"] / rows * 100
        g["label"] = g["tier"].map(TIER_LABEL)
        fig_g = px.bar(g, x="share", y=["All gene results"] * 3, color="tier", color_discrete_map=TIER_COLOR, orientation="h",
                       text=g["share"].map(lambda x: f"{x:.0f}%"), hover_data={"genes": ":,", "label": True, "tier": False},
                       title=f"Counting every gene result, {audit['k1_rows'] / rows * 100:.0f}% rest on one dataset",
                       labels={"x": "Share of the 7.3 million gene results (%)", "share": "Share (%)", "y": ""})
        fig_g.update_traces(marker_line_color="#333", marker_line_width=0.8, textposition="inside",
                            textfont=dict(color="white"))
        fig_g.update_layout(barmode="stack", bargap=0.55, height=420, margin=dict(t=60), title_font_size=15, plot_bgcolor="white",
                            legend=dict(orientation="h", y=-0.25, title="", itemclick=False),
                            xaxis=dict(range=[0, 100], tickvals=[0, 25, 50, 75, 100], title="Share of all gene results (%)"), yaxis=dict(visible=False))
        for tr in fig_g.data:
            tr.name = TIER_LABEL[tr.name]
        st.plotly_chart(fig_g, width="stretch")
        st.caption("Left counts diseases, right counts gene results. Same story.")

    st.subheader("Do more datasets mean more agreement?")
    m = diseases[diseases["k_max"] >= 2].dropna(subset=["median_I2_k2plus"])
    rho, p_rho = stats.spearmanr(m["k_max"], m["median_I2_k2plus"])
    fig_s = px.scatter(m, x="k_max", y="median_I2_k2plus", color="tier", color_discrete_map=TIER_COLOR, size="n_sig", size_max=22,
                       log_x=True, hover_name=m["disease"].map(pretty),
                       hover_data={"k_max": True, "median_I2_k2plus": ":.0f", "n_sig": ":,", "tier": False},
                       title="Diseases with many datasets still show moderate to substantial disagreement between them",
                       labels={"k_max": "Datasets behind the best supported gene (log scale)",
                               "median_I2_k2plus": "Median I² of multi dataset genes (%)", "n_sig": "significant genes"})
    for y in (25, 50, 75):
        fig_s.add_hline(y=y, line_dash="dot", line_color="lightgrey")
    for tr in fig_s.data:
        tr.name = TIER_LABEL.get(tr.name, tr.name)
    if pick != "(none)" and pick in set(m["disease"]):
        r = m[m["disease"] == pick].iloc[0]
        fig_s.add_trace(go.Scatter(x=[r["k_max"]], y=[r["median_I2_k2plus"]], mode="markers+text", text=[pretty(pick)],
                                   textposition="top center", marker=dict(size=26, color="rgba(0,0,0,0)", line=dict(color="#c0392b", width=3)),
                                   showlegend=False, hoverinfo="skip"))
    fig_s.update_traces(marker_line_color="#333", marker_line_width=0.6, selector=dict(mode="markers"))
    fig_s.update_layout(height=480, title_font_size=15, plot_bgcolor="white",
                        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", title=""), margin=dict(t=90))
    fig_s.update_xaxes(gridcolor="#eeeeee", tickvals=[2, 3, 5, 10, 20, 50, 100, 200, 500], ticktext=["2", "3", "5", "10", "20", "50", "100", "200", "500"],
                       range=[np.log10(1.6), np.log10(750)])
    fig_s.update_yaxes(gridcolor="#eeeeee", range=[0, 100], tickvals=[0, 25, 50, 75, 100],
                       ticktext=["0", "25 (low | moderate)", "50 (moderate | substantial)", "75 (substantial | considerable)", "100"])
    st.plotly_chart(fig_s, width="stretch")
    st.caption(f"{len(m)} diseases with 2+ datasets. Bubble size = significant genes. Spearman rho = {rho:.2f} (p = {p_rho:.3f}): weak upward trend.")
    if pick != "(none)" and pick not in set(m["disease"]):
        st.caption(f"{pretty(pick)} has only one dataset, so it cannot appear on this chart.")

    st.subheader("Do more datasets mean stronger signals?")
    gt = gene_sample.copy()
    gt["nlp"] = (-np.log10(gt["padj_meta"].clip(lower=1e-300))).clip(upper=CAP)
    rho_sig = stats.spearmanr(gt["k_datasets"], gt["nlp"])[0]
    rho_lfc = stats.spearmanr(gt["k_datasets"], gt["abs_lfc"])[0]
    med = gt.groupby("tier")["abs_lfc"].median().reindex(TIER_ORDER)
    fig_e = go.Figure()
    top_fence = 0
    for t in TIER_ORDER:
        g = gt.loc[gt["tier"] == t, "abs_lfc"]
        q1, q2, q3 = np.percentile(g, [25, 50, 75])
        iqr = q3 - q1
        hi, lo = g[g <= q3 + 1.5 * iqr].max(), g[g >= q1 - 1.5 * iqr].min()
        top_fence = max(top_fence, hi)
        fig_e.add_trace(go.Box(x=[TIER_LABEL[t]], q1=[q1], median=[q2], q3=[q3], lowerfence=[lo], upperfence=[hi], name=TIER_LABEL[t],
                               marker_color=TIER_COLOR[t], line=dict(color="#333"), fillcolor=TIER_COLOR[t], boxpoints=False, width=0.45))
    fig_e.update_layout(showlegend=False, height=380, title_font_size=15, plot_bgcolor="white",
                        title=f"Effect sizes shrink as datasets are added (median {med['low']:.2f} to {med['medium']:.2f} to {med['high']:.2f})",
                        yaxis_title="|log2 fold change|", xaxis_title="Datasets behind the gene")
    fig_e.update_yaxes(gridcolor="#eeeeee", range=[0, top_fence * 1.08])
    st.plotly_chart(fig_e, width="stretch")
    st.caption(f"{len(gt):,} random genes from all 350 diseases. Datasets vs significance: Spearman rho = {rho_sig:.2f} (no link). "
               f"Datasets vs |log2FC|: rho = {rho_lfc:.2f}. Box = middle 50%, line = median, whiskers = 1.5 x IQR. A larger first-study effect that shrinks when pooled is the usual 'winner's curse'.")

    st.subheader("Full disease list")
    f1, f2 = st.columns([1, 2])
    with f1:
        tiers_sel = st.multiselect("Confidence tier", TIER_ORDER, default=TIER_ORDER, format_func=lambda t: TIER_LABEL[t])
    with f2:
        text = st.text_input("Disease name contains", "", placeholder="for example: lung, carcinoma, diabetes")
    lst = diseases[diseases["tier"].isin(tiers_sel)]
    if text.strip():
        lst = lst[lst["disease"].str.replace("-", " ").str.contains(text.strip(), case=False, regex=False)]
    if lst.empty:
        st.warning("No diseases match. Clear the search box or select more tiers.")
    else:
        tbl = lst.sort_values("k_max", ascending=False)[["disease", "tier", "k_max", "k_median", "n_sig", "pct_genes_k6plus",
                                                          "median_I2_k2plus", "pct_genes_untested"]].copy()
        tbl["disease"] = tbl["disease"].map(pretty)
        tbl["Heterogeneity"] = tbl["median_I2_k2plus"].map(i2_label)
        tbl = tbl.rename(columns={"disease": "Disease", "tier": "Tier", "k_max": "Best gene datasets", "k_median": "Typical gene datasets",
                                  "n_sig": "Significant genes", "pct_genes_k6plus": "% genes with 6+ datasets",
                                  "median_I2_k2plus": "Median I² (%)", "pct_genes_untested": "% genes untested"})
        st.caption(f"{len(tbl)} of {n_dis} diseases. Click a column header to sort.")
        st.dataframe(tbl, hide_index=True, width="stretch",
                     column_config={"Significant genes": st.column_config.NumberColumn(format="%d"),
                                    "% genes with 6+ datasets": st.column_config.NumberColumn(format="%.1f"),
                                    "Median I² (%)": st.column_config.NumberColumn(format="%.0f"),
                                    "% genes untested": st.column_config.NumberColumn(format="%.1f"),
                                    "Typical gene datasets": st.column_config.NumberColumn(format="%.0f")})
        st.download_button("Download this list (CSV)", tbl.to_csv(index=False), "disease_confidence.csv", "text/csv")

# ----------------------------------------------------------------------------- tab: disease areas
with tab_areas:
    st.subheader("Does the type of disease relate to how well supported its signature is?")
    at = res["area_test"]
    a_tab = area_tab.sort_values("share_replicated")
    overall = at["overall_share_replicated"] * 100
    pick_area = st.selectbox("Disease area to look at", list(area_tab.sort_values("share_replicated", ascending=False)["category"]),
                             help="Areas were assigned from the disease names (see Data and preparation). Three diseases with no clear area are left out.")
    fig_a = go.Figure(go.Bar(
        y=a_tab["category"], x=a_tab["share_replicated"] * 100, orientation="h",
        marker_color=["#c0392b" if c == pick_area else "#21918c" for c in a_tab["category"]],
        error_x=dict(type="data", symmetric=False, array=(a_tab["ci_high"] - a_tab["share_replicated"]) * 100,
                     arrayminus=(a_tab["share_replicated"] - a_tab["ci_low"]) * 100, color="#333", thickness=1.2),
        customdata=np.stack([a_tab["diseases"], a_tab["replicated"]], axis=1),
        hovertemplate="%{y}<br>%{x:.0f}% (%{customdata[1]} of %{customdata[0]} diseases)<extra></extra>"))
    fig_a.add_vline(x=overall, line_dash="dot", line_color="grey", annotation_text=f"all diseases {overall:.0f}%", annotation_position="top")
    fig_a.update_layout(height=430, plot_bgcolor="white", title_font_size=15, margin=dict(t=70),
                        title="Share of diseases with 2 or more datasets behind their best gene, by disease area (95% interval)",
                        xaxis=dict(title="% of diseases in the area", range=[0, 100], gridcolor="#eeeeee"), yaxis=dict(title=""))
    st.plotly_chart(fig_a, width="stretch")
    best_a, worst_a = area_tab.sort_values("share_replicated").iloc[-1], area_tab.sort_values("share_replicated").iloc[0]
    st.caption(
        f"Highest: {best_a['category']} ({best_a['share_replicated'] * 100:.0f}%). Lowest: {worst_a['category']} ({worst_a['share_replicated'] * 100:.0f}%). "
        f"Chi square test of area against replicated or not: permutation p = {at['p_perm']:.3f}, Cramér's V = {at['cramers_v']:.2f}. "
        f"Best supported gene (k) by area: Kruskal-Wallis p = {at['kw_p']:.2f}. Intervals are wide for small areas."
    )
    sel_a = area_tab[area_tab["category"] == pick_area].iloc[0]
    x1, x2, x3 = st.columns(3)
    x1.metric("Diseases in this area", int(sel_a["diseases"]))
    x2.metric("With 2 or more datasets", f"{sel_a['share_replicated'] * 100:.0f}%", help="Share of the area's diseases whose best gene has 2 or more datasets.")
    x3.metric("Typical best gene (median datasets)", f"{sel_a['median_kmax']:.0f}")
    members = dmap[dmap["category"] == pick_area].sort_values("k_max", ascending=False)[["disease", "tier", "k_max"]].copy()
    members["disease"] = members["disease"].map(pretty)
    with st.expander(f"The {len(members)} diseases in this area"):
        st.dataframe(members.rename(columns={"disease": "Disease", "tier": "Tier", "k_max": "Best gene datasets"}), hide_index=True, width="stretch")
    st.info("How to read this: a lower bar means more diseases in the area rest on a single dataset, so their signatures cannot be checked for replication. "
            "Areas that are studied more often are expected to have more datasets, so this shows an association, not a cause.")

# ----------------------------------------------------------------------------- tab: similar diseases
with tab_sim:
    st.subheader("Which well supported diseases have a similar signature, and can you trust the match?")
    s1, s2, s3 = st.columns([2, 1.5, 1.5])
    with s1:
        sim_d = st.selectbox("Disease", options, index=options.index(DEFAULT_DISEASE), format_func=pretty, key="sim_disease",
                             help="Matches are drawn from the 137 diseases with 2 or more datasets (medium and high tier).")
    with s2:
        n_show = st.slider("Matches to show", 3, 10, 5)
    with s3:
        color_by = st.radio("Color the map by", ["Disease area", "Confidence tier"], horizontal=True)
    me = dmap[dmap["disease"] == sim_d].iloc[0]
    mine = nbrs[nbrs["disease"] == sim_d].sort_values("rank").head(n_show)

    base = [r for r in res["retrieval"] if r["method"].startswith("gene correlation") and r["tier"] == me["tier"]][0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence tier", me["tier"].capitalize(), help="From the midterm analysis: how many datasets stand behind the best gene.")
    m2.metric("Closest match (correlation)", f"{me['nn1_corr']:.2f}", help="Correlation of gene effects with the most similar well supported disease. 1 = identical pattern.")
    m3.metric("Stable under a gene split", f"{me['stability'] * 100:.0f}%",
              help="Genes were split into two random halves. This is the share of the 5 nearest diseases that are the same from both halves.")
    m4.metric("Same area in shown matches", f"{mine['same_area'].mean() * 100:.0f}%")
    st.caption(
        f"Evidence for {me['tier']} tier diseases: {base['precision_at_5'] * 100:.0f}% of the 5 nearest matches share the disease area "
        f"(95% interval {base['ci_low'] * 100:.0f} to {base['ci_high'] * 100:.0f}%), against {base['chance'] * 100:.0f}% expected by chance "
        f"({base['n']} diseases{'; small group, wide interval' if base['n'] < 30 else ''})."
    )

    left, right = st.columns([1.2, 1], gap="large")
    with left:
        tbl = mine[["rank", "neighbor", "correlation", "neighbor_area", "neighbor_tier", "same_area"]].copy()
        tbl["neighbor"] = tbl["neighbor"].map(pretty)
        tbl["same_area"] = tbl["same_area"].map({True: "yes", False: "no"})
        st.dataframe(tbl.rename(columns={"rank": "#", "neighbor": "Similar disease", "correlation": "Correlation", "neighbor_area": "Area",
                                         "neighbor_tier": "Tier", "same_area": "Same area"}),
                     hide_index=True, width="stretch",
                     column_config={"Correlation": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("Download these matches (CSV)", mine.to_csv(index=False), f"{sim_d}_similar_diseases.csv", "text/csv")
    with right:
        mp = dmap.copy()
        mp["name"] = mp["disease"].map(pretty)
        if color_by == "Disease area":
            fig_m2 = px.scatter(mp, x="PC1", y="PC2", color="category", color_discrete_sequence=AREA_COLORS, hover_name="name",
                                hover_data={"PC1": False, "PC2": False, "category": False, "tier": True, "k_max": True},
                                labels={"category": "Disease area"})
        else:
            fig_m2 = px.scatter(mp, x="PC1", y="PC2", color="tier", color_discrete_map=TIER_COLOR, category_orders={"tier": TIER_ORDER}, hover_name="name",
                                hover_data={"PC1": False, "PC2": False, "tier": False, "category": True, "k_max": True}, labels={"tier": "Confidence tier"})
        fig_m2.update_traces(marker=dict(size=7, opacity=0.35))
        nn_rows = mp[mp["disease"].isin(mine["neighbor"])]
        fig_m2.add_trace(go.Scatter(x=nn_rows["PC1"], y=nn_rows["PC2"], mode="markers", name="Shown matches", hovertext=nn_rows["name"], hoverinfo="text",
                                    marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(color="#222", width=2))))
        fig_m2.add_trace(go.Scatter(x=[me["PC1"]], y=[me["PC2"]], mode="markers+text", text=[pretty(sim_d)], textposition="top center", name="Selected",
                                    marker=dict(size=16, symbol="star", color="#c0392b", line=dict(color="white", width=1))))
        fig_m2.update_layout(height=460, plot_bgcolor="white", title_font_size=15, margin=dict(t=60),
                             title="Map of all 350 diseases (PC1 and PC2 of their gene effects)",
                             legend=dict(font=dict(size=9)))
        qx = dmap["PC1"].quantile([0.01, 0.99]).to_numpy(); qy = dmap["PC2"].quantile([0.01, 0.99]).to_numpy()
        padx, pady = (qx[1] - qx[0]) * 0.15, (qy[1] - qy[0]) * 0.15
        fig_m2.update_xaxes(gridcolor="#eeeeee", title="PC1", range=[qx[0] - padx, qx[1] + padx])
        fig_m2.update_yaxes(gridcolor="#eeeeee", title="PC2", range=[qy[0] - pady, qy[1] + pady])
        n_off = int(((dmap["PC1"] < qx[0] - padx) | (dmap["PC1"] > qx[1] + padx) | (dmap["PC2"] < qy[0] - pady) | (dmap["PC2"] > qy[1] + pady)).sum())
        st.plotly_chart(fig_m2, width="stretch")
        st.caption(f"{n_off} outlying diseases fall outside this view. The first two components hold {res['pca_all']['var_2']:.0%} of the variance, so the map is only a rough picture.")
    rr = res["retrieval"]
    pca50 = {r["tier"]: r for r in rr if r["method"] == "PCA 50 cosine"}
    st.caption(
        "How matches were found: Pearson correlation of effects over 11,220 genes measured in almost every disease, effects clipped at ±5. "
        f"PCA based similarity was also tested and was not better (for high tier diseases, {pca50['high']['precision_at_5'] * 100:.0f}% against "
        f"{[r for r in rr if r['method'].startswith('gene correlation') and r['tier'] == 'high'][0]['precision_at_5'] * 100:.0f}% for the plain correlation). "
        f"Clusters of well supported diseases agree only weakly with disease areas (best adjusted Rand index {max(r['ARI'] for r in res['clustering']['sensitivity']):.2f})."
    )
    st.warning("A similar signature is a resemblance in which genes change, not proof of a shared cause or treatment. Matches for diseases backed by a single dataset are less reliable. No drug recommendations.")

# ----------------------------------------------------------------------------- tab: why datasets disagree
with tab_model:
    st.subheader("How much of the disagreement between datasets can be predicted?")
    st.markdown("I² is how much the datasets behind a gene disagree (0 = none beyond chance, 100 = everything). "
                "A model learned from 137,000 genes predicts it from what a user can see. Try it:")
    mc1, mc2 = st.columns([1, 1.4], gap="large")
    with mc1:
        k_in = st.select_slider("Datasets behind the gene", options=[2, 3, 4, 5, 8, 10, 15, 20, 30, 50, 100, 200], value=5)
        eff_in = st.slider("Effect size |log2 fold change|", 0.0, 5.0, 1.0, 0.1)
        sig_in = st.slider("Significance (-log10 adjusted p)", 0.0, 50.0, 5.0, 0.5)
        area_in = st.selectbox("Disease area", list(rbf["areas"]), index=list(rbf["areas"]).index("Cancer (solid tumor)"))
    p_in = rbf_predict(rbf, k_in, eff_in, sig_in, area_in)
    near = cvp[(cvp["pred"] - p_in).abs() <= 5]
    with mc2:
        st.metric("Predicted I²", f"{p_in:.0f}%", help="Higgins labels: under 25 low, 25 to 50 moderate, 50 to 75 substantial, over 75 considerable.")
        st.markdown(f"**{i2_label(p_in)} disagreement expected.**")
        if len(near) >= 50:
            lo, hi = near["I2"].quantile([0.1, 0.9])
            st.caption(f"Held out genes with a similar prediction ({len(near):,} of them) had observed I² between {lo:.0f}% and {hi:.0f}% (middle 80%). "
                       f"{(near['I2'] == 0).mean() * 100:.0f}% of them had exactly 0.")
        st.warning("This is a rough guide for a whole population of genes, not a verdict on one gene.")

    mdl = pd.DataFrame(mod["models"])
    abl = pd.DataFrame(mod["ablation"]).query("model == 'rbf'")
    g1, g2 = st.columns(2, gap="large")
    with g1:
        fig_r = go.Figure(go.Bar(x=[f"{m}<br>R² = {v:.2f}" for m, v in zip(mdl["model"], mdl["R2"])], y=mdl["R2"],
                                 error_y=dict(type="data", array=mdl["R2_sd"], color="#333"), marker_color=["#bbbbbb", "#999999", "#21918c", "#440154"]))
        fig_r.update_layout(height=380, plot_bgcolor="white", title_font_size=14, margin=dict(t=60),
                            title="Variance explained on held out diseases (R²)", yaxis=dict(title="R²", range=[0, 0.5], gridcolor="#eeeeee"))
        st.plotly_chart(fig_r, width="stretch")
    with g2:
        ab = abl.copy(); ab["setting"] = ab["setting"].str.replace("without ", "drop ", regex=False)
        fig_b = go.Figure(go.Bar(y=ab["setting"], x=ab["R2"], orientation="h", marker_color="#440154", text=ab["R2"].map(lambda v: f"{v:.2f}"), textposition="outside"))
        fig_b.update_layout(height=380, plot_bgcolor="white", title_font_size=14, margin=dict(t=60), title="What each group of features adds (RBF, R²)",
                            xaxis=dict(title="R² on held out diseases", range=[0, 0.45], gridcolor="#eeeeee"), yaxis=dict(autorange="reversed", title=""))
        st.plotly_chart(fig_b, width="stretch")
    by = pd.DataFrame(mod["by_bin"])
    h1, h2 = st.columns(2, gap="large")
    with h1:
        fig_d = px.density_heatmap(cvp, x="pred", y="I2", nbinsx=40, nbinsy=40, color_continuous_scale="Viridis",
                                   labels={"pred": "Predicted I² (held out diseases)", "I2": "Observed I²"}, title="Predicted versus observed I²")
        fig_d.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(color="#c0392b", dash="dash"))
        fig_d.update_layout(height=380, title_font_size=14, margin=dict(t=60), coloraxis_colorbar=dict(title="genes"))
        st.plotly_chart(fig_d, width="stretch")
    with h2:
        fig_e2 = go.Figure()
        fig_e2.add_trace(go.Bar(x=by["kbin"], y=by["RMSE_RBF"], name="RBF model", marker_color="#440154"))
        fig_e2.add_trace(go.Bar(x=by["kbin"], y=by["RMSE_bin_mean"], name="Average I² for the dataset count", marker_color="#999999"))
        fig_e2.update_layout(height=380, barmode="group", plot_bgcolor="white", title_font_size=14, margin=dict(t=60),
                             title="Error by number of datasets (RMSE, lower is better)", xaxis_title="Datasets behind the gene", yaxis=dict(title="RMSE (I² points)", gridcolor="#eeeeee"),
                             legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig_e2, width="stretch")
    m_lin, m_rbf, m_bin = (mdl[mdl["model"] == n].iloc[0] for n in ("linear", "RBF", "mean by dataset count"))
    zs = mod["zero_spike"]
    st.caption(
        f"Validation: 5 folds, each holding out whole diseases (so no gene is predicted from its own disease). Number of RBF centers chosen on training diseases only (M = {mod['M']}). "
        f"R²: average per dataset count {m_bin['R2']:.2f}, linear {m_lin['R2']:.2f}, RBF {m_rbf['R2']:.2f}. "
        f"AUC for telling I² of 50 or more from below: {m_bin['AUC_I2_ge_50']:.2f}, {m_lin['AUC_I2_ge_50']:.2f}, {m_rbf['AUC_I2_ge_50']:.2f}. "
        f"{zs['share'] * 100:.0f}% of genes have I² of exactly 0, which a smooth model cannot reproduce (it predicts {zs['mean_pred_for_zero']:.0f}% on average for them)."
    )
    st.info(f"Why tau² and the standard error are not inputs: I² is calculated from them. Adding them to a linear model raises R² from {m_lin['R2']:.2f} to "
            f"{mod['leak_linear_r2']:.2f}, which would only measure the formula, not anything the user can know in advance.")

# ----------------------------------------------------------------------------- tab 4
with tab_data:
    st.markdown(
        f"**Source:** OCTAD 2.0 meta analysis. **{n_dis} diseases, {audit['rows']:,} gene results.** "
        "One row = one gene in one disease."
    )
    st.subheader("Quality checks and decisions")
    na_k1 = audit["padj_na_k1"]
    checks = pd.DataFrame([
        ["Missing adjusted p", f"{audit['na']['padj_meta'] / audit['rows'] * 100:.1f}% of rows, all single dataset genes", "Not imputed. Gap is not random."],
        ["I² for one dataset", "Reported as 0 in every case", "Set to missing. Can't be measured."],
        ["padj exactly 0", f"{audit['padj_zero']:,} rows (raw p also 0)", f"Kept. Plotted capped at {CAP}."],
        ["|log2FC| above 10", f"{audit['abs_lfc_gt10']:,} rows, {audit['abs_lfc_gt10_k1'] / audit['abs_lfc_gt10'] * 100:.0f}% single dataset", "Kept. Color shows weak support."],
        ["Duplicate gene symbols", f"{audit['dup_symbol_rows'] / audit['rows'] * 100:.1f}% of rows", "Kept. No ID is clearly right."],
        ["Skewed values", "p-values near 0, counts from 1 to 577", "-log10 for p, log axes, 3 tiers."],
        ["Integration", "350 per disease files, same columns", "Stacked into one table. No keys to merge."],
        ["Encoding, scaling, imputation", "Needed for the similarity matrix and I² model", "Areas one-hot encoded, features standardized, matrix gaps set to 0."],
    ], columns=["Check", "Found", "Decision"])
    st.table(checks.set_index("Check"))
    miss = pd.DataFrame({"Genes": ["1 dataset", "2+ datasets"], "pct": [na_k1 / audit["k1_rows"] * 100, 0.0]})
    fig_m = px.bar(miss, x="pct", y="Genes", orientation="h", text=miss["pct"].map(lambda x: f"{x:.1f}%"),
                   title="Missing p-values only occur in single dataset genes",
                   labels={"pct": "Share with no adjusted p-value (%)"}, color_discrete_sequence=[TIER_COLOR["low"]])
    fig_m.update_traces(textposition="outside", marker_line_color="#333", marker_line_width=0.8)
    fig_m.update_layout(height=220, title_font_size=15, plot_bgcolor="white", xaxis_range=[0, 20], margin=dict(t=50, b=20))
    st.plotly_chart(fig_m, width="stretch")
    with st.expander("Variables and data types"):
        st.table(pd.DataFrame([
            ["disease", "Categorical (350 levels)", "Selector and grouping"],
            ["gene_symbol", "Text", "Gene identity"],
            ["log2FoldChange_meta", "Continuous, already log scaled", "Effect size and direction"],
            ["padj_meta", "Continuous, 0 to 1, very skewed", "Significance (transformed)"],
            ["I2", "Continuous, 0 to 100, needs 2+ datasets", "Disagreement between datasets"],
            ["k_datasets", "Discrete count, 1 to 577", "Support (binned into 3 tiers)"],
        ], columns=["Variable", "Type", "Role"]).set_index("Variable"))
    with st.expander("Features I created"):
        st.markdown("- **Tier** from the best gene: 1, 2 to 5, 6+ datasets\n- **% significant of tested genes**\n"
                    "- **Median I²** of multi dataset genes\n- **-log10(padj)**, capped at 50")
    st.subheader("Added for the analysis of disease areas, similarity and disagreement")
    na = audit_f
    new_checks = pd.DataFrame([
        ["Disease area", "OCTAD has no disease type. 3 of 350 could not be placed", "Assigned from the disease name with ordered keyword rules plus manual fixes (10 areas). A judgment, reviewed by hand."],
        ["Disease by gene matrix", f"{na['n_diseases']} diseases x {na['n_symbols_total']:,} gene symbols, {na['share_cells_missing'] * 100:.0f}% of cells empty", "Empty means the gene was not tested in that disease. Kept genes measured in at least 95% of diseases: "
         f"{na['n_genes_kept']:,}. Remaining gaps set to 0 (no measured effect). Duplicate symbols averaged."],
        ["Extreme effects in the matrix", f"{na['share_cells_clipped'] * 100:.2f}% of cells beyond ±5", "Clipped at ±5 for similarity, so a few huge values do not decide which diseases look alike."],
        ["Modeling table", f"{na['n_rows_k2plus']:,} genes with 2 or more datasets, from {na['n_diseases_k2plus']} diseases", f"At most {na['cap_per_disease']:,} random genes per disease (seed {na['seed']}), so large diseases do not dominate: {na['n_model_rows']:,} rows."],
        ["I² floor at 0", f"{na['share_I2_zero_k2plus'] * 100:.0f}% of genes have I² of exactly 0", "Kept. Reported error on the raw scale and the zero spike is discussed, not removed."],
        ["Leakage", "tau² and the standard error are used to calculate I²", "Excluded as model inputs (see Why datasets disagree)."],
        ["Validation", "Genes of one disease are related", "All model validation holds out whole diseases."],
    ], columns=["Check", "Found", "Decision"])
    st.table(new_checks.set_index("Check"))
    st.caption("Catalog counts use all 7.3M rows. Charts of distributions use a 3% random sample (seed 830).")

# ----------------------------------------------------------------------------- tab 5
with tab_limits:
    st.subheader("What this app cannot tell you")
    st.markdown(
        "- Dataset count is a proxy for confidence, not a measure of it.\n"
        "- `k_datasets` can reach the hundreds, so it may count comparisons, not studies.\n"
        "- Only the 300 strongest genes per disease are plotted.\n"
        "- Descriptive only. Tier cut points (1, 2 to 5, 6+) are my choice.\n"
        "- Tiers are partly confounded with disease type (well studied cancers vs rare conditions).\n"
        "- Disease areas come from my own rules applied to disease names, so a few labels are debatable. Every area result depends on them.\n"
        "- Similarity is judged against those area labels, and two diseases in the same area need not share a signature, so retrieval scores are a rough check.\n"
        "- Diseases backed by a single dataset can still look stable under a gene split. Stability does not mean the signature is correct.\n"
        "- The disagreement model explains only part of I², works from a gene sample (up to 1,000 per disease), and cannot reproduce the many exact zeros."
    )
    st.markdown("**Other explanations to keep in mind**")
    st.markdown(
        "- Pooling more samples makes p-values smaller by construction, so high significance at high k is partly built in.\n"
        "- Shrinking effect sizes fit a winner's curse: a single small study tends to overstate an effect.\n"
        "- A low I² from two datasets is weak reassurance; two studies can barely show disagreement."
    )
    st.markdown("**Use it as a prompt to check the underlying datasets**, not to accept or discard a signature.")
    st.markdown("**Next steps:** replace the rule based area labels with curated tissue or disease annotations, and add a pathway view of the replicated genes so a disease can be judged at the biology level.")
