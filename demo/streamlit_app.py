"""
demo/streamlit_app.py
---------------------
Interactive demo for the Microbiome Knowledge Graph.

Two modes (sidebar):

1. Pipeline walkthrough (default, needs no database). Runs the project's real
   Layer 1 -> Layer 2 -> Layer 3 code on a small set of synthetic papers (or a
   paper you paste) and shows every stage's output, the resulting knowledge
   graph with provenance, and queries over it. See demo/pipeline_demo.py for
   what is real and what is reduced.
2. Live Neo4j queries. Runs the five research queries from
   graph/research_query_engine.py against a Neo4j database (for example
   Neo4j AuraDB Free). Settings come from Streamlit secrets or environment
   variables: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE (optional).

Run locally from the repository root:

    streamlit run demo/streamlit_app.py
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "demo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pipeline_demo as pdemo  # noqa: E402  (also sets up the package stubs)

st.set_page_config(page_title="Microbiome Knowledge Graph", page_icon="🧬", layout="wide")


# ═════════════════════════════════════════════════════════════════════════════
# Mode 1: pipeline walkthrough
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Loading the Layer 1 and Layer 2 components (first run takes a while)...")
def _warm_up():
    pdemo._relevance_filter()
    pdemo._nlp_modules()
    return True


@st.cache_data(show_spinner=False)
def _run_pipeline(extra_json: str):
    """Run all layers. `extra_json` holds the optional user-supplied paper."""
    papers = pdemo.load_sample_papers()
    if extra_json:
        papers.append(pdemo.PaperRecord(**json.loads(extra_json)))
    l1 = pdemo.run_layer1(papers)
    kept = [r.paper for r in l1 if r.decision == "KEEP"]
    l2 = [pdemo.run_layer2(p) for p in kept]
    kg = pdemo.run_layer3(l2)
    return l1, l2, kg


def _df(rows):
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def pipeline_page():
    st.title("🧬 Scientific Knowledge Graph for Microbiome Research")
    st.caption(
        "Walk a set of papers through all three layers and see the knowledge graph "
        "that results. Runs the project's real code. The papers are synthetic."
    )
    _warm_up()

    with st.sidebar.expander("Add your own paper (optional)"):
        title = st.text_input("Title")
        abstract = st.text_area("Abstract", height=160)
        mesh = st.text_input(
            "MeSH terms (comma separated)",
            "Humans, Gastrointestinal Microbiome",
            help="Layer 1 Stage 1 uses these to decide keep or reject.",
        )
    extra = ""
    if title.strip() and abstract.strip():
        extra = json.dumps({
            "doi": "10.0000/user.paper",
            "source": "user",
            "title": title.strip(),
            "abstract": abstract.strip(),
            "mesh_terms": [m.strip() for m in mesh.split(",") if m.strip()],
            "article_types": ["Journal Article"],
            "publication_year": 2025,
        })

    l1, l2, kg = _run_pipeline(extra)
    papers_by_key = {p.get_dedup_key(): p for p in l2}

    counts = pd.Series([r.decision for r in l1]).value_counts().to_dict()
    c = st.columns(6)
    c[0].metric("Records in", len(l1))
    c[1].metric("Duplicates", counts.get("DUPLICATE", 0))
    c[2].metric("Rejected", counts.get("REJECT", 0) + counts.get("REVIEW", 0))
    c[3].metric("Papers kept", len(l2))
    c[4].metric("Graph edges", len(kg.edges))
    c[5].metric("Claims", len(kg.claims))

    tabs = st.tabs(["Layer 1: Collection", "Layer 2: NLP", "Layer 3: Graph", "Knowledge graph", "Queries"])

    # ── Layer 1 ──────────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown(
            "Records are deduplicated by DOI/PMID, then pass through the relevance "
            "filter: **Stage 1** reads PubMed MeSH terms, **Stage 2** scores keywords "
            "with weighted rules for records without useful MeSH. (The ML, embedding "
            "and LLM stages need trained models or Ollama and are not run here.)"
        )
        rows = [{
            "decision": r.decision,
            "stage": r.stage,
            "score": round(r.score, 3),
            "reason": r.reason,
            "source": r.paper.source,
            "title": r.paper.title,
        } for r in l1]
        st.dataframe(_df(rows), width="stretch", hide_index=True)

    # ── Layer 2 ──────────────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown(
            "Each kept paper is classified, split into sections, tagged with named "
            "entities, and checked for study design and data availability."
        )
        if not l2:
            st.info("No papers passed Layer 1.")
        else:
            labels = {f"{p.doi or p.title[:40]}: {p.title[:70]}": p for p in l2}
            p = labels[st.selectbox("Paper", list(labels))]
            a, b, c2 = st.columns(3)
            a.metric("Article type", p.article_type_normalized,
                     f"confidence {p.article_type_confidence:.2f}" if p.article_type_confidence else None)
            b.metric("Study design", (p.study_design or {}).get("type", "not detected"))
            c2.metric("Sample size found", int(p.evidence_score or 0))
            left, right = st.columns(2)
            with left:
                st.subheader("Entities")
                st.dataframe(
                    _df([{"text": e.text, "label": e.label} for e in p.entities]),
                    width="stretch", hide_index=True,
                )
            with right:
                st.subheader("Data availability")
                da = p.data_availability
                if da:
                    st.write(f"**Status:** {da.status}")
                    st.write(f"**Accessions:** {', '.join(da.accession_numbers) or 'none'}")
                    st.write(f"**Repositories:** {', '.join(da.repositories) or 'none'}")
                st.subheader("Parsed sections")
                st.dataframe(
                    _df([{"type": s.section_type, "text": s.content[:120]} for s in p.sections]),
                    width="stretch", hide_index=True,
                )

    # ── Layer 3 ──────────────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown(
            "Semantic relationships are extracted from the enriched papers. Every edge "
            "keeps its **provenance** (source sentence, section, method, confidence). "
            "Edges that agree are **reified** into claims that aggregate evidence across "
            "papers, and opposite claims are flagged as conflicts."
        )
        rels = sorted({e.relation for e in kg.edges})
        pick = st.multiselect("Relationship types", rels, default=rels)
        shown = [e for e in kg.edges if e.relation in pick]
        st.dataframe(
            _df([{
                "subject": e.subject,
                "relation": e.relation,
                "object": e.object,
                "direction": e.properties.get("direction") or e.properties.get("effect_direction"),
                "p_value": e.properties.get("p_value"),
                "confidence": round(e.provenance.get("confidence_score", 0), 2),
                "paper": e.paper_id,
            } for e in shown]),
            width="stretch", hide_index=True,
        )
        if shown:
            idx = st.number_input("Inspect provenance of edge (row number)", 0, len(shown) - 1, 0)
            e = shown[int(idx)]
            st.caption(f"{e.subject} → {e.relation} → {e.object}")
            st.json({
                "source_sentence": e.provenance.get("source_sentence"),
                "section_type": e.provenance.get("section_type"),
                "extraction_method": e.provenance.get("extraction_method"),
                "extractor_version": e.provenance.get("extractor_version"),
                "confidence_score": e.provenance.get("confidence_score"),
                "validation_status": e.provenance.get("validation_status"),
                "paper_id": e.provenance.get("paper_id"),
            })

        st.subheader("Reified claims (evidence aggregated across papers)")
        st.dataframe(
            _df([{
                "subject": cl.subject_entity,
                "claim": cl.predicate,
                "object": cl.object_entity,
                "papers": len(cl.supporting_papers),
                "evidence_strength": cl.evidence_strength.value,
                "consensus_confidence": round(cl.consensus_confidence, 2),
            } for cl in kg.claims]),
            width="stretch", hide_index=True,
        )
        st.subheader("Conflicting claims")
        if kg.conflicts:
            for a, b in kg.conflicts:
                st.warning(
                    f"**{a.subject_entity}** in **{a.object_entity}**: "
                    f"{a.predicate} ({len(a.supporting_papers)} paper(s)) vs "
                    f"{b.predicate} ({len(b.supporting_papers)} paper(s))"
                )
        else:
            st.info("No conflicting claims found.")

    # ── Knowledge graph ──────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown(
            "Drag nodes, scroll to zoom, **click a node** to see what it connects to and "
            "**click an edge** to read the evidence sentences behind it. Red edges mean "
            "*increased*, blue *decreased*. Edge width shows how many papers agree."
        )
        o1, o2, o3 = st.columns(3)
        show_assoc = o1.checkbox("Disease associations", value=True)
        show_interv = o2.checkbox("Intervention effects", value=True)
        show_papers = o3.checkbox("Show papers and methods", value=False)
        generic = st.checkbox("Include generic terms such as 'gut microbiota'", value=False)
        chosen = []
        if show_assoc:
            chosen.append("REPORTS_ASSOCIATION")
        if show_interv:
            chosen.append("REPORTS_INTERVENTION_EFFECT")
        if show_papers:
            chosen.append("USES_METHODOLOGY")
        if not chosen:
            st.info("Select at least one relationship type.")
        else:
            components.html(
                pdemo.to_vis_html(kg, papers_by_key, chosen, generic, show_papers, height=660),
                height=680, scrolling=False,
            )

    # ── Queries ──────────────────────────────────────────────────────────────
    with tabs[4]:
        st.markdown(
            "These aggregate queries run over the in-memory graph from this session. "
            "The same questions run as parameterized Cypher against Neo4j in the "
            "**Live Neo4j queries** mode."
        )
        diseases = sorted({cl.object_entity for cl in kg.claims})
        if diseases:
            d = st.selectbox("Disease", diseases)
            st.subheader("Taxa ranked by supporting papers")
            st.dataframe(_df(pdemo.top_associations(kg, d)), width="stretch", hide_index=True)
            st.subheader("Taxa with conflicting evidence")
            conf = pdemo.conflicting_taxa(kg, d)
            if conf:
                st.dataframe(_df(conf), width="stretch", hide_index=True)
            else:
                st.info("No taxa have both increased and decreased reports for this disease.")
        meth = [e for e in kg.edges if e.relation == "USES_METHODOLOGY"]
        if meth:
            st.subheader("Methodology and data availability")
            st.dataframe(
                _df([{
                    "paper": e.paper_id,
                    "method": e.object,
                    "platform": e.properties.get("sequencing_platform"),
                    "sample_size": e.properties.get("sample_size"),
                    "data_availability": e.properties.get("data_availability"),
                } for e in meth]),
                width="stretch", hide_index=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# Mode 2: live Neo4j queries
# ═════════════════════════════════════════════════════════════════════════════

def _setting(name: str, default: str = "") -> str:
    """Read a setting from Streamlit secrets first, then environment variables."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


@st.cache_resource(show_spinner="Connecting to Neo4j...")
def _get_engine():
    from neo4j import GraphDatabase
    from graph.research_query_engine import ResearchQueryEngine

    uri = _setting("NEO4J_URI")
    if not uri:
        raise RuntimeError("NEO4J_URI is not set.")
    kwargs = {}
    database = _setting("NEO4J_DATABASE")
    if database:
        kwargs["database"] = database
    driver = GraphDatabase.driver(
        uri,
        auth=(_setting("NEO4J_USER", "neo4j"), _setting("NEO4J_PASSWORD")),
        **kwargs,
    )
    driver.verify_connectivity()
    return ResearchQueryEngine(driver)


def _show_result(result):
    if result.error:
        st.error(f"Query failed: {result.error}")
        return
    c1, c2 = st.columns(2)
    c1.metric("Results", result.result_count)
    c2.metric("Execution time", f"{result.execution_time_ms:.0f} ms")
    if not result.results:
        st.info("No results. Try relaxing the filters or check the entity spelling.")
        return
    df = pd.DataFrame(result.results)
    for col in df.columns:  # nested lists/dicts -> JSON text so the table renders
        if df[col].map(lambda v: isinstance(v, (list, dict))).any():
            df[col] = df[col].map(lambda v: json.dumps(v, default=str))
    st.dataframe(df, width="stretch", hide_index=True)


QUERIES = [
    "1. Cross-study disease-microbiome associations",
    "2. Intervention effectiveness evidence",
    "3. Methodology landscape and data availability",
    "4. Top associations by evidence quality",
    "5. Conflicting evidence detection",
]


def neo4j_page():
    st.title("🧬 Live Neo4j queries")
    st.caption("Runs the five research queries against the Neo4j knowledge graph.")
    try:
        engine = _get_engine()
    except Exception as exc:
        st.error(
            "Could not connect to the Neo4j database. Set `NEO4J_URI`, `NEO4J_USER` "
            "and `NEO4J_PASSWORD` in Streamlit secrets or environment variables."
        )
        st.caption(f"Details: {exc}")
        st.stop()

    choice = st.radio("Research query", QUERIES, horizontal=False)
    st.subheader(choice)

    if choice == QUERIES[0]:
        disease = st.text_input("Disease", "Type 2 Diabetes")
        study_type = st.selectbox("Study type", ["RCT", "observational", "meta_analysis", "any"])
        min_papers = st.slider("Minimum papers", 1, 20, 3)
        conf = st.slider("Confidence threshold", 0.0, 1.0, 0.7, 0.05)
        open_data = st.checkbox("Only papers with open data", value=True)
        if st.button("Run query", type="primary"):
            with st.spinner("Running..."):
                _show_result(engine.query_cross_study_associations(
                    disease=disease, study_type=study_type, min_papers=min_papers,
                    confidence_threshold=conf, require_open_data=open_data))
    elif choice == QUERIES[1]:
        types_ = st.multiselect("Intervention types", ["probiotic", "FMT", "diet", "antibiotic"],
                                default=["probiotic", "FMT", "diet"])
        min_n = st.number_input("Minimum total sample size", 0, 100000, 50, step=10)
        strength = st.selectbox("Evidence strength", ["strong", "moderate", "weak", "any"])
        if st.button("Run query", type="primary"):
            with st.spinner("Running..."):
                _show_result(engine.query_intervention_evidence(
                    intervention_types=types_, min_sample_size=int(min_n), evidence_strength=strength))
    elif choice == QUERIES[2]:
        y1, y2 = st.slider("Year range", 2015, 2026, (2020, 2024))
        methods = st.multiselect("Sequencing methods", ["16S rRNA sequencing", "shotgun metagenomics"],
                                 default=["16S rRNA sequencing", "shotgun metagenomics"])
        deposited = st.checkbox("Only papers with deposited data", value=True)
        if st.button("Run query", type="primary"):
            with st.spinner("Running..."):
                _show_result(engine.query_methodology_landscape(
                    year_start=y1, year_end=y2, sequencing_methods=methods,
                    require_deposited_data=deposited))
    elif choice == QUERIES[3]:
        disease = st.text_input("Disease", "IBD")
        top_n = st.slider("Top N", 1, 50, 10)
        min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.7, 0.05)
        if st.button("Run query", type="primary"):
            with st.spinner("Running..."):
                _show_result(engine.query_top_associations_by_evidence(
                    disease=disease, top_n=top_n, min_confidence=min_conf))
    else:
        disease = st.text_input("Disease", "Crohn's Disease")
        min_dir = st.slider("Minimum papers per direction", 1, 10, 2)
        if st.button("Run query", type="primary"):
            with st.spinner("Running..."):
                _show_result(engine.query_conflicting_evidence(
                    disease=disease, min_papers_per_direction=min_dir))


# ═════════════════════════════════════════════════════════════════════════════

mode = st.sidebar.radio("Demo mode", ["Pipeline walkthrough (no database)", "Live Neo4j queries"])
if mode.startswith("Pipeline"):
    pipeline_page()
else:
    neo4j_page()
