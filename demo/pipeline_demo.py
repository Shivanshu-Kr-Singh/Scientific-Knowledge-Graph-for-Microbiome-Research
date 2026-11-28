"""
demo/pipeline_demo.py
---------------------
Runs the project's real Layer 1, Layer 2 and Layer 3 code on a small paper set
and builds an in-memory knowledge graph. No Neo4j, network access, GPU or LLM
is needed.

What is real and what is reduced for the demo:

Layer 1  MetadataFilter (Stage 1, MeSH) and RelevanceFilter Stage 2 (weighted
         rules) are the real classes. Dedup uses PaperRecord.get_dedup_key().
         The ML, embedding and LLM stages need trained models or Ollama and are
         not run here. The paper collectors need network access and are not run.
Layer 2  ArticleClassifier, SectionParser, NERExtractor (rule tier),
         DataAvailabilityExtractor, study-design and evidence extractors are the
         real classes. Full-text fetching, BioBERT, LLM NER and ontology
         grounding (which call external services) are skipped.
Layer 3  SemanticRelationshipExtractor, ProvenanceMetadata and
         RelationshipReifier are the real classes. The in-memory graph and
         aggregate queries below stand in for the Neo4j loader and
         ResearchQueryEngine.
"""

from __future__ import annotations

import json
import sys
import types
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = Path(__file__).resolve().parent / "sample_papers.json"


def _bootstrap() -> None:
    """
    Make `collectors`, `nlp` and `graph` importable without running their
    __init__.py files, which pull in the whole collection/ingestion stack
    (network clients, torch, Neo4j loader). The demo only needs the modules
    inside them.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    for name in ("collectors", "nlp", "graph"):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(ROOT / name)]
            sys.modules[name] = pkg


_bootstrap()

from models import PaperRecord  # noqa: E402
from collectors.metadata_filter import MetadataFilter  # noqa: E402
from nlp.article_classifier import ArticleClassifier  # noqa: E402
from nlp.data_availability import DataAvailabilityExtractor  # noqa: E402
from nlp.enriched_record import EnrichedPaperRecord  # noqa: E402
from nlp.evidence_extractor import extract as extract_evidence  # noqa: E402
from nlp.ner import NERExtractor  # noqa: E402
from nlp.section_parser import SectionParser  # noqa: E402
from nlp.study_design import extract_design  # noqa: E402
from graph.relationship_reifier import RelationshipReifier  # noqa: E402
from graph.semantic_extractor import SemanticRelationshipExtractor  # noqa: E402


# ── Data loading ──────────────────────────────────────────────────────────────

def load_sample_papers() -> List[PaperRecord]:
    data = json.loads(SAMPLE_PATH.read_text())
    return [PaperRecord(**p) for p in data["papers"]]


# ── Layer 1 ───────────────────────────────────────────────────────────────────

@dataclass
class Layer1Row:
    paper: PaperRecord
    decision: str          # KEEP | REJECT | DUPLICATE | REVIEW
    stage: str
    score: float
    reason: str


_RELEVANCE = None


def _relevance_filter():
    """Create the real RelevanceFilter once (only Stage 2 is used)."""
    global _RELEVANCE
    if _RELEVANCE is None:
        from collectors.relevance_filter import RelevanceFilter
        _RELEVANCE = RelevanceFilter()
    return _RELEVANCE


def run_layer1(papers: List[PaperRecord]) -> List[Layer1Row]:
    """Deduplicate, then apply Stage 1 (MeSH) and Stage 2 (rules) filtering."""
    meta = MetadataFilter()
    rel = _relevance_filter()
    seen: Dict[str, PaperRecord] = {}
    rows: List[Layer1Row] = []
    for p in papers:
        key = p.get_dedup_key()
        if key in seen:
            rows.append(Layer1Row(p, "DUPLICATE", "dedup", 1.0,
                                  f"same key as an earlier record ({key})"))
            continue
        seen[key] = p

        v1 = meta.evaluate(p)
        if v1.decision == "KEEP":
            rows.append(Layer1Row(p, "KEEP", "stage1_metadata", v1.score, v1.reason))
            continue
        if v1.decision == "REJECT":
            rows.append(Layer1Row(p, "REJECT", "stage1_metadata", v1.score, v1.reason))
            continue

        v2 = rel._stage2_rules(p)
        if v2.keep:
            decision = "KEEP"
        elif v2.review:
            decision = "REVIEW"
        else:
            decision = "REJECT"
        rows.append(Layer1Row(p, decision, "stage2_rules", v2.score, v2.reason))
    return rows


# ── Layer 2 ───────────────────────────────────────────────────────────────────

_NLP: Dict[str, Any] = {}


def _nlp_modules() -> Dict[str, Any]:
    if not _NLP:
        _NLP.update(
            classifier=ArticleClassifier(),
            parser=SectionParser(),
            ner=NERExtractor(use_model=False, use_llm=False),
            data_av=DataAvailabilityExtractor(),
        )
    return _NLP


def run_layer2(paper: PaperRecord) -> EnrichedPaperRecord:
    """Run the Layer 2 NLP modules on one paper (abstract only, rule-based NER)."""
    m = _nlp_modules()
    article_type, conf = m["classifier"].classify(
        article_types_raw=paper.article_types, title=paper.title, abstract=paper.abstract
    )
    sections = m["parser"].parse_abstract(paper.abstract)
    entities = m["ner"].extract(title=paper.title, abstract=paper.abstract, sections=sections or None)
    grouped = m["ner"].group_entities(entities)
    data_av = m["data_av"].extract(sections=sections, abstract=paper.abstract)
    design = extract_design(paper.abstract)
    evidence = extract_evidence(paper.abstract or "")

    fields = paper.model_dump()
    fields.pop("full_text", None)
    return EnrichedPaperRecord(
        **fields,
        article_type_normalized=article_type,
        article_type_confidence=conf,
        sections=sections,
        entities=entities,
        taxa=grouped.get("taxon", []),
        diseases=grouped.get("disease", []),
        methods=grouped.get("method", []),
        body_sites=grouped.get("body_site", []),
        treatments=grouped.get("treatment", []),
        metabolites=grouped.get("metabolite", []),
        sequencing_platforms=grouped.get("sequencing_platform", []),
        data_availability=data_av,
        study_design=design,
        evidence_score=evidence.get("sample_size", 0),
        datasets=evidence.get("datasets", []),
        nlp_processed_at=datetime.now(timezone.utc).isoformat(),
        nlp_version="demo",
    )


# ── Layer 3 ───────────────────────────────────────────────────────────────────

@dataclass
class KGEdge:
    subject: str
    relation: str
    object: str
    paper_id: str
    properties: Dict[str, Any]
    provenance: Dict[str, Any]


@dataclass
class KGResult:
    edges: List[KGEdge] = field(default_factory=list)
    claims: List[Any] = field(default_factory=list)          # ScientificClaim
    conflicts: List[Tuple[Any, Any]] = field(default_factory=list)


def _edge_from_relationship(rel) -> KGEdge:
    prov = rel.provenance.model_dump(mode="json") if getattr(rel, "provenance", None) else {}
    return KGEdge(
        subject=rel.source_entity,
        relation=rel.relation_type.value,
        object=rel.target_entity,
        paper_id=prov.get("paper_id", ""),
        properties=dict(rel.properties),
        provenance=prov,
    )


def run_layer3(enriched: List[EnrichedPaperRecord]) -> KGResult:
    """Extract semantic relationships, then reify them into aggregated claims."""
    extractor = SemanticRelationshipExtractor()
    reifier = RelationshipReifier()
    result = KGResult()
    rels = []
    papers_by_id = {p.get_dedup_key(): p for p in enriched}

    for paper in enriched:
        for fn in (
            extractor.extract_associations,
            extractor.extract_intervention_effects,
            extractor.extract_methodology_usage,
        ):
            try:
                rels.extend(fn(paper))
            except Exception:
                continue

    result.edges = [_edge_from_relationship(r) for r in rels]

    # Reify association edges: one claim per (taxon, disease, direction).
    groups: Dict[Tuple[str, str, str], List[Any]] = defaultdict(list)
    for r in rels:
        if r.relation_type.value != "REPORTS_ASSOCIATION":
            continue
        direction = r.properties.get("direction")
        if direction in ("increased", "decreased"):
            groups[(r.source_entity, r.target_entity, direction)].append(r)

    for (taxon, disease, direction), group in groups.items():
        evidence = [r.provenance for r in group]
        p_values = [r.properties.get("p_value") for r in group if r.properties.get("p_value") is not None]
        first_paper = papers_by_id.get(evidence[0].paper_id)
        pub_date = first_paper.publication_date if first_paper else None
        try:
            claim = reifier.reify_claim(
                subject=taxon,
                # Avoid the word "associated" here: detect_conflicting_claims
                # treats it as non-committal and never flags such claims.
                predicate=f"{direction}_abundance_in",
                object_entity=disease,
                supporting_evidence=evidence,
                p_value=min(p_values) if p_values else None,
                article_type=first_paper.article_type_normalized if first_paper else None,
                publication_date=pub_date,
            )
            result.claims.append(claim)
        except ValueError:
            continue

    result.conflicts = reifier.detect_conflicting_claims(result.claims)
    return result


# ── Query layer over the in-memory graph ─────────────────────────────────────

def _disease_matches(name: str, query: str) -> bool:
    return query.strip().lower() in name.lower() or name.lower() in query.strip().lower()


def top_associations(kg: KGResult, disease: str, min_papers: int = 1) -> List[Dict[str, Any]]:
    """Per taxon: papers, direction counts, consensus direction (query 1/4 style)."""
    per_taxon: Dict[str, Dict[str, set]] = defaultdict(lambda: {"increased": set(), "decreased": set()})
    for c in kg.claims:
        if not _disease_matches(c.object_entity, disease):
            continue
        direction = "increased" if c.predicate.startswith("increased") else "decreased"
        per_taxon[c.subject_entity][direction].update(c.supporting_papers)
    rows = []
    for taxon, d in per_taxon.items():
        inc, dec = len(d["increased"]), len(d["decreased"])
        total = inc + dec
        if total < min_papers:
            continue
        consensus = "increased" if inc > dec else "decreased" if dec > inc else "mixed"
        rows.append({
            "taxon": taxon,
            "papers": total,
            "increased": inc,
            "decreased": dec,
            "consensus": consensus,
            "consistency_%": round(100 * max(inc, dec) / total, 1),
        })
    return sorted(rows, key=lambda r: (-r["papers"], r["taxon"]))


def conflicting_taxa(kg: KGResult, disease: str) -> List[Dict[str, Any]]:
    """Taxa reported as both increased and decreased (query 5 style)."""
    return [
        r for r in top_associations(kg, disease)
        if r["increased"] > 0 and r["decreased"] > 0
    ]


# ── Graph rendering (Graphviz DOT) ────────────────────────────────────────────

def _q(s: str) -> str:
    return '"' + s.replace('"', "'") + '"'


def to_dot(
    kg: KGResult,
    papers: Dict[str, EnrichedPaperRecord],
    relations: Optional[List[str]] = None,
    include_generic_taxa: bool = False,
) -> str:
    """
    Graphviz DOT for the in-memory graph.

    Edge kinds: taxon -> disease (REPORTS_ASSOCIATION, coloured by direction),
    paper -> taxon (REPORTS_INTERVENTION_EFFECT), paper -> method
    (USES_METHODOLOGY). Every edge is also linked to its source paper.
    """
    relations = relations or ["REPORTS_ASSOCIATION", "REPORTS_INTERVENTION_EFFECT", "USES_METHODOLOGY"]
    lines = ["digraph KG {", "rankdir=LR;", 'node [fontname="Helvetica", fontsize=10];']
    seen_nodes = set()

    def node(name: str, kind: str) -> None:
        if name in seen_nodes:
            return
        seen_nodes.add(name)
        style = {
            "taxon": 'shape=ellipse, style=filled, fillcolor="#cfe8cf"',
            "disease": 'shape=box, style="filled,rounded", fillcolor="#f5c6c6"',
            "paper": 'shape=note, style=filled, fillcolor="#e8e8f5"',
            "method": 'shape=hexagon, style=filled, fillcolor="#fdebd0"',
        }[kind]
        lines.append(f"{_q(name)} [{style}];")

    def paper_label(paper_id: str) -> str:
        p = papers.get(paper_id)
        return p.doi if p and p.doi else paper_id

    generic = {"gut microbiota", "fecal microbiota", "dysbiosis", "microbiota", "microbiome"}
    for e in kg.edges:
        if e.relation not in relations:
            continue
        if e.relation == "REPORTS_ASSOCIATION":
            if not include_generic_taxa and e.subject.lower() in generic:
                continue
            direction = e.properties.get("direction", "")
            color = "#c0392b" if direction == "increased" else "#2471a3" if direction == "decreased" else "#7f8c8d"
            arrow = "↑" if direction == "increased" else "↓" if direction == "decreased" else ""
            node(e.subject, "taxon")
            node(e.object, "disease")
            node(paper_label(e.paper_id), "paper")
            lines.append(f'{_q(paper_label(e.paper_id))} -> {_q(e.subject)} [color="#bbbbbb", arrowsize=0.5];')
            lines.append(
                f'{_q(e.subject)} -> {_q(e.object)} [color="{color}", '
                f'label="{arrow} {direction}", fontsize=9, fontcolor="{color}"];'
            )
        elif e.relation == "REPORTS_INTERVENTION_EFFECT":
            if not include_generic_taxa and e.object.lower() in generic:
                continue
            itype = e.properties.get("intervention_type", "intervention")
            direction = e.properties.get("effect_direction", "")
            arrow = "↑" if direction == "increased" else "↓" if direction == "decreased" else ""
            node(e.object, "taxon")
            node(paper_label(e.paper_id), "paper")
            lines.append(
                f'{_q(paper_label(e.paper_id))} -> {_q(e.object)} [color="#8e44ad", style=dashed, '
                f'label="{itype} {arrow}", fontsize=9, fontcolor="#8e44ad"];'
            )
        elif e.relation == "USES_METHODOLOGY":
            node(e.object, "method")
            node(paper_label(e.paper_id), "paper")
            lines.append(
                f'{_q(paper_label(e.paper_id))} -> {_q(e.object)} [color="#d68910", style=dotted, '
                f'label="uses", fontsize=9, fontcolor="#d68910"];'
            )
    lines.append("}")
    return "\n".join(lines)
