# src/knowledge_graph.py
# PURPOSE: Query local ConceptNet CSV for physical facts about objects
# Works fully offline, no API, no rate limits. Works on SOL too.

import csv
import json
import hashlib
import networkx as nx
from pathlib import Path
from typing import List, Dict, Optional

# ── CONFIG ───────────────────────────────────────────────────────────────────
CONCEPTNET_CSV = Path("data/conceptnet-assertions-5.7.0.csv")
CACHE_DIR      = Path("data/kg_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Only keep physical relations (ignore emotional/abstract ones)
PHYSICAL_RELATIONS = {
    "/r/HasProperty",
    "/r/MadeOf",
    "/r/UsedFor",
    "/r/CapableOf",
    "/r/Causes",
    "/r/HasA",
    "/r/PartOf",
    "/r/ReceivesAction",
}

# ── PRE-INDEX BUILDER ─────────────────────────────────────────────────────────
INDEX_PATH = Path("data/conceptnet_physical_index.json")


def build_index():
    """
    One-time scan of the full ConceptNet CSV.
    Extracts ONLY English physical relation rows and saves as a small index.
    Run once — creates a ~50MB file instead of scanning 9.5GB every time.
    """
    if INDEX_PATH.exists():
        print("  [KG] Index already exists. Loading...")
        return

    print("  [KG] Building ConceptNet physical index (one-time, ~5 min)...")
    index = {}
    count = 0

    with open(CONCEPTNET_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 5:
                continue

            rel, start, end = row[1], row[2], row[3]

            # English only
            if "/c/en/" not in start or "/c/en/" not in end:
                continue

            # Physical relations only
            if rel not in PHYSICAL_RELATIONS:
                continue

            try:
                weight = json.loads(row[4]).get("weight", 1.0)
            except Exception:
                weight = 1.0

            # Lowered threshold from 1.0 → 0.5 to retain valid physical facts
            if weight < 0.5:
                continue

            # Extract concept from URI: /c/en/rubber_ball → "rubber ball"
            start_concept = start.split("/c/en/")[-1].split("/")[0].replace("_", " ")
            end_concept   = end.split("/c/en/")[-1].split("/")[0].replace("_", " ")
            rel_label     = rel.split("/")[-1]

            if start_concept not in index:
                index[start_concept] = []
            index[start_concept].append({
                "rel":    rel_label,
                "end":    end_concept,
                "weight": weight
            })

            count += 1
            if count % 100000 == 0:
                print(f"  [KG] Processed {count:,} rows, {len(index):,} concepts...")

    # Atomic write — safe against mid-write kills on SOL
    tmp = INDEX_PATH.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(index, f)
    tmp.rename(INDEX_PATH)

    print(f"  [KG] Index built: {len(index):,} concepts, {count:,} facts → {INDEX_PATH}")


def load_index() -> dict:
    """Load the pre-built index."""
    if not INDEX_PATH.exists():
        build_index()
    with open(INDEX_PATH) as f:
        return json.load(f)


# Global index — loaded once per process
_index = None


def get_index() -> dict:
    global _index
    if _index is None:
        _index = load_index()
    return _index


# ── CACHE HELPERS ─────────────────────────────────────────────────────────────
def _cache_key(concept: str) -> str:
    return hashlib.md5(concept.encode()).hexdigest()


def _load_cache(concept: str) -> Optional[list]:
    f = CACHE_DIR / f"{_cache_key(concept)}.json"
    if f.exists():
        with open(f) as fp:
            return json.load(fp)
    return None


def _save_cache(concept: str, data: list):
    f = CACHE_DIR / f"{_cache_key(concept)}.json"
    with open(f, "w") as fp:
        json.dump(data, fp)


# ── CORE QUERY ────────────────────────────────────────────────────────────────
def query_conceptnet(concept: str, limit: int = 100) -> List[dict]:
    """Query the pre-built index — instant lookup, no CSV scanning."""
    cached = _load_cache(concept)
    if cached is not None:
        return cached

    index = get_index()
    # Normalize: underscores → spaces to match index keys
    concept_key = concept.lower().replace("_", " ")

    # Sort by weight descending before slicing
    rows = sorted(
        index.get(concept_key, []),
        key=lambda x: x["weight"],
        reverse=True
    )[:limit]

    results = []
    for row in rows:
        results.append({
            "rel":    {"@id": f"/r/{row['rel']}", "label": row["rel"]},
            "start":  {"@id": f"/c/en/{concept_key}", "label": concept_key},
            "end":    {"@id": f"/c/en/{row['end']}", "label": row["end"]},
            "weight": row["weight"]
        })

    _save_cache(concept, results)
    return results


# ── BUILD KNOWLEDGE GRAPH ─────────────────────────────────────────────────────
def build_physical_kg(objects: List[str], depth: int = 2) -> nx.DiGraph:
    """
    Build a knowledge graph for a list of objects.
    depth=1 → direct facts only (fast)
    depth=2 → also looks up connected concepts (richer, recommended)
    """
    G = nx.DiGraph()
    # Fixed: index keys use spaces, not underscores
    frontier = [obj.lower() for obj in objects]
    visited  = set()

    for current_depth in range(depth):
        next_frontier = []

        for concept in frontier:
            if concept in visited:
                continue
            visited.add(concept)

            edges = query_conceptnet(concept, limit=100)

            for edge in edges:
                rel    = edge["rel"]["label"]
                start  = edge["start"]["label"].lower()
                end    = edge["end"]["label"].lower()
                weight = edge["weight"]

                G.add_node(start)
                G.add_node(end)
                G.add_edge(start, end, relation=rel, weight=weight)

                if end not in visited:
                    next_frontier.append(end)

        frontier = next_frontier

    print(f"  [KG] Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


# ── GET FACTS ─────────────────────────────────────────────────────────────────
def get_facts_for_object(obj: str, kg: nx.DiGraph) -> List[str]:
    """Return readable fact sentences for an object from the KG."""
    facts = []
    candidates = [obj.lower(), obj.lower().replace(" ", "_")]
    candidates += obj.lower().split()

    for candidate in candidates:
        if candidate in kg.nodes:
            for _, neighbor, data in kg.out_edges(candidate, data=True):
                rel    = data.get("relation", "RelatesTo")
                weight = data.get("weight", 1.0)
                facts.append(f"{candidate} {rel} {neighbor} (confidence: {weight:.1f})")

    # Deduplicate preserving order
    seen = set()
    return [f for f in facts if not (f in seen or seen.add(f))]


# ── PHYSICS RULES ─────────────────────────────────────────────────────────────
PHYSICS_RULES = {
    "shadow":      ["Shadows fall OPPOSITE to the light source",
                    "Object size affects shadow size"],
    "buoyancy":    ["Objects less dense than water float",
                    "Objects denser than water sink",
                    "Wood floats, steel sinks"],
    "elasticity":  ["Rubber is highly elastic and bounces",
                    "Glass is not elastic and shatters",
                    "More elastic = bounces higher"],
    "gravity":     ["All objects fall at 9.8 m/s² regardless of weight",
                    "Heavier objects do NOT fall faster"],
    "heat":        ["Heat flows from hot to cold",
                    "Metal conducts heat faster than wood or plastic",
                    "Copper is the best common heat conductor"],
    "reflection":  ["Angle of reflection = angle of incidence",
                    "Smooth surfaces reflect clearly",
                    "Rough surfaces scatter light"],
}


def get_physics_rules(objects: List[str]) -> List[str]:
    """Get relevant physics rules for a list of objects."""
    relevant = []
    for obj in objects:
        o = obj.lower()
        if any(k in o for k in ["shadow", "shade"]):
            relevant.extend(PHYSICS_RULES["shadow"])
        if any(k in o for k in ["water", "float", "sink", "wood", "steel"]):
            relevant.extend(PHYSICS_RULES["buoyancy"])
        if any(k in o for k in ["rubber", "ball", "elastic", "spring", "bounce"]):
            relevant.extend(PHYSICS_RULES["elasticity"])
        if any(k in o for k in ["fall", "drop", "gravity", "feather"]):
            relevant.extend(PHYSICS_RULES["gravity"])
        if any(k in o for k in ["metal", "heat", "copper", "fire", "temperature"]):
            relevant.extend(PHYSICS_RULES["heat"])
        if any(k in o for k in ["mirror", "glass", "reflect", "light"]):
            relevant.extend(PHYSICS_RULES["reflection"])

    seen = set()
    return [r for r in relevant if not (r in seen or seen.add(r))]


# ── QUICK TEST ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing knowledge_graph.py with local ConceptNet...\n")
    objects = ["rubber", "glass"]
    kg = build_physical_kg(objects, depth=1)

    for obj in objects:
        facts = get_facts_for_object(obj, kg)
        print(f"Facts about '{obj}':")
        for f in facts[:5]:
            print(f"  - {f}")
        print()

    rules = get_physics_rules(["rubber ball", "glass ball"])
    print(f"Physics rules: {len(rules)}")
    for r in rules:
        print(f"  * {r}")
