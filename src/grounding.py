# src/grounding.py
# PURPOSE: Filter KG facts and build enriched prompts for the VLM.
# Updated for free-form explanation output (no MCQ answer choices in prompt).

import re
import logging
from typing import List, Optional
from sentence_transformers import SentenceTransformer, util
import torch
from src.knowledge_graph import build_physical_kg, get_facts_for_object, get_physics_rules

logger = logging.getLogger(__name__)

# Words that indicate non-physical/irrelevant facts
NOISE_WORDS = [
    "making love", "sex", "pencil", "writing",
    "half full", "half empty", "philosophy", "optimis", "pessimis",
    "colour", "green", "coloured", "colored",
    "inverted", "toy", "play with", "fun",
    "orange juice", "hold water", "hold orange",
]

OBJECT_EXPANSIONS = {
    "rubber":   ["rubber", "elastic", "elasticity"],
    "glass":    ["glass", "brittle"],
    "metal":    ["metal", "steel"],
    "wood":     ["wood", "wooden"],
    "plastic":  ["plastic", "polymer"],
    "water":    ["water", "liquid"],
    "stone":    ["stone", "rock"],
    "copper":   ["copper", "metal"],
    "iron":     ["iron", "metal"],
    "spring":   ["spring", "elastic"],
    "balloon":  ["balloon", "rubber"],
    "mirror":   ["mirror", "glass"],
}

ALWAYS_KEEP_TERMS = [
    "elastic", "rebound", "recoil", "stretch", "bounce", "bounces",
    "fragile", "brittle", "shatter", "break", "rigid", "flexible",
    "dense", "density", "float", "sink", "heavy", "light",
    "conduct", "insulate", "heat", "temperature",
    "reflect", "transparent", "opaque",
]

# Maximum KG facts injected per object — keeps prompts short enough to
# leave room for the target explanation inside the 2048-token window.
MAX_FACTS_PER_OBJECT = 5

# Maximum total relevant facts across all objects
MAX_TOTAL_FACTS = 10


# ── NOISE FILTER ──────────────────────────────────────────────────────────────

def remove_noisy_facts(facts: List[str]) -> List[str]:
    """Remove clearly non-physical or irrelevant facts."""
    cleaned = []
    for fact in facts:
        fact_lower = fact.lower()
        if not any(noise in fact_lower for noise in NOISE_WORDS):
            cleaned.append(fact)
    return cleaned


# ── SIMILARITY MODEL ──────────────────────────────────────────────────────────

_similarity_model = None


def get_similarity_model() -> SentenceTransformer:
    """Load sentence similarity model once, cached after first call."""
    global _similarity_model
    if _similarity_model is None:
        logger.info("[Grounding] Loading sentence similarity model...")
        _similarity_model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("[Grounding] Model loaded!")
    return _similarity_model


# ── OBJECT EXTRACTION ─────────────────────────────────────────────────────────

def extract_objects_from_question(question: str) -> List[str]:
    """
    Extract physical objects from a question string using keyword matching.
    E.g. "A rubber ball and a glass ball are dropped" → ["rubber", "glass", "ball"]
    """
    PHYSICAL_KEYWORDS = [
        "rubber", "glass", "metal", "wood", "wooden", "plastic",
        "steel", "iron", "copper", "stone", "rock", "paper",
        "water", "ice", "fire", "cloth", "fabric", "cotton",
        "ball", "spring", "rope", "wire", "balloon", "mirror",
        "feather", "diamond", "foam", "sponge", "brick", "concrete",
        "aluminum", "silver", "gold", "lead", "marble", "clay",
        "candle", "wax", "oil", "sand", "soil", "leather",
        "liquid", "fluid", "particle", "gas", "vapor", "steam",
        "wave", "current", "flow", "pressure", "force", "energy",
        "magnet", "electric", "charge", "friction", "gravity",
        "beam", "ray", "lens", "prism", "crystal",
        "light", "lighting", "shadow", "reflection", "refraction",
        "transparent", "opaque", "heat", "temperature", "cold",
        "hot", "freeze", "melt", "motion", "speed", "velocity",
        "acceleration", "momentum", "weight", "mass", "density",
        "volume", "pressure",
        # FIX WARN 6: removed non-physical artifact keywords that were
        # causing empty KG lookups ("preventing pregnancy", "correcting
        # writing", "erase", "erasing")
    ]

    question_lower = question.lower()
    found = []
    for keyword in PHYSICAL_KEYWORDS:
        if re.search(rf'\b{keyword}\b', question_lower):
            found.append(keyword)

    seen = set()
    return [o for o in found if not (o in seen or seen.add(o))]


# ── RELEVANCE FILTER ──────────────────────────────────────────────────────────

def filter_relevant_facts(facts: List[str], question: str,
                          threshold: float = 0.30) -> List[str]:
    """
    Keep facts semantically relevant to the question.
    Always retains facts containing key physical terms regardless of score.
    Caps output at MAX_TOTAL_FACTS to keep prompts short.
    """
    if not facts:
        return []

    model        = get_similarity_model()
    q_embedding  = model.encode(question, convert_to_tensor=True)
    f_embeddings = model.encode(facts,    convert_to_tensor=True)
    scores       = util.cos_sim(q_embedding, f_embeddings)[0]

    # Score all facts, always-keep terms get a bonus score of 1.0
    scored = []
    for fact, score in zip(facts, scores):
        fact_lower  = fact.lower()
        always_keep = any(term in fact_lower for term in ALWAYS_KEEP_TERMS)
        final_score = 1.0 if always_keep else score.item()
        if always_keep or score.item() > threshold:
            scored.append((final_score, fact))

    # Sort by score descending and cap total
    scored.sort(key=lambda x: x[0], reverse=True)
    return [f for _, f in scored[:MAX_TOTAL_FACTS]]


# ── LINEARIZER ────────────────────────────────────────────────────────────────

def linearize_knowledge(facts: List[str]) -> str:
    """Convert a list of KG facts into clean human-readable text."""
    if not facts:
        return "No specific physical knowledge retrieved."

    lines = []
    for fact in facts:
        fact_clean = (fact
            .replace("HasProperty",    "has the property:")
            .replace("MadeOf",         "is made of:")
            .replace("UsedFor",        "is used for:")
            .replace("CapableOf",      "is capable of:")
            .replace("Causes",         "can cause:")
            .replace("HasA",           "has:")
            .replace("PartOf",         "is part of:")
            .replace("ReceivesAction", "can receive the action:")
        )
        fact_clean = fact_clean.split("(confidence")[0].strip()
        lines.append(f"  - {fact_clean}")

    return "\n".join(lines)


# ── MAIN PROMPT BUILDER ───────────────────────────────────────────────────────

def build_augmented_prompt(question: str,
                           choices: dict,
                           objects: Optional[List[str]] = None,
                           scene_description: str = "",
                           kg_depth: int = 1) -> str:
    """
    Builds the complete KG-enriched prompt for the VLM.

    Updated for free-form explanation output:
    - Removed [ANSWER CHOICES] block (no MCQ format)
    - Removed verbose [INSTRUCTIONS] block (saves ~60 tokens per prompt)
    - KG facts capped at MAX_FACTS_PER_OBJECT and MAX_TOTAL_FACTS
    - Prompt instructs model to output PREDICTION / CONFIDENCE / REASONING

    NOTE: Call this only from data_prep.py (preprocessing), NOT inside
    Dataset.__getitem__ or any training loop — it is too slow for runtime use.
    """
    # Step 1: Extract objects if not provided
    if objects is None:
        objects = extract_objects_from_question(question)

    logger.debug(f"[Grounding] Objects detected: {objects}")

    # Step 2: Expand objects to related physical terms
    expanded_objects = []
    for obj in objects:
        expanded_objects.append(obj)
        expanded_objects.extend(OBJECT_EXPANSIONS.get(obj, []))
    seen = set()
    expanded_objects = [o for o in expanded_objects if not (o in seen or seen.add(o))]

    logger.debug(f"[Grounding] Expanded objects: {expanded_objects}")

    # Step 3: Build KG and gather facts — cap per object to control length
    if expanded_objects:
        kg        = build_physical_kg(expanded_objects, depth=kg_depth)
        all_facts = []
        for obj in expanded_objects:
            obj_facts = get_facts_for_object(obj, kg)
            all_facts.extend(obj_facts[:MAX_FACTS_PER_OBJECT])  # cap per object
    else:
        all_facts = []

    # Step 4: Denoise then filter by relevance
    all_facts      = remove_noisy_facts(all_facts)
    relevant_facts = filter_relevant_facts(all_facts, question)  # capped internally

    logger.debug(
        f"[Grounding] Facts: {len(all_facts)} total → {len(relevant_facts)} relevant"
    )

    # Step 5: Get physics rules (use original objects, not expanded)
    physics_rules = get_physics_rules(objects)

    # Step 6: Detect task type
    q_lower = question.lower()
    if any(w in q_lower for w in ["property", "material", "made", "texture", "hardest"]):
        task_type = "physical object properties"
    elif any(w in q_lower for w in ["shadow", "reflect", "light", "optic"]):
        task_type = "optical and lighting phenomena"
    elif any(w in q_lower for w in ["fall", "bounce", "move", "force", "speed", "drop"]):
        task_type = "physical dynamics and motion"
    elif any(w in q_lower for w in ["where", "position", "between", "next to", "float", "sink"]):
        task_type = "spatial and physical scene understanding"
    else:
        task_type = "physical commonsense reasoning"

    # Step 7: Assemble prompt
    # CHANGED: removed [ANSWER CHOICES] and verbose [INSTRUCTIONS] blocks.
    # The old MCQ instruction ("Answer with ONLY the letter A/B/C/D") is
    # replaced with free-form output instructions.
    # This saves ~60-80 tokens per prompt, reducing window overflow.
    knowledge_text = linearize_knowledge(relevant_facts)
    rules_text     = "\n".join(f"  * {r}" for r in physics_rules[:3])  # cap at 3 rules

    prompt = f"""[TASK]: {task_type}

[RETRIEVED PHYSICAL KNOWLEDGE]:
{knowledge_text}

[RELEVANT PHYSICS RULES]:
{rules_text if rules_text else "  * Apply general physical reasoning"}

[SCENE DESCRIPTION]:
{scene_description if scene_description else "Reason from the physical knowledge and image."}

[QUESTION]: {question}

Answer in this format:
PREDICTION: [your answer]
CONFIDENCE: [0.0-1.0]
REASONING: [2-3 sentences using the facts above]"""

    return prompt


# ── QUICK TEST ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    question = "A rubber ball and a glass ball are dropped from the same height. Which one bounces higher?"
    choices  = {"A": "Rubber ball", "B": "Glass ball",
                "C": "Both equally", "D": "Neither bounces"}

    print("Building augmented prompt...\n")
    prompt = build_augmented_prompt(question, choices)

    print("\n" + "="*60)
    print("FINAL AUGMENTED PROMPT:")
    print("="*60)
    print(prompt)
    print(f"\nPrompt length: {len(prompt)} chars")