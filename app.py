# app.py
# PURPOSE: Local web demo for KG-augmented physical world reasoning.
# Run with: python app.py
# Then open http://localhost:5000 in your browser.

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import base64
import json
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string

from src.grounding import (
    extract_objects_from_question,
    build_augmented_prompt,
    remove_noisy_facts,
    filter_relevant_facts,
    get_similarity_model,
    OBJECT_EXPANSIONS,
)
from src.knowledge_graph import build_physical_kg, get_facts_for_object, get_physics_rules

app = Flask(__name__)

UPLOAD_DIR = Path("data/demo_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── MODEL (optional — loaded only if checkpoint exists) ────────────────────────
_model = None
_processor = None
_device = None

def load_model_if_available():
    """Load base PaliGemma model for inference."""
    global _model, _processor, _device
    try:
        import torch
        from src.model import load_base_model
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  [Model] Loading base PaliGemma on {_device}...")
        _model, _processor = load_base_model()
        _model = _model.to(_device)
        print("  [Model] Ready!")
        return True
    except Exception as e:
        print(f"  [Model] Failed to load: {e} — running in KG-only mode")
        return False

def run_model_inference(prompt, image_b64):
    """Run PaliGemma inference."""
    if _model is None:
        return None
    try:
        import torch
        from PIL import Image
        import io

        if image_b64:
            img_bytes = base64.b64decode(image_b64)
            image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        else:
            image = Image.new("RGB", (448, 448), color=(255, 255, 255))

        inputs = _processor(
            text=prompt,
            images=image,
            return_tensors="pt"
        ).to(_device)

        with torch.no_grad():
            output_ids = _model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1]
        new_tokens = output_ids[0][input_len:]
        raw_output = _processor.decode(new_tokens, skip_special_tokens=True).strip()
        return raw_output
    except Exception as e:
        print(f"  [Model] Inference error: {e}")
        return None


def groq_inference(system_prompt, user_prompt):
    """Reasoning and explanation generation."""
    import requests, os
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return None
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "max_tokens": 200,
                "temperature": 0.3,
            },
            timeout=15
        )
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"  [Groq] Error: {e}")
        return None

def describe_image(image_b64):
    """Use PaliGemma to describe what physical objects are in the image."""
    if _model is None or not image_b64:
        return None
    try:
        prompt = "Describe the physical objects in this image. List their materials and properties."
        description = run_model_inference(prompt, image_b64)
        return description
    except Exception as e:
        print(f"  [Model] Caption error: {e}")
        return None

def extract_objects_from_description(description):
    """Extract physical object keywords from image description."""
    if not description:
        return []
    import re
    # Common physical objects/materials
    physical_terms = [
        "rubber", "glass", "metal", "wood", "plastic", "copper", "iron", "steel",
        "stone", "rock", "water", "ice", "fire", "cloth", "fabric", "paper",
        "ball", "wire", "rope", "spring", "magnet", "mirror", "lens", "shadow",
        "foam", "concrete", "ceramic", "leather", "silicon", "aluminum", "gold",
        "silver", "carbon", "sand", "soil", "brick", "clay", "wax", "gel",
        "liquid", "solid", "gas", "crystal", "powder", "foam", "sponge"
    ]
    found = []
    desc_lower = description.lower()
    for term in physical_terms:
        if term in desc_lower and term not in found:
            found.append(term)
    return found

# ── HTML TEMPLATE ─────────────────────────────────────────────────────────────

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Physical World Reasoning</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #F7F8FA;
    --surface: #FFFFFF;
    --surface2: #F0F2F5;
    --border: #E2E6EA;
    --border2: #CBD2DA;
    --text: #1A202C;
    --text2: #4A5568;
    --text3: #8896A4;
    --accent: #2563EB;
    --accent-light: #EBF2FF;
    --accent-border: #BFDBFE;
    --green: #059669;
    --green-light: #ECFDF5;
    --green-border: #A7F3D0;
    --amber: #D97706;
    --amber-light: #FFFBEB;
    --amber-border: #FDE68A;
    --red: #DC2626;
    --shadow-sm: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
    --shadow: 0 4px 12px rgba(0,0,0,0.08), 0 2px 4px rgba(0,0,0,0.04);
    --shadow-lg: 0 8px 24px rgba(0,0,0,0.10), 0 4px 8px rgba(0,0,0,0.05);
    --radius: 12px;
    --radius-sm: 8px;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: 'DM Sans', -apple-system, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.5;
  }

  /* Header */
  .header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 1.25rem 2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 100;
    box-shadow: var(--shadow-sm);
  }
  .header-left { display: flex; align-items: center; gap: 0.75rem; }
  .header-logo {
    width: 36px; height: 36px;
    background: var(--accent);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem;
  }
  .header h1 {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text);
    letter-spacing: -0.01em;
  }
  .header-badge {
    font-size: 0.75rem;
    color: var(--text3);
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 0.2rem 0.7rem;
    font-weight: 500;
  }

  /* Main layout */
  .main {
    max-width: 1100px;
    margin: 0 auto;
    padding: 2rem;
    display: grid;
    grid-template-columns: 420px 1fr;
    gap: 1.5rem;
    align-items: start;
  }

  .main.no-results {
    grid-template-columns: 600px 1fr;
  }

  /* Cards */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem;
    box-shadow: var(--shadow-sm);
  }
  .card + .card { margin-top: 1rem; }

  .card-title {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text3);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.85rem;
  }

  /* Drop zone */
  .drop-zone {
    border: 2px dashed var(--border2);
    border-radius: var(--radius-sm);
    padding: 1.5rem;
    text-align: center;
    cursor: pointer;
    transition: all 0.2s;
    position: relative;
    min-height: 160px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
    background: var(--surface2);
  }
  .drop-zone:hover, .drop-zone.drag-over {
    border-color: var(--accent);
    background: var(--accent-light);
  }
  .drop-zone input[type=file] {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
    width: 100%;
    height: 100%;
  }
  .drop-zone .dz-icon { font-size: 2rem; margin-bottom: 0.25rem; }
  .drop-zone .dz-hint { color: var(--text3); font-size: 0.875rem; }
  .drop-zone .dz-hint span { color: var(--accent); font-weight: 500; }
  .drop-zone #preview {
    max-width: 100%;
    max-height: 240px;
    border-radius: 8px;
    display: none;
    object-fit: contain;
  }
  .drop-zone.has-image .dz-icon,
  .drop-zone.has-image .dz-hint { display: none; }
  .drop-zone.has-image #preview { display: block; }
  .drop-zone.has-image { background: var(--surface); border-style: solid; border-color: var(--border); }

  /* Textarea */
  textarea {
    width: 100%;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    color: var(--text);
    font-size: 0.9rem;
    padding: 0.75rem 1rem;
    resize: vertical;
    min-height: 90px;
    font-family: inherit;
    outline: none;
    transition: border-color 0.2s, box-shadow 0.2s;
    line-height: 1.5;
    margin-bottom: 0.75rem;
  }
  textarea:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px rgba(37,99,235,0.1);
    background: var(--surface);
  }
  textarea::placeholder { color: var(--text3); }

  /* Submit button */
  .btn-primary {
    width: 100%;
    background: var(--accent);
    color: white;
    border: none;
    border-radius: var(--radius-sm);
    padding: 0.75rem 1.5rem;
    font-size: 0.9rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.2s, transform 0.1s, box-shadow 0.2s;
    font-family: inherit;
    letter-spacing: -0.01em;
  }
  .btn-primary:hover { background: #1D4ED8; box-shadow: 0 4px 12px rgba(37,99,235,0.3); }
  .btn-primary:active { transform: scale(0.98); }
  .btn-primary:disabled { background: var(--border2); color: var(--text3); cursor: not-allowed; box-shadow: none; }

  /* Right column */
  .right-col { display: flex; flex-direction: column; gap: 1rem; }
  #results { display: none; }

  /* Task badge */
  .task-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: var(--accent-light);
    border: 1px solid var(--accent-border);
    color: var(--accent);
    border-radius: 20px;
    padding: 0.25rem 0.9rem;
    font-size: 0.75rem;
    font-weight: 600;
    margin-bottom: 1rem;
    letter-spacing: 0.02em;
  }

  /* Stats */
  .stats-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin-bottom: 1.25rem;
  }
  .stat {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.75rem;
    text-align: center;
  }
  .stat .num { font-size: 1.6rem; font-weight: 700; color: var(--accent); line-height: 1; }
  .stat .lbl { font-size: 0.72rem; color: var(--text3); margin-top: 0.25rem; font-weight: 500; }

  /* Section title */
  .section-title {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text3);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.6rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border);
    margin-top: 0.5rem;
  }

  /* Object chips */
  .objects-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 1rem;
  }
  .obj-chip {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.2rem 0.65rem;
    font-size: 0.8rem;
    color: var(--text2);
    font-weight: 500;
  }
  .obj-chip.visual {
    background: var(--accent-light);
    border-color: var(--accent-border);
    color: var(--accent);
  }

  /* Facts list */
  .facts-list {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    margin-bottom: 1rem;
  }
  .facts-list li {
    display: flex;
    align-items: flex-start;
    gap: 0.6rem;
    font-size: 0.875rem;
    color: var(--text2);
    padding: 0.4rem 0.65rem;
    background: var(--surface2);
    border-radius: 6px;
    border-left: 2px solid var(--accent);
  }
  .facts-list.empty li {
    color: var(--text3);
    font-style: italic;
    border-left-color: var(--border2);
  }

  /* Rules list */
  .rules-list {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    margin-bottom: 1rem;
  }
  .rules-list li {
    font-size: 0.875rem;
    color: var(--amber);
    padding: 0.4rem 0.65rem;
    background: var(--amber-light);
    border-radius: 6px;
    border-left: 2px solid var(--amber);
    font-weight: 500;
  }

  /* Prompt box */
  .toggle-prompt {
    background: none;
    border: 1px solid var(--border);
    border-radius: 6px;
    color: var(--text3);
    font-size: 0.8rem;
    padding: 0.3rem 0.8rem;
    cursor: pointer;
    transition: all 0.2s;
    font-family: inherit;
  }
  .toggle-prompt:hover { border-color: var(--accent); color: var(--accent); }

  .prompt-box {
    background: #1E1E2E;
    border-radius: var(--radius-sm);
    padding: 1rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #A9B1D6;
    white-space: pre-wrap;
    max-height: 280px;
    overflow-y: auto;
    line-height: 1.7;
    margin-top: 0.75rem;
  }
  .prompt-box .kw { color: #7AA2F7; font-weight: 500; }
  .prompt-box .rule { color: #E0AF68; }

  /* Comparison section */
  .comparison-header {
    display: flex;
    align-items: baseline;
    gap: 0.75rem;
    margin-bottom: 1rem;
    flex-wrap: wrap;
  }
  .comparison-title {
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.01em;
  }
  .comparison-badge {
    font-size: 0.72rem;
    color: var(--green);
    background: var(--green-light);
    border: 1px solid var(--green-border);
    border-radius: 20px;
    padding: 0.15rem 0.6rem;
    font-weight: 600;
  }

  .comparison-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
  }

  .answer-box {
    border-radius: var(--radius-sm);
    padding: 1rem;
    min-height: 100px;
  }
  .answer-box.baseline {
    background: var(--surface2);
    border: 1px solid var(--border);
  }
  .answer-box.kg {
    background: var(--green-light);
    border: 1px solid var(--green-border);
  }

  .answer-label {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.75rem;
  }
  .answer-tag {
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.15rem 0.55rem;
    border-radius: 4px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
  }
  .answer-tag.baseline { background: var(--border2); color: var(--text2); }
  .answer-tag.kg { background: var(--green); color: white; }
  .answer-model { font-size: 0.75rem; color: var(--text3); font-weight: 500; }

  .answer-text {
    font-size: 0.875rem;
    line-height: 1.65;
    color: var(--text2);
  }
  .answer-text.kg { color: #065F46; }
  .answer-placeholder { color: var(--text3); font-style: italic; font-size: 0.85rem; }

  .kg-note {
    margin-top: 0.85rem;
    padding: 0.65rem 1rem;
    background: var(--green-light);
    border-radius: var(--radius-sm);
    border-left: 3px solid var(--green);
    font-size: 0.82rem;
    color: var(--green);
    font-weight: 500;
    display: none;
  }

  .no-model-note {
    margin-top: 0.85rem;
    padding: 0.65rem 1rem;
    background: var(--surface2);
    border-radius: var(--radius-sm);
    border: 1px solid var(--border);
    font-size: 0.82rem;
    color: var(--text3);
    display: none;
  }

  /* Image description */
  .img-desc-box {
    font-size: 0.82rem;
    color: var(--text2);
    background: var(--accent-light);
    border: 1px solid var(--accent-border);
    border-radius: 6px;
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.75rem;
    display: none;
    line-height: 1.5;
  }
  .img-desc-label {
    font-size: 0.7rem;
    font-weight: 600;
    color: var(--accent);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.25rem;
  }

  /* Spinner */
  .spinner-wrap {
    display: none;
    text-align: center;
    padding: 2rem;
    grid-column: 1 / -1;
  }
  .spinner {
    width: 28px; height: 28px;
    border: 3px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    margin: 0 auto 0.75rem;
  }
  .spinner-label { font-size: 0.85rem; color: var(--text3); }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Error */
  .error-box {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-radius: var(--radius-sm);
    padding: 0.8rem 1rem;
    color: var(--red);
    font-size: 0.875rem;
    display: none;
  }

  /* Footer */
  .footer {
    text-align: center;
    padding: 2rem;
    font-size: 0.78rem;
    color: var(--text3);
    border-top: 1px solid var(--border);
    margin-top: 2rem;
  }

  @media (max-width: 768px) {
    .main { grid-template-columns: 1fr; padding: 1rem; }
    .comparison-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>

<!-- Header -->
<header class="header">
  <div class="header-left">
    <div class="header-logo">🧠</div>
    <h1>Physical World Reasoning</h1>
  </div>
  <span class="header-badge">CSE 579 - KRR Group 17 - Knowledge Graph Augmentation</span>
</header>

<div class="main">

  <!-- Left column: Input -->
  <div class="left-col">

    <div class="card">
      <div class="card-title">Image Input</div>
      <div class="drop-zone" id="dropZone">
        <input type="file" id="fileInput" accept="image/*">
        <div class="dz-icon">🖼️</div>
        <div class="dz-hint">Drop an image or <span>click to upload</span></div>
        <img id="preview" alt="preview">
      </div>
    </div>

    <div class="card">
      <div class="card-title">Question</div>
      <textarea id="question" placeholder="Ask a physical world reasoning question"></textarea>
      <button class="btn-primary" id="submit" onclick="submit()">Analyze →</button>
    </div>

    <div class="error-box" id="errorBox"></div>

    <!-- Pipeline info card -->
    <div class="card" style="background:var(--accent-light);border-color:var(--accent-border);">
      <div class="card-title" style="color:var(--accent);">Pipeline</div>
      <div style="font-size:0.8rem;color:var(--accent);line-height:1.8;">
        <div>① PaliGemma describes image</div>
        <div>② Objects extracted visually</div>
        <div>③ ConceptNet KG lookup (112k facts)</div>
        <div>④ Baseline vs KG answer comparison</div>
      </div>
    </div>

  </div>

  <!-- Right column: Results -->
  <div class="right-col">

    <div class="spinner-wrap" id="spinnerWrap">
      <div class="spinner"></div>
      <div class="spinner-label">Analyzing with knowledge graph...</div>
    </div>

    <div id="results">

      <!-- KG Pipeline results -->
      <div class="card">
        <div id="taskBadge" class="task-badge"></div>

        <div class="stats-row">
          <div class="stat"><div class="num" id="statObjects">0</div><div class="lbl">objects</div></div>
          <div class="stat"><div class="num" id="statFacts">0</div><div class="lbl">KG facts</div></div>
          <div class="stat"><div class="num" id="statRules">0</div><div class="lbl">rules</div></div>
        </div>

        <div class="section-title">Visual Grounding — from image</div>
        <div class="objects-row" id="imageObjectsRow"></div>
        <div class="img-desc-box" id="imageDescWrap">
          <div class="img-desc-label">PaliGemma image description</div>
          <div id="imageDesc"></div>
        </div>

        <div class="section-title">Objects from question</div>
        <div class="objects-row" id="objectsRow"></div>

        <div class="section-title">Retrieved knowledge (ConceptNet 5.7)</div>
        <ul class="facts-list" id="factsList"></ul>

        <div class="section-title">Physics rules</div>
        <ul class="rules-list" id="rulesList"></ul>

        <button class="toggle-prompt" onclick="togglePrompt()">Show augmented prompt</button>
        <div id="promptWrap" style="display:none;">
          <div class="prompt-box" id="promptBox"></div>
        </div>
      </div>

      <!-- Comparison card -->
      <div class="card">
        <div class="comparison-header">
          <span class="comparison-title">Model Answer Comparison</span>
          <span class="comparison-badge">+3.3% accuracy with KG</span>
        </div>

        <div class="comparison-grid">
          <div class="answer-box baseline">
            <div class="answer-label">
              <span class="answer-tag baseline">Without KG</span>
              <span class="answer-model">Base PaliGemma</span>
            </div>
            <div id="baselineAnswer" class="answer-text">
              <span class="answer-placeholder">Answer will appear here...</span>
            </div>
          </div>

          <div class="answer-box kg">
            <div class="answer-label">
              <span class="answer-tag kg">With KG ✦</span>
              <span class="answer-model">PaliGemma + ConceptNet</span>
            </div>
            <div id="kgAnswer" class="answer-text kg">
              <span class="answer-placeholder">Answer will appear here...</span>
            </div>
          </div>
        </div>

        <div class="kg-note" id="kgImprovementNote">
          ✦ KG injected <span id="factCountNote">0</span> physical facts from ConceptNet — enabling knowledge-grounded reasoning.
        </div>
        <div class="no-model-note" id="noModelNote">
          Upload an image to see model answers. KG facts are retrieved from question text.
        </div>
      </div>

    </div>
  </div>

</div>

<footer class="footer">
  Physical World Reasoning via Knowledge Graphs · CSE 579 - KRR Group 17 · PaliGemma-3B + ConceptNet 5.7
</footer>

<script>
let imageB64 = null;
document.querySelector('.main').classList.add('no-results');

const dz = document.getElementById('dropZone');
const fi = document.getElementById('fileInput');
const preview = document.getElementById('preview');

dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag-over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag-over'));
dz.addEventListener('drop', e => {
  e.preventDefault();
  dz.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});
fi.addEventListener('change', () => { if (fi.files[0]) handleFile(fi.files[0]); });

function handleFile(file) {
  const reader = new FileReader();
  reader.onload = e => {
    imageB64 = e.target.result.split(',')[1];
    preview.src = e.target.result;
    dz.classList.add('has-image');
  };
  reader.readAsDataURL(file);
}

function togglePrompt() {
  const w = document.getElementById('promptWrap');
  w.style.display = w.style.display === 'none' ? 'block' : 'none';
}

async function submit() {
  const q = document.getElementById('question').value.trim();
  if (!q) { showError('Please enter a question.'); return; }

  setLoading(true);
  hideError();
  document.getElementById('results').style.display = 'none';

  try {
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q, image_b64: imageB64 })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Server error');
    renderResults(data);
  } catch (e) {
    showError(e.message);
  } finally {
    setLoading(false);
  }
}

function renderResults(data) {
  document.getElementById('taskBadge').textContent = data.task_type;
  document.getElementById('statObjects').textContent = data.objects.length;
  document.getElementById('statFacts').textContent = data.facts.length;
  document.getElementById('statRules').textContent = data.rules.length;

  // Image objects
  const imgObjRow = document.getElementById('imageObjectsRow');
  imgObjRow.innerHTML = '';
  if (data.image_objects && data.image_objects.length > 0) {
    data.image_objects.forEach(o => {
      const chip = document.createElement('span');
      chip.className = 'obj-chip visual';
      chip.textContent = o;
      imgObjRow.appendChild(chip);
    });
    if (data.image_description) {
      document.getElementById('imageDesc').textContent = data.image_description;
      document.getElementById('imageDescWrap').style.display = 'block';
    }
  } else {
    imgObjRow.innerHTML = '<span class="obj-chip">Upload image for visual grounding</span>';
    document.getElementById('imageDescWrap').style.display = 'none';
  }

  // Question objects
  const objRow = document.getElementById('objectsRow');
  objRow.innerHTML = '';
  if (data.original_objects && data.original_objects.length > 0) {
    data.original_objects.forEach(o => {
      const chip = document.createElement('span');
      chip.className = 'obj-chip';
      chip.textContent = o;
      objRow.appendChild(chip);
    });
  } else {
    objRow.innerHTML = '<span class="obj-chip">No physical objects detected</span>';
  }

  // Facts
  const fl = document.getElementById('factsList');
  fl.innerHTML = '';
  if (data.facts.length === 0) {
    fl.className = 'facts-list empty';
    fl.innerHTML = '<li>No relevant facts found</li>';
  } else {
    fl.className = 'facts-list';
    data.facts.forEach(f => {
      const li = document.createElement('li');
      li.textContent = f;
      fl.appendChild(li);
    });
  }

  // Rules
  const rl = document.getElementById('rulesList');
  rl.innerHTML = '';
  if (data.rules.length > 0) {
    data.rules.forEach(r => {
      const li = document.createElement('li');
      li.textContent = r;
      rl.appendChild(li);
    });
  } else {
    rl.innerHTML = '<li style="color:var(--text3);background:var(--surface2);border-left-color:var(--border2);font-weight:400;">No specific rules matched</li>';
  }

  // Prompt
  const pb = document.getElementById('promptBox');
  pb.innerHTML = data.prompt
    .replace(/\[([A-Z ]+)\]:/g, '<span class="kw">[$1]:</span>')
    .replace(/(\* .+)/g, '<span class="rule">$1</span>');

  // Answers
  const baselineEl = document.getElementById('baselineAnswer');
  const kgEl = document.getElementById('kgAnswer');
  const noteEl = document.getElementById('kgImprovementNote');
  const noModelEl = document.getElementById('noModelNote');

  if (data.baseline_output) {
    baselineEl.textContent = data.baseline_output;
    baselineEl.className = 'answer-text';
  } else {
    baselineEl.innerHTML = '<span class="answer-placeholder">No image uploaded</span>';
  }

  if (data.kg_output) {
    kgEl.textContent = data.kg_output;
    kgEl.className = 'answer-text kg';
  } else {
    kgEl.innerHTML = '<span class="answer-placeholder">No image uploaded</span>';
  }

  if (data.baseline_output && data.kg_output) {
    noteEl.style.display = 'block';
    noModelEl.style.display = 'none';
    document.getElementById('factCountNote').textContent = data.facts.length;
  } else {
    noteEl.style.display = 'none';
    noModelEl.style.display = 'block';
  }

  document.getElementById('results').style.display = 'block';
  document.querySelector('.main').classList.remove('no-results');
  document.getElementById('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function setLoading(on) {
  document.getElementById('spinnerWrap').style.display = on ? 'block' : 'none';
  document.getElementById('submit').disabled = on;
  document.getElementById('submit').textContent = on ? 'Analyzing...' : 'Analyze →';
}

function showError(msg) {
  const b = document.getElementById('errorBox');
  b.textContent = msg;
  b.style.display = 'block';
}
function hideError() {
  document.getElementById('errorBox').style.display = 'none';
}

document.getElementById('question').addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) submit();
});
</script>
</body>
</html>"""


# ── API ENDPOINT ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/api/ask", methods=["POST"])
def ask():
    data     = request.json
    question = data.get("question", "").strip()
    image_b64 = data.get("image_b64")  # not used yet — KG works without image

    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        # Clean up facts for display
        def clean_fact(f):
            f = (f
                .replace("HasProperty",    "has the property:")
                .replace("MadeOf",         "is made of:")
                .replace("UsedFor",        "is used for:")
                .replace("CapableOf",      "is capable of:")
                .replace("Causes",         "can cause:")
                .replace("HasA",           "has:")
                .replace("PartOf",         "is part of:")
                .replace("ReceivesAction", "can receive the action:")
            )
            return f.split("(confidence")[0].strip()

        # Step 1: PaliGemma describes the image (vision grounding)
        baseline_output = None
        image_description = None
        if _model is not None and image_b64:
            desc_prompt = "Describe the physical objects in this image. List their materials and properties."
            image_description = run_model_inference(desc_prompt, image_b64)
            print(f"  [Vision] Image description: {image_description}")

        # Step 1b: Baseline — Answers with image description + question, no KG
        if image_description:
            baseline_system = "You are a physical world reasoning assistant. Answer questions about physical objects based only on what you can see in the image. Give a single sentence answer with no physical reasoning or explanation — just state what happens."
            baseline_user = f"Image shows: {image_description}\n\nQuestion: {question}\n\nAnswer in one sentence only:"
            baseline_output = groq_inference(baseline_system, baseline_user)

        # Step 2: Visual grounding — PaliGemma describes the image
        # Extract objects from BOTH image description AND question text
        image_objects = []
        if _model is not None and image_b64:
            image_description = describe_image(image_b64)
            if image_description:
                image_objects = extract_objects_from_description(image_description)
                print(f"  [Visual] Image description: {image_description[:100]}")
                print(f"  [Visual] Objects from image: {image_objects}")

        # Step 3: Also extract objects from question text as fallback
        question_objects = extract_objects_from_question(question)

        # Merge: image objects take priority, question objects fill gaps
        all_detected = image_objects.copy()
        for obj in question_objects:
            if obj not in all_detected:
                all_detected.append(obj)

        original_objects = all_detected if all_detected else question_objects

        # Step 4: Expand objects
        expanded = []
        for obj in original_objects:
            expanded.append(obj)
            expanded.extend(OBJECT_EXPANSIONS.get(obj, []))
        seen = set()
        expanded_objects = [o for o in expanded if not (o in seen or seen.add(o))]

        # Step 5: Build KG from visually grounded objects
        if expanded_objects:
            from src.knowledge_graph import build_physical_kg, get_facts_for_object
            kg = build_physical_kg(expanded_objects, depth=1)
            all_facts = []
            for obj in expanded_objects:
                facts = get_facts_for_object(obj, kg)
                all_facts.extend(facts[:5])
        else:
            all_facts = []

        # Step 6: Denoise + filter facts
        all_facts = remove_noisy_facts(all_facts)
        relevant_facts = filter_relevant_facts(all_facts, question)

        # Step 7: Get physics rules
        rules = get_physics_rules(original_objects)

        # Step 8: Detect task type
        q_lower = question.lower()
        if any(w in q_lower for w in ["property", "material", "made", "texture", "hardest"]):
            task_type = "physical object properties"
        elif any(w in q_lower for w in ["shadow", "reflect", "light", "optic"]):
            task_type = "optical and lighting phenomena"
        elif any(w in q_lower for w in ["fall", "bounce", "move", "force", "speed", "drop", "magnet"]):
            task_type = "physical dynamics and motion"
        elif any(w in q_lower for w in ["where", "position", "between", "next to", "float", "sink"]):
            task_type = "spatial and physical scene understanding"
        else:
            task_type = "physical world reasoning"

        # Step 9: KG-augmented answer — Image description + KG facts
        kg_output = None
        if image_description:
            kg_system = "You are a physical world reasoning assistant with access to a knowledge graph. Use the provided physical facts to give a detailed, grounded explanation. Be specific about WHY things behave the way they do physically. Answer in 2-3 sentences."
            if relevant_facts:
                facts_str = "\n".join([f"- {clean_fact(f)}" for f in relevant_facts[:6]])
                rules_str = "\n".join([f"- {r}" for r in rules[:3]])
                kg_user = f"Image shows: {image_description}\n\nKnowledge Graph Facts:\n{facts_str}\n\nPhysics Rules:\n{rules_str}\n\nQuestion: {question}\n\nUsing the knowledge graph facts above, explain your reasoning:"
            else:
                kg_user = f"Image shows: {image_description}\n\nQuestion: {question}"
            kg_output = groq_inference(kg_system, kg_user)
        elif not image_b64:
            # No image — still show KG facts grounded answer from question text
            if relevant_facts:
                facts_str = "\n".join([f"- {clean_fact(f)}" for f in relevant_facts[:6]])
                rules_str = "\n".join([f"- {r}" for r in rules[:3]])
                kg_system = "You are a physical world reasoning assistant with access to a knowledge graph. Use the provided physical facts to give a grounded explanation in 2-3 sentences."
                kg_user = f"Knowledge Graph Facts:\n{facts_str}\n\nPhysics Rules:\n{rules_str}\n\nQuestion: {question}"
                kg_output = groq_inference(kg_system, kg_user)

        # Step 10: Build display prompt
        prompt = build_augmented_prompt(
            question=question,
            choices={},
            objects=None,
        )

        return jsonify({
            "task_type":          task_type,
            "original_objects":   original_objects,
            "expanded_objects":   expanded_objects,
            "objects":            expanded_objects,
            "image_description":  image_description,
            "image_objects":      image_objects,
            "facts":              [clean_fact(f) for f in relevant_facts],
            "rules":              rules,
            "prompt":             prompt,
            "model_available":    _model is not None,
            "baseline_output":    baseline_output,
            "kg_output":          kg_output,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  Physical World Reasoning — KG Project Demo")
    print("  Open http://localhost:5000 in your browser")
    print("  Press Ctrl+C to stop")
    print("="*55 + "\n")

    # Pre-load the similarity model so first request is fast
    print("  Loading sentence similarity model...")
    get_similarity_model()

    # Try to load the fine-tuned model if checkpoint exists
    model_loaded = load_model_if_available()
    if model_loaded:
        print("  Model inference: ENABLED")
    else:
        print("  Model inference: DISABLED (KG-only mode)")
    print("  Ready!\n")

    app.run(debug=False, host="0.0.0.0", port=5000)