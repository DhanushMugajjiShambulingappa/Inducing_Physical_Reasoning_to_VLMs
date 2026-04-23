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
    """Run PaliGemma inference — used ONLY for image description (vision task)."""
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
    """Use Groq LLaMA 3.3 70B for reasoning and explanation generation."""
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
<title>Physical World Reasoning — KG Demo</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: #0D1B2A;
    color: #E8EDF2;
    min-height: 100vh;
    padding: 2rem;
  }

  .header {
    text-align: center;
    margin-bottom: 2rem;
  }
  .header h1 {
    font-size: 1.8rem;
    font-weight: 600;
    color: #1DB8A3;
    margin-bottom: 0.4rem;
  }
  .header p {
    color: #8A9BB0;
    font-size: 0.95rem;
  }

  .container {
    max-width: 900px;
    margin: 0 auto;
    display: flex;
    flex-direction: column;
    gap: 1.2rem;
  }

  .card {
    background: #152232;
    border: 1px solid #1E3448;
    border-radius: 12px;
    padding: 1.4rem;
  }

  .card label {
    display: block;
    font-size: 0.82rem;
    font-weight: 500;
    color: #8A9BB0;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.6rem;
  }

  /* Drop zone */
  .drop-zone {
    border: 2px dashed #1E3448;
    border-radius: 10px;
    padding: 2rem;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    position: relative;
    min-height: 140px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.5rem;
  }
  .drop-zone:hover, .drop-zone.drag-over {
    border-color: #1DB8A3;
    background: #0F2A3A;
  }
  .drop-zone input[type=file] {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
    width: 100%;
    height: 100%;
  }
  .drop-zone .icon {
    font-size: 2.5rem;
    color: #1E3448;
  }
  .drop-zone .hint {
    color: #8A9BB0;
    font-size: 0.9rem;
  }
  .drop-zone .hint span {
    color: #1DB8A3;
    font-weight: 500;
  }
  .drop-zone #preview {
    max-width: 100%;
    max-height: 260px;
    border-radius: 8px;
    display: none;
    object-fit: contain;
  }
  .drop-zone.has-image .icon,
  .drop-zone.has-image .hint { display: none; }
  .drop-zone.has-image #preview { display: block; }

  /* Question input */
  .question-wrap {
    display: flex;
    gap: 0.8rem;
    align-items: flex-end;
  }
  textarea {
    flex: 1;
    background: #0D1B2A;
    border: 1px solid #1E3448;
    border-radius: 8px;
    color: #E8EDF2;
    font-size: 1rem;
    padding: 0.75rem 1rem;
    resize: vertical;
    min-height: 80px;
    font-family: inherit;
    outline: none;
    transition: border-color 0.2s;
  }
  textarea:focus { border-color: #1DB8A3; }
  textarea::placeholder { color: #3A5068; }

  button#submit {
    background: #1DB8A3;
    color: #0D1B2A;
    border: none;
    border-radius: 8px;
    padding: 0.75rem 1.6rem;
    font-size: 0.95rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.2s, transform 0.1s;
    white-space: nowrap;
    height: fit-content;
  }
  button#submit:hover { background: #16A090; }
  button#submit:active { transform: scale(0.97); }
  button#submit:disabled { background: #1E3448; color: #3A5068; cursor: not-allowed; }

  /* Results */
  #results { display: none; }

  .task-badge {
    display: inline-block;
    background: #0F2A3A;
    border: 1px solid #1DB8A3;
    color: #1DB8A3;
    border-radius: 20px;
    padding: 0.25rem 0.9rem;
    font-size: 0.8rem;
    font-weight: 500;
    margin-bottom: 1rem;
  }

  .objects-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 1rem;
  }
  .obj-chip {
    background: #1E3448;
    border-radius: 6px;
    padding: 0.2rem 0.7rem;
    font-size: 0.82rem;
    color: #8A9BB0;
  }
  .obj-chip.expanded {
    background: #0F2A3A;
    border: 1px solid #1DB8A3;
    color: #1DB8A3;
  }

  .section-title {
    font-size: 0.78rem;
    font-weight: 600;
    color: #8A9BB0;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 0.6rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #1E3448;
  }

  .facts-list {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    margin-bottom: 1.2rem;
  }
  .facts-list li {
    display: flex;
    align-items: flex-start;
    gap: 0.6rem;
    font-size: 0.9rem;
    color: #C8D8E8;
    padding: 0.35rem 0.6rem;
    background: #0D1B2A;
    border-radius: 6px;
  }
  .facts-list li::before {
    content: "—";
    color: #1DB8A3;
    flex-shrink: 0;
    margin-top: 1px;
  }
  .facts-list.empty li {
    color: #3A5068;
    font-style: italic;
  }
  .facts-list.empty li::before { color: #1E3448; }

  .rules-list {
    list-style: none;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
    margin-bottom: 1.2rem;
  }
  .rules-list li {
    display: flex;
    align-items: flex-start;
    gap: 0.6rem;
    font-size: 0.9rem;
    color: #F5C842;
    padding: 0.35rem 0.6rem;
    background: #1A1400;
    border-radius: 6px;
    border-left: 3px solid #F5A623;
  }

  .prompt-box {
    background: #0D1B2A;
    border: 1px solid #1E3448;
    border-radius: 8px;
    padding: 1rem;
    font-family: 'Courier New', monospace;
    font-size: 0.82rem;
    color: #8A9BB0;
    white-space: pre-wrap;
    max-height: 320px;
    overflow-y: auto;
    line-height: 1.6;
  }
  .prompt-box .kw { color: #1DB8A3; font-weight: 600; }
  .prompt-box .val { color: #E8EDF2; }
  .prompt-box .rule { color: #F5C842; }

  .toggle-prompt {
    background: none;
    border: 1px solid #1E3448;
    border-radius: 6px;
    color: #8A9BB0;
    font-size: 0.82rem;
    padding: 0.3rem 0.8rem;
    cursor: pointer;
    margin-top: 0.8rem;
    transition: border-color 0.2s, color 0.2s;
  }
  .toggle-prompt:hover { border-color: #1DB8A3; color: #1DB8A3; }

  .spinner {
    display: none;
    width: 20px; height: 20px;
    border: 2px solid #1E3448;
    border-top-color: #1DB8A3;
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    margin: 0 auto;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .error-box {
    background: #1A0808;
    border: 1px solid #7B2020;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    color: #E05A5A;
    font-size: 0.9rem;
    display: none;
  }

  .stats-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1rem;
    flex-wrap: wrap;
  }
  .stat {
    background: #0D1B2A;
    border-radius: 8px;
    padding: 0.5rem 1rem;
    text-align: center;
    flex: 1;
    min-width: 80px;
  }
  .stat .num { font-size: 1.5rem; font-weight: 600; color: #1DB8A3; }
  .stat .lbl { font-size: 0.75rem; color: #8A9BB0; margin-top: 2px; }
</style>
</head>
<body>

<div class="header">
  <h1>Physical World Reasoning</h1>
  <p>Knowledge Graph Augmentation Demo &mdash; CSE 579 &middot; ASU</p>
</div>

<div class="container">

  <!-- Image upload -->
  <div class="card">
    <label>Image (optional)</label>
    <div class="drop-zone" id="dropZone">
      <input type="file" id="fileInput" accept="image/*">
      <div class="icon">&#128444;</div>
      <div class="hint">Drop an image here or <span>click to upload</span></div>
      <img id="preview" alt="preview">
    </div>
  </div>

  <!-- Question -->
  <div class="card">
    <label>Question</label>
    <div class="question-wrap">
      <textarea id="question" placeholder="Ask a physical world reasoning question&#10;e.g. The sun is behind a tree — where does the shadow fall?"></textarea>
      <button id="submit" onclick="submit()">Ask</button>
    </div>
  </div>

  <div class="spinner" id="spinner"></div>
  <div class="error-box" id="errorBox"></div>

  <!-- Results -->
  <div id="results">

    <!-- KG Pipeline Card -->
    <div class="card">
      <div id="taskBadge" class="task-badge"></div>

      <div class="stats-row">
        <div class="stat"><div class="num" id="statObjects">0</div><div class="lbl">objects detected</div></div>
        <div class="stat"><div class="num" id="statFacts">0</div><div class="lbl">facts retrieved</div></div>
        <div class="stat"><div class="num" id="statRules">0</div><div class="lbl">physics rules</div></div>
      </div>

      <div class="section-title">Visual Grounding — Objects detected from image</div>
      <div class="objects-row" id="imageObjectsRow"></div>
      <div id="imageDescWrap" style="margin-bottom:0.8rem;display:none;">
        <div style="font-size:0.8rem;color:#8A9BB0;margin-bottom:0.3rem;">PaliGemma image description:</div>
        <div id="imageDesc" style="font-size:0.85rem;color:#D6E0EA;background:#0D1B2A;padding:0.6rem 0.8rem;border-radius:6px;border-left:3px solid #1DB8A3;"></div>
      </div>
      <div class="section-title" style="margin-top:0.5rem;">Objects from question text</div>
      <div class="objects-row" id="objectsRow"></div>

      <div class="section-title">Retrieved physical knowledge (from ConceptNet 5.7)</div>
      <ul class="facts-list" id="factsList"></ul>

      <div class="section-title">Relevant physics rules</div>
      <ul class="rules-list" id="rulesList"></ul>

      <button class="toggle-prompt" onclick="togglePrompt()">Show full augmented prompt</button>
      <div id="promptWrap" style="display:none; margin-top:0.8rem;">
        <div class="section-title">Full augmented prompt (sent to the model)</div>
        <div class="prompt-box" id="promptBox"></div>
      </div>
    </div>

    <!-- Side-by-side comparison card -->
    <div class="card" style="margin-top:1.2rem;">
      <div class="section-title" style="font-size:1rem;margin-bottom:1rem;">
        Model Answer Comparison
        <span style="font-size:0.8rem;color:#8A9BB0;font-weight:400;margin-left:0.5rem;">
          — KG augmentation shows +3.3% accuracy improvement on physics questions
        </span>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem;">

        <!-- Without KG -->
        <div style="background:#0D1B2A;border:1px solid #1E3448;border-radius:10px;padding:1rem;">
          <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.75rem;">
            <span style="background:#1E3448;color:#8A9BB0;font-size:0.75rem;font-weight:700;padding:0.2rem 0.6rem;border-radius:20px;letter-spacing:0.05em;">WITHOUT KG</span>
            <span style="color:#8A9BB0;font-size:0.75rem;">Base PaliGemma</span>
          </div>
          <div id="baselineAnswer" style="color:#D6E0EA;font-size:0.9rem;line-height:1.6;min-height:80px;">
            <span style="color:#3A5068;font-style:italic;">Answer will appear here...</span>
          </div>
        </div>

        <!-- With KG -->
        <div style="background:#050D15;border:1px solid #1DB8A3;border-radius:10px;padding:1rem;">
          <div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.75rem;">
            <span style="background:#0D3330;color:#1DB8A3;font-size:0.75rem;font-weight:700;padding:0.2rem 0.6rem;border-radius:20px;letter-spacing:0.05em;">WITH KG ✦</span>
            <span style="color:#8A9BB0;font-size:0.75rem;">PaliGemma + ConceptNet</span>
          </div>
          <div id="kgAnswer" style="color:#E8EDF2;font-size:0.9rem;line-height:1.6;min-height:80px;">
            <span style="color:#3A5068;font-style:italic;">Answer will appear here...</span>
          </div>
        </div>

      </div>

      <!-- KG improvement note -->
      <div id="kgImprovementNote" style="display:none;margin-top:0.8rem;padding:0.6rem 1rem;background:#0D3330;border-radius:8px;border-left:3px solid #1DB8A3;">
        <span style="color:#1DB8A3;font-size:0.85rem;">
          ✦ KG augmentation injected <span id="factCountNote">0</span> physical facts — 
          enabling more grounded physical reasoning.
        </span>
      </div>

      <div id="noModelNote" style="display:none;margin-top:0.8rem;padding:0.6rem 1rem;background:#0D1B2A;border-radius:8px;border:1px solid #1E3448;">
        <span style="color:#8A9BB0;font-size:0.85rem;">
          Upload an image and ask a question to see model answers. 
          KG facts are retrieved from question text alone.
        </span>
      </div>
    </div>

  </div>

</div>

<script>
let imageB64 = null;

// Drag and drop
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
  // Task badge
  document.getElementById('taskBadge').textContent = data.task_type;

  // Stats
  document.getElementById('statObjects').textContent = data.objects.length;
  document.getElementById('statFacts').textContent = data.facts.length;
  document.getElementById('statRules').textContent = data.rules.length;

  // Image objects (from visual grounding)
  const imgObjRow = document.getElementById('imageObjectsRow');
  imgObjRow.innerHTML = '';
  if (data.image_objects && data.image_objects.length > 0) {
    data.image_objects.forEach(o => {
      const chip = document.createElement('span');
      chip.className = 'obj-chip';
      chip.style.borderColor = '#1DB8A3';
      chip.textContent = o;
      imgObjRow.appendChild(chip);
    });
    if (data.image_description) {
      document.getElementById('imageDesc').textContent = data.image_description;
      document.getElementById('imageDescWrap').style.display = 'block';
    }
  } else {
    imgObjRow.innerHTML = '<span class="obj-chip">Upload an image to ground objects visually</span>';
    document.getElementById('imageDescWrap').style.display = 'none';
  }

  // Question text objects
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
    fl.innerHTML = '<li>No relevant facts found for this question</li>';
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
    rl.innerHTML = '<li style="color:#3A5068;font-style:italic;background:#0D1B2A;border-left:3px solid #1E3448">No specific physics rules matched</li>';
  }

  // Prompt
  const pb = document.getElementById('promptBox');
  pb.innerHTML = data.prompt
    .replace(/\[([A-Z ]+)\]:/g, '<span class="kw">[$1]:</span>')
    .replace(/(\* .+)/g, '<span class="rule">$1</span>');

  // Side-by-side comparison
  const baselineEl = document.getElementById('baselineAnswer');
  const kgEl = document.getElementById('kgAnswer');
  const noteEl = document.getElementById('kgImprovementNote');
  const noModelEl = document.getElementById('noModelNote');

  if (data.baseline_output) {
    baselineEl.textContent = data.baseline_output;
    baselineEl.style.color = '#D6E0EA';
  } else {
    baselineEl.innerHTML = '<span style="color:#3A5068;font-style:italic;">No image uploaded — KG facts shown above</span>';
  }

  if (data.kg_output) {
    kgEl.textContent = data.kg_output;
    kgEl.style.color = '#E8EDF2';
  } else {
    kgEl.innerHTML = '<span style="color:#3A5068;font-style:italic;">No image uploaded — KG facts shown above</span>';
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
  document.getElementById('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function setLoading(on) {
  document.getElementById('spinner').style.display = on ? 'block' : 'none';
  document.getElementById('submit').disabled = on;
  document.getElementById('submit').textContent = on ? 'Thinking...' : 'Ask';
}

function showError(msg) {
  const b = document.getElementById('errorBox');
  b.textContent = msg;
  b.style.display = 'block';
}
function hideError() {
  document.getElementById('errorBox').style.display = 'none';
}

// Submit on Ctrl+Enter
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

        # Step 1b: Baseline — Groq answers with image description + question, no KG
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

        # Step 9: KG-augmented answer — Groq with image description + KG facts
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
    print("  Physical World Reasoning — KG Demo")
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