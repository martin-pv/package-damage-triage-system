You are an expert software engineer. Build a working prototype of an agentic system that triages package images into damage classes and provides short recommendations. Use the following design and requirements. Produce Python code and a minimal Streamlit UI. Favor clear structure and comments.

## Goal

- Input: a single image of a shipping package.
- Output: JSON with {classification, confidence, rationale, recommendation} plus audit metadata.
- Classes: no_damage, minor_damage, severe_damage, uncertain.
- Recommendation: ship_as_is, repackage_and_ship, hold_for_review, scrap.

## Architecture to implement

1) CV precheck (OpenCV heuristics) → cv_score in [0,1].
2) Primary analysis with Vision LLM (Claude Vision).
3) Low-confidence gate: if Vision LLM confidence < 0.90, run a specialized damage model.
   - Preferred fallback: Hugging Face ViT multi-task damage model `narinzar/damage-classifier-multi-task`.
     Map its severity output to our classes. If unavailable, allow an alternate stub that calls Roboflow’s “Parcel Box Damage Classification” or “Parcel Damage Detection” API.
4) Policy reconciliation:
   - Start with LLM result.
   - Adjust using cv_score (e.g., high edges/variance may indicate damage; very low may indicate clean).
   - If fallback ran, use it as a second opinion to upgrade/downgrade or move to hold_for_review when disagreement is high.
5) Emit strict JSON and display in a small Streamlit app (image preview, result JSON, a Q&A input like “Can this package be shipped?” that interprets the JSON).

## JSON schema (implement exactly)

{
  "image_id": "string",
  "classification": "no_damage|minor_damage|severe_damage|uncertain",
  "confidence": 0.0,
  "rationale": "string <= 60 words",
  "recommendation": "ship_as_is|repackage_and_ship|hold_for_review|scrap",
  "fallback_model_used": false,
  "model_signals": ["cv:0.42", "llm:no_damage 0.83", "vit:minor_damage 0.78"],
  "timestamps": {
    "received": "ISO-8601",
    "analyzed": "ISO-8601"
  }
}

## Concrete references to follow

- Fallback model: Hugging Face `narinzar/damage-classifier-multi-task` (ViT-based multi-task damage severity). Use Transformers image-classification pipeline or a small model wrapper. Map its severity to our classes. https://huggingface.co/narinzar/damage-classifier-multi-task
- Optional alt fallback: Roboflow Universe pre-trained “Parcel Box Damage Classification” or “Parcel Damage Detection”. https://universe.roboflow.com/project-hffml/parcel-box-damage-classification and https://universe.roboflow.com/university-of-moratuwa-ztkqd/parcel-damage-detection
- Industry context to mirror: Amazon “Project P.I.” imaging tunnels and defect detection before shipping, routing low-confidence or suspected defects to review. https://www.aboutamazon.com/news/innovation-at-amazon/amazon-ai-sustainability-carbon-footprint-product-defects and https://www.amazon.science/news-and-features/how-project-p-i-helps-amazon-remove-imperfect-products

## Files and structure to generate

- agent/schema.py   # pydantic models for TriageResult with the schema above
- agent/cv_precheck.py  # OpenCV heuristics returning cv_score
- agent/vision_llm.py   # Claude Vision call that returns triage_llm (classification, confidence, rationale, recommendation). Return strict JSON.
- agent/fallback_vit.py # wrapper for the HF ViT damage severity model (or Roboflow) that returns severity + confidence mapped to our classes
- agent/policy.py       # reconcile() and reconcile_with_fallback() per rules above
- agent/router.py       # triage_image() and answer_question() that apply the flow
- app.py                # Streamlit UI with: image picker, Run Triage button, JSON display; a text field “Can this package be shipped?” that uses the JSON to answer; batch mode reading all images from data/images
- requirements: use Poetry (you can assume pydantic, opencv-python, numpy, Pillow, streamlit, anthropic installed)

## Details

- Confidence is a float in 0..1. For LLM, use your own scoring heuristic if the API does not return a score; you may derive it from logprobs or return a calibrated fixed value when not available, but still drive the < 0.90 gate.
- Keep rationale short and image-grounded.
- If any stage is uncertain, classify “uncertain” and recommend “hold_for_review”.
- Add small unitable mapping function to convert fallback severity labels to our classes.
- Provide helpful comments and docstrings.

## Bonus (nice to have)

- Batch CSV export of results with columns: image_id, class, confidence, fallback_used, recommendation.
- Simple retry wrapper if LLM output is not strict JSON.

Please generate the code with clear modules and instructions to run (e.g., `poetry run streamlit run app.py`). Keep explanations inside comments and docstrings rather than prose.

You are an expert software engineer. Build a working prototype of an agentic system that triages package images into damage classes and provides short recommendations. Use the following design and requirements. Produce Python code and a minimal Streamlit UI. Favor clear structure and comments.

## Goal

- Input: a single image of a shipping package.
- Output: JSON with {classification, confidence, rationale, recommendation} plus audit metadata.
- Classes: no_damage, minor_damage, severe_damage, uncertain.
- Recommendation: ship_as_is, repackage_and_ship, hold_for_review, scrap.

## Architecture to implement

1) CV precheck (OpenCV heuristics) → cv_score in [0,1].
2) Primary analysis with Vision LLM (Claude Vision).
3) Low-confidence gate: if Vision LLM confidence < 0.90, run a specialized damage model.
   - Preferred fallback: Hugging Face ViT multi-task damage model `narinzar/damage-classifier-multi-task`.
     Map its severity output to our classes. If unavailable, allow an alternate stub that calls Roboflow’s “Parcel Box Damage Classification” or “Parcel Damage Detection” API.
4) Policy reconciliation:
   - Start with LLM result.
   - Adjust using cv_score (e.g., high edges/variance may indicate damage; very low may indicate clean).
   - If fallback ran, use it as a second opinion to upgrade/downgrade or move to hold_for_review when disagreement is high.
5) Emit strict JSON and display in a small Streamlit app (image preview, result JSON, a Q&A input like “Can this package be shipped?” that interprets the JSON).

## JSON schema (implement exactly)

{
  "image_id": "string",
  "classification": "no_damage|minor_damage|severe_damage|uncertain",
  "confidence": 0.0,
  "rationale": "string <= 60 words",
  "recommendation": "ship_as_is|repackage_and_ship|hold_for_review|scrap",
  "fallback_model_used": false,
  "model_signals": ["cv:0.42", "llm:no_damage 0.83", "vit:minor_damage 0.78"],
  "timestamps": {
    "received": "ISO-8601",
    "analyzed": "ISO-8601"
  }
}

## Concrete references to follow

- Fallback model: Hugging Face `narinzar/damage-classifier-multi-task` (ViT-based multi-task damage severity). Use Transformers image-classification pipeline or a small model wrapper. Map its severity to our classes. https://huggingface.co/narinzar/damage-classifier-multi-task
- Optional alt fallback: Roboflow Universe pre-trained “Parcel Box Damage Classification” or “Parcel Damage Detection”. https://universe.roboflow.com/project-hffml/parcel-box-damage-classification and https://universe.roboflow.com/university-of-moratuwa-ztkqd/parcel-damage-detection
- Industry context to mirror: Amazon “Project P.I.” imaging tunnels and defect detection before shipping, routing low-confidence or suspected defects to review. https://www.aboutamazon.com/news/innovation-at-amazon/amazon-ai-sustainability-carbon-footprint-product-defects and https://www.amazon.science/news-and-features/how-project-p-i-helps-amazon-remove-imperfect-products

## Files and structure to generate

- agent/schema.py   # pydantic models for TriageResult with the schema above
- agent/cv_precheck.py  # OpenCV heuristics returning cv_score
- agent/vision_llm.py   # Claude Vision call that returns triage_llm (classification, confidence, rationale, recommendation). Return strict JSON.
- agent/fallback_vit.py # wrapper for the HF ViT damage severity model (or Roboflow) that returns severity + confidence mapped to our classes
- agent/policy.py       # reconcile() and reconcile_with_fallback() per rules above
- agent/router.py       # triage_image() and answer_question() that apply the flow
- app.py                # Streamlit UI with: image picker, Run Triage button, JSON display; a text field “Can this package be shipped?” that uses the JSON to answer; batch mode reading all images from data/images
- requirements: use Poetry (you can assume pydantic, opencv-python, numpy, Pillow, streamlit, anthropic installed)

## Details

- Confidence is a float in 0..1. For LLM, use your own scoring heuristic if the API does not return a score; you may derive it from logprobs or return a calibrated fixed value when not available, but still drive the < 0.90 gate.
- Keep rationale short and image-grounded.
- If any stage is uncertain, classify “uncertain” and recommend “hold_for_review”.
- Add small unitable mapping function to convert fallback severity labels to our classes.
- Provide helpful comments and docstrings.

## Bonus (nice to have)

- Batch CSV export of results with columns: image_id, class, confidence, fallback_used, recommendation.
- Simple retry wrapper if LLM output is not strict JSON.

Please generate the code with clear modules and instructions to run (e.g., `poetry run streamlit run app.py`). Keep explanations inside comments and docstrings rather than prose.
