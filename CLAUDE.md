# Package Damage Triage System

## 🎯 Project Overview

**AI-powered package damage assessment system** using multi-stage analysis pipeline that combines OpenCV preprocessing, Claude Vision LLM analysis, HuggingFace ViT fallback models, OCR text detection, and marking knowledge base to classify shipping package damage and provide handling recommendations.

## 🏗️ System Architecture

```
📦 Package Image → 
🔍 CV Precheck → 
📝 OCR Text Detection → 
📋 Marking Analysis → 
🧠 Vision LLM (Enhanced Prompts) → 
❓ Confidence < 90%? → 
🔄 Fallback ViT Model → 
⚖️ Policy Reconciliation → 
📊 Results + Markings + Definitions
```

### Core Components

1. **CV Precheck (`agent/cv_precheck.py`)** - OpenCV heuristics for initial damage assessment
2. **Vision LLM (`agent/vision_llm.py`)** - Anthropic Claude Vision API integration with enhanced prompts
3. **Fallback ViT (`agent/fallback_vit.py`)** - HuggingFace ViT model for low-confidence cases
4. **Policy Reconciler (`agent/policy.py`)** - Decision logic and confidence thresholds (90%)
5. **OCR Detector (`agent/ocr_detector.py`)** - Pytesseract text detection for markings
6. **Marking KB (`agent/marking_kb.py`)** - Knowledge base for shipping marking definitions
7. **Main Router (`agent/router.py`)** - Orchestrates full pipeline with Q&A capabilities

### Enhanced Features

- **Structural vs Content Damage**: Distinguishes between cosmetic/structural damage and content exposure risk
- **90% Confidence Threshold**: Triggers fallback model when LLM confidence < 90%
- **OCR Marking Detection**: Identifies text/markings on packages (FRAGILE, PRIORITY, etc.)
- **Marking Knowledge Base**: Expandable database of shipping marking definitions
- **LLM Research Tool**: Automatically research unknown markings
- **Confidence-Based Visual Indicators**: 🟢🟡🟠🔴 based on confidence levels
- **Fallback Result Tracking**: Separate columns for fallback classification & recommendations

## 📊 Classification System

### Damage Categories
- `no_damage`: Package intact with minimal wear
- `minor_damage`: Structural damage WITHOUT content exposure (→ repackage_and_ship)
- `severe_damage`: Content exposure or threat (→ scrap)  
- `uncertain`: Unclear assessment

### Shipping Recommendations
- `ship_as_is`: No issues, proceed with shipping
- `repackage_and_ship`: Safe to ship but repackage for protection/aesthetics
- `hold_for_review`: Human assessment required
- `scrap`: Package unsafe for shipping

## 🚀 Development Commands

```bash
# Install dependencies
poetry install

# Run Streamlit UI
poetry run streamlit run app.py

# Run tests (if available)
poetry run pytest

# Format code
poetry run black .
poetry run ruff check .

# Test individual components
poetry run python -c "from agent.router import PackageTriageRouter; router = PackageTriageRouter(); print('System ready!')"
```

## 📁 Project Structure

```
package-damage-triage/
├── agent/                      # Core analysis pipeline
│   ├── __init__.py            # Module exports
│   ├── schema.py              # Pydantic models & schemas
│   ├── cv_precheck.py         # OpenCV preprocessing
│   ├── vision_llm.py          # Claude Vision integration
│   ├── fallback_vit.py        # HuggingFace ViT fallback
│   ├── policy.py              # Decision reconciliation
│   ├── ocr_detector.py        # OCR text detection
│   ├── marking_kb.py          # Marking knowledge base
│   └── router.py              # Main orchestration
├── data/
│   └── images/                # Test package images (1.jpg - 10.jpg)
├── app.py                     # Streamlit UI
├── pyproject.toml             # Poetry configuration
├── .env                       # Environment variables
└── CLAUDE.md                  # This documentation
```

## 🔧 Environment Setup

Create `.env` file:
```env
# Anthropic API Configuration
ANTHROPIC_API_KEY=your_api_key_here

# Optional: HuggingFace token for private models
HUGGINGFACE_TOKEN=your_token_here
```

## 🎨 Streamlit Interface

### Navigation Modes
1. **Single Image Analysis** - Upload and analyze individual packages
2. **Batch Processing** - Process multiple images with confidence indicators
3. **Analysis History** - Review past analyses with enhanced columns
4. **Marking Knowledge Base** - Manage marking definitions and research unknowns

### Key Features
- **Confidence Indicators**: 🟢 >90%, 🟡 70-90%, 🟠 50-70%, 🔴 <50%
- **Clickable Navigation**: From batch processing to detailed history
- **Q&A System**: Ask questions about analysis results
- **Marking Research**: LLM-powered unknown marking identification
- **Export Options**: CSV/JSON export with full data

## 📋 Marking Knowledge Base

### Categories
- `fragile`: FRAGILE, GLASS, HANDLE WITH CARE
- `orientation`: THIS SIDE UP, KEEP UPRIGHT
- `hazmat`: HAZARDOUS MATERIAL, FLAMMABLE
- `shipping`: PRIORITY, OVERNIGHT, RUSH
- `handling`: KEEP DRY, PERISHABLE
- `content`: ELECTRONICS, BOOKS, LIQUID
- `other`: Miscellaneous markings

### Workflow
1. **Detection**: OCR identifies text on packages
2. **Lookup**: Check against knowledge base
3. **Research**: Use LLM for unknown markings
4. **Validation**: Human review and validation
5. **Export**: JSON export for backup/sharing

## 🧪 Testing & Validation

Test with images in `data/images/`:
- Image 1: Should detect markings and content indicators
- Image 5: Should classify as minor_damage (structural but contents safe)
- Various images: Test confidence thresholds and fallback triggers

## 🔄 Recent Enhancements

### Version 2.0 Features
✅ **Enhanced Prompts**: Better structural vs content damage distinction  
✅ **90% Threshold**: More appropriate fallback triggering  
✅ **OCR Integration**: Text/marking detection with pytesseract  
✅ **Knowledge Base**: Expandable marking definitions database  
✅ **LLM Research**: Automatic unknown marking interpretation  
✅ **Visual Indicators**: Confidence-based UI feedback  
✅ **Fallback Tracking**: Separate result columns  
✅ **Fixed Deprecations**: Updated Streamlit parameters  

## 💡 Usage Tips

1. **For Image 5**: Enhanced prompts should correctly identify as minor_damage + repackage_and_ship
2. **Batch Processing**: Use confidence indicators to quickly identify problematic analyses
3. **Marking Research**: When encountering unknown markings, use the research tool to expand knowledge base
4. **Quality Control**: Review unvalidated markings periodically
5. **Export Data**: Regular KB exports for backup and sharing

## 📈 Performance Metrics

- **CV Precheck**: ~50-100ms per image
- **OCR Detection**: ~200-500ms per image  
- **Vision LLM**: ~2-5 seconds per image
- **Fallback ViT**: ~500-1500ms per image
- **Total Pipeline**: ~3-7 seconds per image (depending on fallback usage)

## 🔗 API Integration

The system is designed for easy integration with shipping management systems:
- RESTful endpoints possible via FastAPI wrapper
- JSON schema compatibility with existing systems
- Batch processing capabilities for high-volume operations
- Knowledge base export/import for system synchronization