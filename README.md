# 📦 Package Damage Triage System

AI-powered package damage assessment system using multi-stage analysis pipeline with OCR marking detection and expandable knowledge base.

## 🚀 Quick Start

```bash
# Install dependencies
poetry install

# Set up environment (copy your API key)
cp .env.example .env

# Run the Streamlit interface
poetry run streamlit run app.py

# Or test the system directly
poetry run python test_system.py
```

## 🎯 Features

### Core Analysis Pipeline
- **OpenCV Preprocessing**: Heuristic damage detection
- **Claude Vision LLM**: Intelligent damage classification with enhanced prompts
- **HuggingFace ViT Fallback**: Backup model for low-confidence cases (90% threshold)
- **Policy Reconciliation**: Smart decision making combining all signals

### Enhanced Capabilities  
- **OCR Text Detection**: Identifies markings like FRAGILE, PRIORITY, HAZMAT
- **Marking Knowledge Base**: Expandable database of shipping marking definitions
- **LLM Research Tool**: Automatically research unknown markings
- **Confidence Indicators**: Visual feedback (🟢🟡🟠🔴) based on analysis confidence

### Classification System
- `no_damage` → `ship_as_is`
- `minor_damage` → `repackage_and_ship` (structural damage, contents safe)
- `severe_damage` → `scrap` (content exposure risk)
- `uncertain` → `hold_for_review`

## 🏗️ Architecture

```
📦 Package Image → 🔍 CV Precheck → 📝 OCR Detection → 📋 Marking Analysis → 
🧠 Vision LLM → ❓ Confidence < 90%? → 🔄 Fallback ViT → ⚖️ Policy → 📊 Results
```

## 🎨 Streamlit Interface

### Navigation Modes
1. **Single Image Analysis** - Upload and analyze individual packages with Q&A
2. **Batch Processing** - Process multiple images with confidence-based visual indicators  
3. **Analysis History** - Review past analyses with enhanced columns
4. **Marking Knowledge Base** - Browse, research, and manage marking definitions

### Key Features
- **Confidence-Based Indicators**: 🟢 >90%, 🟡 70-90%, 🟠 50-70%, 🔴 <50%
- **Clickable Navigation**: Jump from batch processing to detailed analysis
- **Fallback Result Tracking**: Separate columns for fallback classifications
- **Export Options**: CSV/JSON export with complete data

## 📋 Marking Knowledge Base

### Pre-loaded Categories
- **Fragile**: FRAGILE, GLASS, HANDLE WITH CARE
- **Orientation**: THIS SIDE UP, KEEP UPRIGHT  
- **Hazmat**: HAZARDOUS MATERIAL, FLAMMABLE, TOXIC
- **Shipping**: PRIORITY, OVERNIGHT, EXPRESS
- **Handling**: KEEP DRY, PERISHABLE, TEMPERATURE SENSITIVE
- **Content**: ELECTRONICS, BOOKS, LIQUID

### Workflow
1. **Detection**: OCR automatically identifies text on packages
2. **Lookup**: System checks against knowledge base for definitions
3. **Research**: Unknown markings researched via LLM
4. **Validation**: Human review and knowledge base expansion
5. **Export**: JSON backup and sharing capabilities

## 🔧 Configuration

### Environment Variables
```env
ANTHROPIC_API_KEY=your_api_key_here
HUGGINGFACE_TOKEN=optional_for_private_models
```

### Key Settings
- **Confidence Threshold**: 90% (triggers fallback model)
- **OCR Confidence**: 30% minimum for text detection
- **Models**: Claude-3.5-Sonnet + ViT-base-patch16-224 fallback

## 🧪 Testing

```bash
# Run comprehensive system test
poetry run python test_system.py

# Test specific image
poetry run python -c "
from agent.router import PackageTriageRouter
router = PackageTriageRouter()
result = router.triage_image('data/images/1.jpg')
print(f'Result: {result.classification} ({result.confidence:.2f})')
"
```

## 📁 Project Structure

```
package-damage-triage/
├── agent/                     # Core analysis pipeline
│   ├── schema.py             # Pydantic models with marking fields
│   ├── cv_precheck.py        # OpenCV preprocessing
│   ├── vision_llm.py         # Claude Vision (enhanced prompts)
│   ├── fallback_vit.py       # HuggingFace ViT fallback
│   ├── policy.py             # Decision logic (90% threshold)
│   ├── ocr_detector.py       # OCR text detection
│   ├── marking_kb.py         # Knowledge base management
│   └── router.py             # Main orchestration + Q&A
├── data/images/              # Test package images
├── app.py                    # Streamlit interface
├── test_system.py            # Comprehensive testing
└── markings_kb.json          # Persistent knowledge base
```

## 💡 Usage Examples

### Image 5 Test Case
Enhanced prompts correctly distinguish:
- **Before**: Classified as `severe_damage` (incorrect)
- **After**: Classified as `minor_damage` + `repackage_and_ship` ✅
- **Rationale**: Box damaged but contents not exposed

### Batch Processing Workflow
1. Upload images to `data/images/`
2. Navigate to "Batch Processing" mode
3. Click "Process All Images"  
4. Review confidence indicators
5. Click 🔴/🟠 items for detailed analysis
6. Export results for documentation

### Marking Research Example
1. Unknown marking detected: "EXPEDITE"
2. System research: "High-priority shipment requiring expedited handling"
3. Add to knowledge base with category: `shipping`, importance: `high`
4. Future packages automatically interpret this marking

## 📈 Performance

- **CV Precheck**: ~50-100ms
- **OCR Detection**: ~200-500ms  
- **Vision LLM**: ~2-5 seconds
- **Fallback ViT**: ~500-1500ms
- **Total Pipeline**: 3-7 seconds per image

## 🔄 Recent Updates

### Version 2.0 Enhancements
✅ **Enhanced Prompts**: Better structural vs content damage detection  
✅ **90% Confidence Threshold**: More appropriate fallback triggering  
✅ **OCR Integration**: Automatic text/marking detection  
✅ **Knowledge Base**: Expandable marking definitions with research tool  
✅ **Visual Indicators**: Confidence-based UI feedback in batch mode  
✅ **Fallback Tracking**: Separate result columns for transparency  
✅ **Navigation**: Click-to-navigate from batch to detailed analysis  

## 🤝 Contributing

1. Test with new package images
2. Add marking definitions to knowledge base
3. Validate unknown markings via research tool
4. Export knowledge base for backup
5. Submit feedback on classification accuracy

## 📄 License

MIT License - See LICENSE file for details