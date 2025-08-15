"""
Streamlit UI for Package Damage Triage System.
Provides image upload, analysis, Q&A, and batch processing capabilities.
"""
import os
import json
import time
import base64
import io
import streamlit as st
from PIL import Image
import pandas as pd
from datetime import datetime
from agent.router import PackageTriageRouter
from agent.schema import TriageResult


def pil_to_base64(pil_image):
    """Convert PIL Image to base64 string for HTML embedding."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format='JPEG')
    img_data = buffer.getvalue()
    return base64.b64encode(img_data).decode()


# Page configuration
st.set_page_config(
    page_title="Package Damage Triage System",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS to make app responsive and fit browser window
st.markdown("""
<style>
    .main > div {
        max-width: 100%;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .stApp {
        margin: 0;
        padding: 0;
    }
    .css-1d391kg {
        padding: 1rem;
    }
    div[data-testid="stSidebar"] > div {
        padding-top: 2rem;
    }
    .stDataFrame {
        width: 100%;
    }
    /* Responsive images */
    .stImage > img {
        max-width: 100%;
        height: auto;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'triage_router' not in st.session_state:
    # Load API key from .env file
    from dotenv import load_dotenv
    load_dotenv()
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
    st.session_state.triage_router = PackageTriageRouter(anthropic_api_key=anthropic_api_key)

if 'analysis_results' not in st.session_state:
    st.session_state.analysis_results = []

if 'current_result' not in st.session_state:
    st.session_state.current_result = None


def main():
    """Main Streamlit application."""
    st.title("📦 Package Damage Triage System")
    st.markdown("AI-powered damage assessment for shipping packages using multi-stage analysis")
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    mode = st.sidebar.radio(
        "Select Mode:",
        ["Single Image Analysis", "Batch Processing", "Analysis History", "Marking Knowledge Base", "How It Works"]
    )
    
    if mode == "Single Image Analysis":
        single_image_mode()
    elif mode == "Batch Processing":
        batch_processing_mode()
    elif mode == "Analysis History":
        analysis_history_mode()
    elif mode == "Marking Knowledge Base":
        marking_knowledge_base_mode()
    else:
        how_it_works_mode()


def single_image_mode():
    """Single image analysis interface."""
    st.header("🔍 Single Image Analysis")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload a package image",
        type=['jpg', 'jpeg', 'png'],
        help="Upload an image of a shipping package for damage assessment"
    )
    
    # Analysis button at the top
    if uploaded_file is not None:
        if st.button("🚀 Run Triage Analysis", type="primary"):
            image = Image.open(uploaded_file)
            run_single_analysis(uploaded_file, image)
        st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Package Image", use_container_width=True)
    
    with col2:
        # Display results
        if st.session_state.current_result:
            display_analysis_results(st.session_state.current_result)
    
    # Q&A Section
    if st.session_state.current_result:
        st.header("❓ Ask Questions About This Package")
        question = st.text_input(
            "Ask a question:",
            placeholder="Can this package be shipped? What's the damage level?",
            help="Ask questions about the package condition, shipping recommendations, etc."
        )
        
        if st.button("Get Answer") and question:
            answer = st.session_state.triage_router.answer_question(
                st.session_state.current_result, question
            )
            st.info(f"**Q:** {question}")
            st.success(f"**A:** {answer}")


def run_single_analysis(uploaded_file, image):
    """Run analysis on a single uploaded image."""
    with st.spinner("🔄 Analyzing package damage..."):
        # Create uploaded images directory if it doesn't exist
        upload_dir = "data/images/uploaded"
        os.makedirs(upload_dir, exist_ok=True)
        
        # Save uploaded file to permanent location
        permanent_path = os.path.join(upload_dir, uploaded_file.name)
        image.save(permanent_path)
        
        try:
            # Run triage analysis
            result = st.session_state.triage_router.triage_image(
                permanent_path, uploaded_file.name
            )
            
            # Store results
            st.session_state.current_result = result
            st.session_state.analysis_results.append(result)
            
            st.success(f"✅ Analysis complete! Image saved to {permanent_path}")
            
        except Exception as e:
            st.error(f"❌ Analysis failed: {str(e)}")
            # Clean up on failure
            try:
                if os.path.exists(permanent_path):
                    os.remove(permanent_path)
            except OSError:
                pass

def display_analysis_results(result: TriageResult):
    """Display analysis results in a formatted way."""
    st.subheader("📊 Analysis Results")
    
    # Classification with color coding
    classification_colors = {
        "no_damage": "🟢",
        "minor_damage": "🟡", 
        "severe_damage": "🔴",
        "uncertain": "⚪"
    }
    
    classification_icon = classification_colors.get(result.classification, "❓")
    st.markdown(f"**Classification:** {classification_icon} {result.classification.replace('_', ' ').title()}")
    
    # Confidence with progress bar
    st.markdown(f"**Confidence:** {result.confidence:.1%}")
    st.progress(result.confidence)
    
    # Recommendation with action color
    rec_colors = {
        "ship_as_is": "🟢",
        "repackage_and_ship": "🟡",
        "hold_for_review": "🟠", 
        "scrap": "🔴"
    }
    rec_icon = rec_colors.get(result.recommendation, "❓")
    st.markdown(f"**Recommendation:** {rec_icon} {result.recommendation.replace('_', ' ').title()}")
    
    # Rationale
    st.markdown(f"**Analysis:** {result.rationale}")
    
    # Model signals
    st.markdown("**Model Signals:**")
    for signal in result.model_signals:
        st.markdown(f"• {signal}")
    
    # Fallback model indicator
    if result.fallback_model_used:
        st.info("🔄 Fallback model was used for additional verification")
    
    # Timestamps
    st.caption(f"Analyzed: {result.timestamps.get('analyzed', 'Unknown')}")
    
    # JSON export
    if st.button("📄 Export JSON"):
        json_str = json.dumps(result.to_dict(), indent=2)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name=f"{result.image_id}_analysis.json",
            mime="application/json"
        )


def batch_processing_mode():
    """Batch processing interface for multiple images."""
    st.header("📦 Batch Processing")
    
    # Load images from data/images directory
    image_dir = "data/images"
    if os.path.exists(image_dir):
        image_files = [f for f in os.listdir(image_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if image_files:
            st.success(f"Found {len(image_files)} images in {image_dir}")
            
            # Initialize selected images in session state
            if 'selected_images' not in st.session_state:
                st.session_state.selected_images = []
            
            # Batch processing controls at the top
            st.subheader("🎮 Processing Controls")
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col1:
                process_all = st.button("🚀 Process All Images", type="primary")
            
            with col2:
                selected_count = st.number_input("Process first N images:", 
                                               min_value=1, max_value=len(image_files), 
                                               value=min(5, len(image_files)))
                process_first_n = st.button("🔢 Process First N")
            
            with col3:
                process_selected = st.button("✅ Process Selected Images")
                if st.button("🔄 Clear Selection"):
                    st.session_state.selected_images = []
                    st.rerun()
            
            st.markdown("---")
            
            # Image preview with evaluation status and selection checkboxes
            st.subheader("📷 Available Images")
            
            # Selection controls
            col_select1, col_select2 = st.columns([1, 1])
            with col_select1:
                if st.button("☑️ Select All"):
                    st.session_state.selected_images = image_files.copy()
                    st.rerun()
            with col_select2:
                if st.button("☐ Deselect All"):
                    st.session_state.selected_images = []
                    st.rerun()
            
            # Display selected count
            st.info(f"Selected: {len(st.session_state.selected_images)} / {len(image_files)} images")
            
            cols = st.columns(5)
            for i, img_file in enumerate(image_files[:10]):  # Show first 10
                with cols[i % 5]:
                    img_path = os.path.join(image_dir, img_file)
                    img = Image.open(img_path)
                    
                    # Check if this image has been evaluated
                    evaluated_result = None
                    for result in st.session_state.analysis_results:
                        if result.image_id == img_file:
                            evaluated_result = result
                            break
                    
                    # Determine card styling based on evaluation status
                    if evaluated_result:
                        # Determine styling based on confidence  
                        if evaluated_result.confidence >= 0.9:
                            border_color = "#28a745"
                            bg_color = "rgba(40, 167, 69, 0.1)"
                            indicator = "🟢"
                            status = f"✅ {evaluated_result.confidence:.1%}"
                        elif evaluated_result.confidence >= 0.7:
                            border_color = "#ffc107"
                            bg_color = "rgba(255, 193, 7, 0.1)"
                            indicator = "🟡"
                            status = f"🟡 {evaluated_result.confidence:.1%}"
                        elif evaluated_result.confidence >= 0.5:
                            border_color = "#fd7e14"
                            bg_color = "rgba(253, 126, 20, 0.1)"
                            indicator = "🟠"
                            status = f"🟠 {evaluated_result.confidence:.1%}"
                        else:
                            border_color = "#dc3545"
                            bg_color = "rgba(220, 53, 69, 0.1)"
                            indicator = "🔴"
                            status = f"🔴 {evaluated_result.confidence:.1%}"
                    else:
                        # Unprocessed image styling - white border with subtle gray background
                        border_color = "#dee2e6"
                        bg_color = "rgba(248, 249, 250, 0.8)"
                        indicator = ""
                        status = "Not processed"
                    
                    # Create card using a comprehensive HTML approach that embeds everything
                    # Create card content HTML
                    if evaluated_result:
                        # Processed card content
                        content_html = f"""
                        <div style="
                            border: 3px solid {border_color};
                            border-radius: 12px;
                            padding: 15px;
                            background-color: {bg_color};
                            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
                            margin: 8px 4px;
                            min-height: 400px;
                        ">
                            <h4>{indicator} {img_file}</h4>
                            <img src="data:image/jpeg;base64,{pil_to_base64(img)}" style="width: 100%; border-radius: 8px; margin: 10px 0;">
                            <div style="display: flex; justify-content: space-between; margin: 10px 0;">
                                <div>
                                    <strong>{evaluated_result.classification.replace('_', ' ').title()}</strong>
                                    {"<br><i>" + evaluated_result.damage_type.title() + " Damage</i>" if hasattr(evaluated_result, 'damage_type') and evaluated_result.damage_type != 'none' else ""}
                                </div>
                                <div>
                                    <strong>→ {evaluated_result.recommendation.replace('_', ' ').title()}</strong>
                                    <br><i>Confidence: {evaluated_result.confidence:.1%}</i>
                                </div>
                            </div>
                        </div>
                        """
                    else:
                        # Unprocessed card content - let's use the regular Streamlit approach with container styling
                        pass
                    
                    # Create a visual card effect by adding a colored border around the image
                    # Use HTML for the image with proper styling
                    card_border_style = f"border: 3px solid {border_color}; border-radius: 12px; padding: 10px; background-color: {bg_color}; margin: 8px 0;"
                    
                    # Image selection checkbox at top of card
                    is_selected = st.checkbox(
                        f"Select {img_file}", 
                        key=f"batch_select_{img_file}_{i}",
                        value=img_file in st.session_state.selected_images
                    )
                    
                    # Update selection state
                    if is_selected and img_file not in st.session_state.selected_images:
                        st.session_state.selected_images.append(img_file)
                    elif not is_selected and img_file in st.session_state.selected_images:
                        st.session_state.selected_images.remove(img_file)
                    
                    # Create HTML container for the image with proper styling
                    img_buffer = io.BytesIO()
                    img.save(img_buffer, format='JPEG')
                    img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
                    
                    image_html = f"""
                    <div style="{card_border_style}">
                        <img src="data:image/jpeg;base64,{img_base64}" style="width: 100%; border-radius: 8px;" />
                        <p style="text-align: center; margin: 5px 0; font-weight: bold;">{indicator} {img_file}</p>
                    </div>
                    """
                    
                    st.markdown(image_html, unsafe_allow_html=True)
                    
                    # Show evaluation information or processing status
                    if evaluated_result:
                        # Classification and recommendation info
                        col_info1, col_info2 = st.columns(2)
                        
                        with col_info1:
                            st.markdown(f"**{evaluated_result.classification.replace('_', ' ').title()}**")
                            if hasattr(evaluated_result, 'damage_type') and evaluated_result.damage_type != 'none':
                                st.markdown(f"*{evaluated_result.damage_type.title()} Damage*")
                        
                        with col_info2:
                            st.markdown(f"**→ {evaluated_result.recommendation.replace('_', ' ').title()}**")
                            st.markdown(f"*Confidence: {evaluated_result.confidence:.1%}*")
                        
                        # View details button
                        if st.button("🔍 View Details", key=f"batch_nav_{img_file}_{i}", help=f"Click to view in Analysis History - {status}", use_container_width=True):
                            st.session_state['highlight_image'] = img_file
                            st.info(f"Navigate to Analysis History to see details for {img_file}")
                    else:
                        # Unprocessed status
                        st.markdown("**⏳ Not Processed**")
                        st.markdown("*Select and run processing to analyze this image*")
            
            if len(image_files) > 10:
                st.info(f"Showing first 10 images. Total: {len(image_files)} images")
            
            # Run batch processing based on selection
            files_to_process = []
            if process_all:
                files_to_process = image_files
            elif process_first_n:
                files_to_process = image_files[:selected_count]
            elif process_selected:
                files_to_process = st.session_state.selected_images
                if not files_to_process:
                    st.warning("Please select at least one image to process.")
                    return
            
            if files_to_process:
                run_batch_processing(image_dir, files_to_process)
        else:
            st.warning(f"No images found in {image_dir}")
    else:
        st.error(f"Directory {image_dir} not found")


def run_batch_processing(image_dir, image_files):
    """Run batch processing on multiple images."""
    results = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, img_file in enumerate(image_files):
        # Update progress
        progress = (i + 1) / len(image_files)
        progress_bar.progress(progress)
        status_text.text(f"Processing {img_file}... ({i+1}/{len(image_files)})")
        
        # Process image
        img_path = os.path.join(image_dir, img_file)
        try:
            result = st.session_state.triage_router.triage_image(img_path, img_file)
            results.append(result)
            st.session_state.analysis_results.extend([result])
        except Exception as e:
            st.error(f"Failed to process {img_file}: {str(e)}")
    
    # Complete
    status_text.text("✅ Batch processing complete!")
    
    # Auto-refresh to update the UI colors and styling
    # Processing complete - UI will auto-refresh to show updated colors
    
    # Display summary
    display_batch_summary(results)
    
    # Export options
    if results:
        export_batch_results(results)
    
    # Refresh the page to show updated card colors
    st.success("🎉 Processing complete! The interface will refresh to show updated results.")
    time.sleep(2)  # Brief pause to show message
    st.rerun()


def display_batch_summary(results):
    """Display summary of batch processing results."""
    st.subheader("📊 Batch Processing Summary")
    
    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    
    classifications = [r.classification for r in results]
    recommendations = [r.recommendation for r in results]
    avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
    fallback_used = sum(1 for r in results if r.fallback_model_used)
    
    with col1:
        st.metric("Total Processed", len(results))
    with col2:
        st.metric("Avg Confidence", f"{avg_confidence:.1%}")
    with col3:
        st.metric("Fallback Used", fallback_used)
    with col4:
        st.metric("No Damage", classifications.count("no_damage"))
    
    # Classification breakdown
    st.subheader("Classification Breakdown")
    class_counts = pd.Series(classifications).value_counts()
    st.bar_chart(class_counts)
    
    # Recommendation breakdown  
    st.subheader("Recommendation Breakdown")
    rec_counts = pd.Series(recommendations).value_counts()
    st.bar_chart(rec_counts)


def export_batch_results(results):
    """Provide export options for batch results."""
    st.subheader("📤 Export Results")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # CSV Export
        if st.button("📊 Export to CSV"):
            df = pd.DataFrame([
                {
                    'image_id': r.image_id,
                    'classification': r.classification,
                    'confidence': r.confidence,
                    'recommendation': r.recommendation,
                    'fallback_used': r.fallback_model_used,
                    'rationale': r.rationale,
                    'analyzed_at': r.timestamps.get('analyzed', '')
                }
                for r in results
            ])
            
            csv = df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"batch_triage_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    with col2:
        # JSON Export
        if st.button("📄 Export to JSON"):
            json_data = [r.to_dict() for r in results]
            json_str = json.dumps(json_data, indent=2)
            st.download_button(
                label="Download JSON",
                data=json_str,
                file_name=f"batch_triage_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )


def analysis_history_mode():
    """Display analysis history and allow review."""
    st.header("📚 Analysis History")
    
    # Check if highlighting a specific image
    if 'highlight_image' in st.session_state and st.session_state.highlight_image:
        st.info(f"🎯 Showing details for: {st.session_state.highlight_image}")
        # Clear the highlight after showing
        highlighted_image = st.session_state.highlight_image
        del st.session_state['highlight_image']
    else:
        highlighted_image = None
    
    if st.session_state.analysis_results:
        st.success(f"Total analyses performed: {len(st.session_state.analysis_results)}")
        
        # Display results table with enhanced columns (wider table)
        df_data = []
        for r in st.session_state.analysis_results:
            row = {
                'Image': r.image_id,
                'Classification': r.classification,
                'Confidence': f"{r.confidence:.1%}",
                'Damage Type': getattr(r, 'damage_type', 'none'),
                'Recommendation': r.recommendation,
                'Fallback Used': "Yes" if r.fallback_model_used else "No",
                'Fallback Result': r.fallback_classification if r.fallback_model_used else "-",
                'Fallback Confidence': f"{getattr(r, 'fallback_confidence', 0.0):.1%}" if r.fallback_model_used else "-",
                'Fallback Recommendation': r.fallback_recommendation if r.fallback_model_used else "-",
                'Justification': getattr(r, 'justification', 'No justification provided')[:100] + "..." if len(getattr(r, 'justification', '')) > 100 else getattr(r, 'justification', 'No justification provided'),
                'Identified Content': ', '.join(getattr(r, 'identified_content', [])) if getattr(r, 'identified_content', []) else "None",
                'Markings': ', '.join(getattr(r, 'detected_markings', [])) if getattr(r, 'detected_markings', []) else "None",
                'Marking Definitions': '; '.join(getattr(r, 'marking_definitions', [])) if getattr(r, 'marking_definitions', []) else "None",
                'Date Analysed': r.timestamps.get('analyzed', '')[:19] if r.timestamps.get('analyzed') else ''
            }
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        
        # Highlight specific row if requested
        if highlighted_image:
            # Find the highlighted row
            highlight_idx = None
            for idx, row in df.iterrows():
                if row['Image'] == highlighted_image:
                    highlight_idx = idx
                    break
            
            if highlight_idx is not None:
                st.success(f"📍 Highlighted: Row {highlight_idx + 1} - {highlighted_image}")
        
        # Display larger, wider table with horizontal scrolling
        st.markdown("""
        <style>
        .stDataFrame {
            width: 100%;
        }
        .stDataFrame > div {
            width: 100%;
            overflow-x: auto;
        }
        .stDataFrame table {
            min-width: 2000px !important;
        }
        </style>
        """, unsafe_allow_html=True)
        
        st.dataframe(df, use_container_width=True, height=500)
        
        # Clear history button
        if st.button("🗑️ Clear History", type="secondary"):
            st.session_state.analysis_results = []
            st.session_state.current_result = None
            st.success("History cleared!")
            st.rerun()
    else:
        st.info("No analysis history available. Process some images to see results here.")


def marking_knowledge_base_mode():
    """Display and manage marking knowledge base."""
    st.header("📋 Marking Knowledge Base")
    
    # Get marking summary
    marking_summary = st.session_state.triage_router.get_marking_summary()
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Markings", marking_summary["total_markings"])
    with col2:
        st.metric("Validated", marking_summary["validated_count"])
    with col3:
        st.metric("Unvalidated", marking_summary["unvalidated_count"])
    with col4:
        st.metric("Categories", len(marking_summary["categories"]))
    
    # Tabs for different functions
    tab1, tab2, tab3, tab4 = st.tabs(["📖 Browse Markings", "🔍 Research Unknown", "➕ Add New Marking", "📊 Export Data"])
    
    with tab1:
        st.subheader("Browse Existing Markings")
        
        # Category filter
        categories = list(marking_summary["categories"].keys())
        selected_category = st.selectbox("Filter by category:", ["All"] + categories)
        
        # Display markings by category
        if selected_category == "All":
            display_categories = marking_summary["categories"]
        else:
            display_categories = {selected_category: marking_summary["categories"][selected_category]}
        
        for category, markings in display_categories.items():
            with st.expander(f"📂 {category.title()} ({len(markings)} markings)"):
                for marking in markings:
                    status_icon = "✅" if marking["validated"] else "❓"
                    importance_color = {
                        "low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"
                    }.get(marking["importance"], "⚪")
                    
                    st.markdown(f"""
                    **{status_icon} {marking['text']}** {importance_color}
                    - *{marking['definition']}*
                    - Importance: {marking['importance']}
                    """)
    
    with tab2:
        st.subheader("🔍 Research Unknown Markings")
        
        # Input for unknown marking
        unknown_marking = st.text_input("Enter unknown marking text:", placeholder="e.g., 'EXPEDITE', 'RUSH ORDER'")
        context_info = st.text_input("Additional context (optional):", placeholder="e.g., 'Found on Priority Mail package'")
        
        if st.button("🔍 Research Marking") and unknown_marking:
            with st.spinner("Researching marking with LLM..."):
                research_result = st.session_state.triage_router.research_unknown_marking(unknown_marking, context_info)
            
            st.subheader(f"Research Results for: {unknown_marking}")
            st.text_area("LLM Research Results:", research_result, height=200, disabled=True)
            
            # Option to add to knowledge base
            st.subheader("Add to Knowledge Base")
            with st.form("add_researched_marking"):
                col1, col2 = st.columns(2)
                
                with col1:
                    new_category = st.selectbox("Category:", 
                        ["fragile", "orientation", "hazmat", "shipping", "content", "handling", "other"])
                    new_importance = st.selectbox("Importance:", 
                        ["low", "medium", "high", "critical"])
                
                with col2:
                    new_definition = st.text_area("Definition:", height=100)
                    new_recommendations = st.text_area("Recommendations (one per line):", height=80)
                
                submitted = st.form_submit_button("➕ Add to Knowledge Base")
                
                if submitted and new_definition:
                    recommendations_list = [r.strip() for r in new_recommendations.split('\n') if r.strip()]
                    success = st.session_state.triage_router.add_marking_to_kb(
                        marking_text=unknown_marking,
                        category=new_category,
                        definition=new_definition,
                        importance=new_importance,
                        recommendations=recommendations_list
                    )
                    
                    if success:
                        st.success(f"✅ Added '{unknown_marking}' to knowledge base!")
                        st.rerun()
                    else:
                        st.error("❌ Failed to add marking to knowledge base")
    
    with tab3:
        st.subheader("➕ Add New Marking")
        
        with st.form("add_new_marking"):
            col1, col2 = st.columns(2)
            
            with col1:
                marking_text = st.text_input("Marking Text:", placeholder="e.g., 'HANDLE WITH CARE'")
                category = st.selectbox("Category:", 
                    ["fragile", "orientation", "hazmat", "shipping", "content", "handling", "other"])
            
            with col2:
                importance = st.selectbox("Importance Level:", 
                    ["low", "medium", "high", "critical"])
                
            definition = st.text_area("Definition:", 
                placeholder="What does this marking mean?", height=100)
            
            recommendations = st.text_area("Handling Recommendations (one per line):", 
                placeholder="Use extra padding\nHandle gently\nNo stacking", height=80)
            
            variations = st.text_input("Common Variations (comma-separated):", 
                placeholder="handle with care, fragile, delicate")
            
            submitted = st.form_submit_button("➕ Add Marking")
            
            if submitted and marking_text and definition:
                recommendations_list = [r.strip() for r in recommendations.split('\n') if r.strip()]
                variations_list = [v.strip().lower() for v in variations.split(',') if v.strip()]
                
                success = st.session_state.triage_router.add_marking_to_kb(
                    marking_text=marking_text,
                    category=category,
                    definition=definition,
                    importance=importance,
                    recommendations=recommendations_list
                )
                
                if success:
                    st.success(f"✅ Added '{marking_text}' to knowledge base!")
                    st.rerun()
                else:
                    st.error("❌ Failed to add marking to knowledge base")
    
    with tab4:
        st.subheader("📊 Export Knowledge Base")
        
        if st.button("📄 Export as JSON"):
            kb_data = st.session_state.triage_router.marking_kb.export_knowledge_base()
            json_str = json.dumps(kb_data, indent=2)
            
            st.download_button(
                label="Download Knowledge Base JSON",
                data=json_str,
                file_name=f"marking_knowledge_base_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
        
        # Display current KB structure
        st.subheader("Knowledge Base Structure")
        for category, markings in marking_summary["categories"].items():
            validated = sum(1 for m in markings if m["validated"])
            unvalidated = sum(1 for m in markings if not m["validated"])
            st.write(f"**{category.title()}**: {len(markings)} markings ({validated} validated, {unvalidated} unvalidated)")


def how_it_works_mode():
    """Explanation page about the classification methodology and system architecture."""
    st.header("🧠 How It Works")
    st.markdown("Understanding the AI-powered package damage classification system")
    
    # System Overview
    st.subheader("🏗️ System Architecture")
    st.markdown("""
    Our package damage triage system uses a **multi-stage AI pipeline** that combines multiple analysis approaches 
    for accurate and reliable damage assessment:
    
    ```
    📦 Package Image → 🔍 CV Precheck → 📝 OCR Text Detection → 
    📋 Marking Analysis → 🧠 Vision LLM → ❓ Confidence < 90%? → 
    🔄 Fallback ViT Model → ⚖️ Policy Reconciliation → 📊 Results
    ```
    """)
    
    # Analysis Stages
    st.subheader("🔬 Analysis Stages")
    
    with st.expander("Stage 1: CV Precheck"):
        st.markdown("""
        **OpenCV Computer Vision Analysis**
        - **Purpose**: Quick initial assessment using traditional computer vision
        - **Methods**: Edge detection, texture analysis, contour irregularity detection  
        - **Output**: Damage likelihood score (0.0 = pristine, 1.0 = severely damaged)
        - **Speed**: ~50-100ms per image
        """)
    
    with st.expander("Stage 2: OCR Text Detection"):
        st.markdown("""
        **Optical Character Recognition**
        - **Purpose**: Extract text and markings from package surfaces
        - **Technology**: Pytesseract OCR engine
        - **Detects**: Shipping labels, handling instructions, content indicators
        - **Examples**: "FRAGILE", "THIS SIDE UP", "LCD", "HANDLE WITH CARE"
        """)
    
    with st.expander("Stage 3: Vision LLM Analysis (Primary)"):
        st.markdown("""
        **Claude Vision API Analysis**  
        - **Purpose**: Intelligent damage assessment using advanced AI vision
        - **Model**: Claude 3.5 Sonnet with vision capabilities
        - **Key Features**:
          - Distinguishes structural vs content exposure damage
          - Identifies damage types (structural, spot, water, mixed)
          - Recognizes content indicators from visible text/symbols
          - Provides detailed rationale for decisions
        - **Speed**: ~2-5 seconds per image
        """)
    
    with st.expander("Stage 4: Fallback ViT Model"):
        st.markdown("""
        **HuggingFace Vision Transformer Fallback**
        - **Purpose**: Secondary validation when LLM confidence < 90%
        - **Model**: Google ViT-base-patch16-224 
        - **Trigger**: Automatic when primary analysis confidence is low
        - **Output**: Independent classification with separate confidence score
        - **Speed**: ~500-1500ms per image
        """)
    
    with st.expander("Stage 5: Policy Reconciliation"):
        st.markdown("""
        **Decision Logic and Result Combination**
        - **Purpose**: Combine signals from all analysis stages
        - **Process**: Weight and reconcile results from CV, LLM, and fallback models
        - **Confidence Adjustment**: Based on agreement between models
        - **Final Decision**: Optimized classification and recommendation
        """)
    
    # Classification System
    st.subheader("📊 Classification System")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Damage Classifications:**")
        st.markdown("""
        - 🟢 **no_damage**: Package intact with minimal wear
        - 🟡 **minor_damage**: Structural damage WITHOUT content exposure  
        - 🔴 **severe_damage**: Content exposure or threat to contents
        - ⚪ **uncertain**: Unclear assessment requiring review
        """)
        
        st.markdown("**Damage Types:**")
        st.markdown("""
        - **structural**: Dents, crushing, corner damage (contents protected)
        - **spot**: Puncture holes, small tears, localized damage
        - **water**: Moisture damage, staining, discoloration  
        - **mixed**: Multiple damage types present
        - **none**: No visible damage
        """)
    
    with col2:
        st.markdown("**Shipping Recommendations:**")
        st.markdown("""
        - 🟢 **ship_as_is**: No issues, proceed with shipping
        - 🟡 **repackage_and_ship**: Safe to ship but repackage first
        - 🟠 **hold_for_review**: Human assessment required  
        - 🔴 **scrap**: Package unsafe for shipping
        """)
        
        st.markdown("**Confidence Levels:**")
        st.markdown("""
        - 🟢 **90-100%**: Very clear assessment
        - 🟡 **70-89%**: Clear assessment, good quality
        - 🟠 **50-69%**: Moderate confidence
        - 🔴 **<50%**: Low confidence, human review needed
        """)
    
    # Key Distinctions
    st.subheader("🎯 Key Assessment Criteria")
    st.markdown("""
    The system makes **critical distinctions** between types of damage:
    
    **Structural vs Content Exposure:**
    - **Structural damage alone** (dented box, crushed corners) = MINOR if contents aren't exposed
    - **Content exposure** (tears showing contents, open seams) = SEVERE
    - **Focus**: Whether CONTENTS are at risk, not just cosmetic package damage
    
    **Content Identification:**  
    - **Electronics**: LCD, LED, SCDU, MCDU, HCDU indicators
    - **Directional**: "THIS SIDE UP" arrows, orientation markings
    - **Fragile**: "FRAGILE", "HANDLE WITH CARE", glass symbols
    - **Hazmat**: Chemical warnings, hazardous material symbols
    """)
    
    # Example Cases
    st.subheader("📸 Example Analysis Cases")
    with st.expander("Image Analysis Examples"):
        st.markdown("""
        **Image #1**: Puncture holes but structurally sound
        - Classification: `minor_damage` 
        - Damage Type: `spot`
        - Reasoning: Holes present but contents appear protected
        
        **Image #4**: Structurally compromised box  
        - Classification: `severe_damage`
        - Damage Type: `structural` 
        - Reasoning: Box integrity compromised, contents at risk
        
        **Image #6**: Text indicators visible (LCD, SCDU, MCDU)
        - Identified Content: `["LCD", "SCDU", "MCDU", "HCDU"]`
        - Content Type: Electronics equipment
        
        **Image #8**: Corner damage but structurally sound
        - Classification: `minor_damage`
        - Damage Type: `structural`
        - Reasoning: Corner dented but won't damage internal product
        
        **Image #10**: "FRAGILE" label with torn box and contents exposed
        - Classification: `severe_damage` 
        - Damage Type: `mixed`
        - Markings: `["FRAGILE", "HANDLE WITH CARE"]`
        - Reasoning: Contents falling out despite fragile marking
        """)
    
    # Performance Metrics
    st.subheader("⚡ Performance Metrics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("CV Precheck", "50-100ms", help="OpenCV analysis time")
        st.metric("OCR Detection", "200-500ms", help="Text extraction time")
    
    with col2:
        st.metric("Vision LLM", "2-5 seconds", help="Primary AI analysis")
        st.metric("Fallback ViT", "500-1500ms", help="Secondary model time")
        
    with col3:
        st.metric("Total Pipeline", "3-7 seconds", help="End-to-end processing")
        st.metric("Fallback Trigger", "< 90% confidence", help="When fallback activates")


if __name__ == "__main__":
    main()