import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
from collections import defaultdict

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: 700;
            color: #1f4d2d;
            margin-bottom: 0.5rem;
        }
        .subtitle {
            font-size: 1.1rem;
            color: #666;
            margin-bottom: 1.5rem;
        }
        .section-header {
            font-size: 1.3rem;
            font-weight: 600;
            color: #1f4d2d;
            margin-top: 1rem;
            margin-bottom: 0.5rem;
        }
        .info-box {
            background-color: #e8f5e9;
            padding: 1rem;
            border-radius: 0.5rem;
            border-left: 4px solid #4caf50;
            margin-bottom: 1rem;
        }
    </style>
""", unsafe_allow_html=True)



# Main content
st.markdown('<p class="main-header">🌱 Plant Disease Detection</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-powered disease identification for healthier crops</p>', unsafe_allow_html=True)

# Load model
with st.spinner("Loading detection model..."):
    model = YOLO("./model/yolocustom.pt")

# File uploader
uploaded_file = st.file_uploader(
    "📤 Upload a plant image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear image of the plant leaf or affected area"
)

if uploaded_file is not None:
    # Create columns for layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown('<p class="section-header">Original Image</p>', unsafe_allow_html=True)
        image = Image.open(uploaded_file)
        st.image(image)
        image_size = f"{image.width}x{image.height}"
        st.caption(f"📏 Image size: {image_size}")
    
    # Run detection
    with st.spinner("🔍 Analyzing image for diseases..."):
        results = model(np.array(image))
        result_image = results[0].plot()
        result_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
    
    with col2:
        st.markdown('<p class="section-header">Detection Results</p>', unsafe_allow_html=True)
        st.image(result_rgb)
    
    # Results summary
    st.markdown('<p class="section-header">📊 Detection Summary</p>', unsafe_allow_html=True)
    
    detections = results[0].boxes.data.cpu().numpy()
    
    if len(detections) > 0:
        st.markdown(f'<div class="info-box"><strong>✅ Diseases Detected: {len(detections)}</strong></div>', unsafe_allow_html=True)
        
        # Group detections by class
        disease_counts = defaultdict(int)
        disease_confidence = defaultdict(list)
        
        for detection in detections:
            confidence = float(detection[4])
            class_id = int(detection[5])
            class_name = model.names[class_id]
            
            disease_counts[class_name] += 1
            disease_confidence[class_name].append(confidence)
        
        # Display results in columns
        cols = st.columns(len(disease_counts))
        
        for idx, (disease_name, count) in enumerate(disease_counts.items()):
            with cols[idx]:
                avg_confidence = np.mean(disease_confidence[disease_name]) * 100
                st.metric(
                    label=disease_name,
                    value=count,
                    delta=f"{avg_confidence:.1f}% confidence",
                    delta_color="normal"
                )
        
        # Detailed detection list
        with st.expander("📋 View Detailed Detections"):
            for idx, (disease_name, confidences) in enumerate(disease_confidence.items(), 1):
                st.write(f"**{idx}. {disease_name}**")
                for conf_idx, conf in enumerate(confidences, 1):
                    st.write(f"   • Instance {conf_idx}: {conf*100:.2f}% confidence")
    else:
        st.markdown(f'<div class="info-box"><strong>✨ No diseases detected</strong> - Your plant appears to be healthy!</div>', unsafe_allow_html=True)
    
    # Download option
    st.markdown('<p class="section-header">💾 Download Results</p>', unsafe_allow_html=True)
    
    result_image_pil = Image.fromarray(result_rgb)
    col1, col2 = st.columns(2)
    
    with col1:
        # Convert to bytes for download
        from io import BytesIO
        img_bytes = BytesIO()
        result_image_pil.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        st.download_button(
            label="📥 Download Detection Image (PNG)",
            data=img_bytes,
            file_name="detection_result.png",
            mime="image/png"
        )
    
    with col2:
        st.info("💡 Share the results with agricultural experts for professional advice")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #999; font-size: 0.9rem;">
    <p>🌍 Plant Disease Detection System | Powered by YOLOv8 | Version 1.0</p>
    <p>For best results, use high-quality, well-lit images of affected plant areas</p>
</div>
""", unsafe_allow_html=True)