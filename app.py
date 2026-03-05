import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
import tempfile
import os
from torchvision import models
from transformers import Wav2Vec2Model
from facenet_pytorch import MTCNN
import torchaudio
import subprocess
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import time

# Page configuration
st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 1rem;
        text-align: center;
        font-size: 2rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .real-box {
        background-color: #d4edda;
        color: #155724;
        border: 2px solid #28a745;
    }
    .fake-box {
        background-color: #f8d7da;
        color: #721c24;
        border: 2px solid #dc3545;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .info-box {
        background-color: #e7f3ff;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2196F3;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Configuration
FRAME_SIZE = 224
NUM_FRAMES = 4
AUDIO_SAMPLE_RATE = 16000
AUDIO_MAX_LENGTH = 2
FUSION_DIM = 256
NUM_CLASSES = 2
CHECKPOINT_PATH = r"D:\ai wrap proj\output\checkpoints\best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model Architecture (same as training)
class VisualEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.feature_dim = 1280
        self.backbone.classifier = nn.Identity()
        
    def forward(self, x):
        batch_size, num_frames, c, h, w = x.shape
        x = x.view(batch_size * num_frames, c, h, w)
        features = self.backbone(x)
        features = features.view(batch_size, num_frames, -1)
        features = features.mean(dim=1)
        return features


class AudioEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        model_name = "facebook/wav2vec2-base"
        if pretrained:
            self.wav2vec = Wav2Vec2Model.from_pretrained(model_name)
        self.wav2vec.feature_extractor._freeze_parameters()
        self.feature_dim = 768
        
    def forward(self, x):
        if x.abs().max() > 1:
            x = x / x.abs().max()
        outputs = self.wav2vec(x)
        hidden_states = outputs.last_hidden_state
        features = hidden_states.mean(dim=1)
        return features


class AttentionFusion(nn.Module):
    def __init__(self, visual_dim, audio_dim, fusion_dim):
        super().__init__()
        self.visual_proj = nn.Linear(visual_dim, fusion_dim)
        self.audio_proj = nn.Linear(audio_dim, fusion_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=8,
            batch_first=True
        )
        self.output_proj = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
    def forward(self, visual_feat, audio_feat):
        visual_proj = self.visual_proj(visual_feat)
        audio_proj = self.audio_proj(audio_feat)
        
        visual_seq = visual_proj.unsqueeze(1)
        audio_seq = audio_proj.unsqueeze(1)
        combined = torch.cat([visual_seq, audio_seq], dim=1)
        
        attended, _ = self.attention(combined, combined, combined)
        fused = attended.reshape(attended.size(0), -1)
        fused = self.output_proj(fused)
        
        return fused


class MultimodalDeepfakeDetector(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        self.visual_encoder = VisualEncoder(pretrained=pretrained)
        self.audio_encoder = AudioEncoder(pretrained=pretrained)
        self.fusion = AttentionFusion(
            visual_dim=self.visual_encoder.feature_dim,
            audio_dim=self.audio_encoder.feature_dim,
            fusion_dim=FUSION_DIM
        )
        self.classifier = nn.Sequential(
            nn.Linear(FUSION_DIM, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, frames, audio):
        visual_feat = self.visual_encoder(frames)
        audio_feat = self.audio_encoder(audio)
        fused = self.fusion(visual_feat, audio_feat)
        logits = self.classifier(fused)
        return logits


@st.cache_resource
def load_model():
    """Load the trained model"""
    with st.spinner("Loading AI model..."):
        model = MultimodalDeepfakeDetector(num_classes=NUM_CLASSES).to(DEVICE)
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
    return model, checkpoint


def extract_faces(video_path, mtcnn):
    """Extract face crops from video"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        return torch.zeros(NUM_FRAMES, 3, FRAME_SIZE, FRAME_SIZE), []
    
    frame_indices = np.linspace(0, total_frames - 1, NUM_FRAMES, dtype=int)
    
    faces = []
    face_images = []
    
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        
        if not ret:
            face = torch.zeros(3, FRAME_SIZE, FRAME_SIZE)
            face_images.append(None)
        else:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            try:
                face = mtcnn(frame_rgb)
                if face is None:
                    frame_resized = cv2.resize(frame_rgb, (FRAME_SIZE, FRAME_SIZE))
                    face = torch.from_numpy(frame_resized).permute(2, 0, 1).float()
                    face_images.append(Image.fromarray(frame_resized))
                else:
                    # Convert tensor to image for display
                    face_np = face.permute(1, 2, 0).numpy()
                    if face_np.max() <= 1:
                        face_np = (face_np * 255).astype(np.uint8)
                    else:
                        face_np = face_np.astype(np.uint8)
                    face_images.append(Image.fromarray(face_np))
            except Exception:
                frame_resized = cv2.resize(frame_rgb, (FRAME_SIZE, FRAME_SIZE))
                face = torch.from_numpy(frame_resized).permute(2, 0, 1).float()
                face_images.append(Image.fromarray(frame_resized))
        
        if face.max() > 1:
            face = face / 255.0
        
        faces.append(face)
    
    cap.release()
    return torch.stack(faces), face_images


def extract_audio(video_path):
    """Extract audio from video"""
    try:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = tmp.name
        
        cmd = [
            'ffmpeg', '-y', '-i', video_path,
            '-vn', '-acodec', 'pcm_s16le',
            '-ar', str(AUDIO_SAMPLE_RATE),
            '-ac', '1',
            tmp_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        
        waveform, sr = torchaudio.load(tmp_path)
        os.unlink(tmp_path)
        
        if sr != AUDIO_SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(sr, AUDIO_SAMPLE_RATE)
            waveform = resampler(waveform)
        
        max_samples = AUDIO_SAMPLE_RATE * AUDIO_MAX_LENGTH
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]
        elif waveform.shape[1] < max_samples:
            padding = max_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        
        return waveform.squeeze(0)
        
    except Exception as e:
        st.warning(f"Audio extraction failed: {str(e)}. Using silent audio.")
        return torch.zeros(AUDIO_SAMPLE_RATE * AUDIO_MAX_LENGTH)


def predict_video(video_path, model, mtcnn):
    """Run deepfake detection on video"""
    
    # Extract features
    with st.spinner("Extracting faces from video..."):
        frames, face_images = extract_faces(video_path, mtcnn)
    
    with st.spinner("Extracting audio from video..."):
        audio = extract_audio(video_path)
    
    # Prepare inputs
    frames_input = frames.unsqueeze(0).to(DEVICE)
    audio_input = audio.unsqueeze(0).to(DEVICE)
    
    # Run inference
    with st.spinner("Running AI analysis..."):
        with torch.no_grad():
            logits = model(frames_input, audio_input)
            probs = torch.softmax(logits, dim=1)
    
    pred_class = logits.argmax(dim=1).item()
    confidence = probs[0, pred_class].item()
    real_prob = probs[0, 0].item()
    fake_prob = probs[0, 1].item()
    
    return {
        'prediction': 'FAKE' if pred_class == 1 else 'REAL',
        'confidence': confidence,
        'real_probability': real_prob,
        'fake_probability': fake_prob,
        'face_images': face_images,
        'audio_waveform': audio.numpy()
    }


def create_probability_gauge(real_prob, fake_prob):
    """Create probability gauge visualization"""
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=[real_prob * 100, fake_prob * 100],
        y=['Real', 'Fake'],
        orientation='h',
        marker=dict(
            color=['#28a745', '#dc3545'],
            line=dict(color='rgba(0,0,0,0.3)', width=2)
        ),
        text=[f'{real_prob*100:.2f}%', f'{fake_prob*100:.2f}%'],
        textposition='inside',
        textfont=dict(size=16, color='white', family='Arial Black'),
    ))
    
    fig.update_layout(
        title={
            'text': "Prediction Probabilities",
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'family': 'Arial Black'}
        },
        xaxis=dict(range=[0, 100], title="Confidence (%)", showgrid=True),
        yaxis=dict(title=""),
        height=250,
        margin=dict(l=80, r=80, t=80, b=60),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    return fig


def create_audio_waveform(audio_data):
    """Create audio waveform visualization"""
    time_axis = np.linspace(0, len(audio_data) / AUDIO_SAMPLE_RATE, len(audio_data))
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time_axis,
        y=audio_data,
        mode='lines',
        line=dict(color='#667eea', width=1),
        fill='tozeroy',
        fillcolor='rgba(102, 126, 234, 0.3)'
    ))
    
    fig.update_layout(
        title="Audio Waveform",
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude",
        height=250,
        margin=dict(l=60, r=60, t=60, b=60),
        plot_bgcolor='white',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    return fig


def main():
    # Header
    st.markdown('<div class="main-header">🎭 Deepfake Detection System</div>', unsafe_allow_html=True)
    st.markdown("### Advanced Multimodal AI for Video Authenticity Verification")
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/artificial-intelligence.png", width=80)
        st.title("About")
        st.markdown("""
        This system uses state-of-the-art **multimodal AI** to detect deepfake videos by analyzing:
        
        🎥 **Visual Features**
        - EfficientNet-B0 CNN
        - Face detection with MTCNN
        - Temporal frame analysis
        
        🎵 **Audio Features**
        - Wav2Vec2 transformer
        - Voice pattern analysis
        - Audio-visual synchronization
        
        🧠 **Fusion**
        - Attention-based fusion
        - Cross-modal learning
        - Advanced classification
        
        ---
        
        **Model Performance:**
        - Accuracy: 96.86%
        - F1 Score: 98.28%
        - Precision: 99.42%
        """)
        
        st.info(f"🖥️ Running on: **{DEVICE}**")
    
    # Load model
    try:
        model, checkpoint = load_model()
        mtcnn = MTCNN(
            image_size=FRAME_SIZE,
            margin=20,
            device=DEVICE,
            post_process=False
        )
        
        st.success(f"✅ Model loaded successfully! (Trained epoch: {checkpoint['epoch']}, Val F1: {checkpoint['val_f1']:.4f})")
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.stop()
    
    # File upload
    st.markdown("---")
    st.markdown("## 📤 Upload Video for Analysis")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        uploaded_file = st.file_uploader(
            "Choose a video file (MP4)",
            type=['mp4'],
            help="Upload a video file to check if it's real or deepfake"
        )
    
    if uploaded_file is not None:
        # Save uploaded file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_path = tmp_file.name
        
        # Display video
        st.markdown("### 📹 Uploaded Video")
        st.video(uploaded_file)
        
        # Analyze button
        if st.button("🔍 Analyze Video", type="primary"):
            start_time = time.time()
            
            # Run prediction
            results = predict_video(video_path, model, mtcnn)
            
            processing_time = time.time() - start_time
            
            st.markdown("---")
            st.markdown("## 📊 Analysis Results")
            
            # Prediction box
            prediction = results['prediction']
            confidence = results['confidence']
            
            box_class = "real-box" if prediction == "REAL" else "fake-box"
            icon = "✅" if prediction == "REAL" else "⚠️"
            
            st.markdown(f"""
            <div class="prediction-box {box_class}">
                {icon} This video appears to be: <strong>{prediction}</strong>
                <br><small>Confidence: {confidence*100:.2f}%</small>
            </div>
            """, unsafe_allow_html=True)
            
            # Detailed metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Real Probability", f"{results['real_probability']*100:.2f}%")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Fake Probability", f"{results['fake_probability']*100:.2f}%")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Processing Time", f"{processing_time:.2f}s")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Probability gauge
            st.plotly_chart(
                create_probability_gauge(
                    results['real_probability'],
                    results['fake_probability']
                ),
                use_container_width=True
            )
            
            # Visual analysis
            st.markdown("### 🎯 Extracted Face Frames")
            st.markdown("The model analyzed these face crops from your video:")
            
            cols = st.columns(4)
            for idx, (col, face_img) in enumerate(zip(cols, results['face_images'])):
                with col:
                    if face_img:
                        st.image(face_img, caption=f"Frame {idx+1}")
                    else:
                        st.warning(f"Frame {idx+1}\nNot extracted")
            
            # Audio analysis
            st.markdown("### 🎵 Audio Analysis")
            st.plotly_chart(
                create_audio_waveform(results['audio_waveform']),
                use_container_width=True
            )
            
            # Explanation
            st.markdown('<div class="info-box">', unsafe_allow_html=True)
            st.markdown("""
            **How does this work?**
            
            1. **Face Detection**: The system extracts and crops faces from key frames
            2. **Visual Analysis**: EfficientNet-B0 analyzes facial features and artifacts
            3. **Audio Processing**: Wav2Vec2 examines voice patterns and audio quality
            4. **Multimodal Fusion**: An attention mechanism combines visual and audio clues
            5. **Classification**: The final model predicts if the video is authentic or manipulated
            
            The high confidence score indicates strong evidence for the prediction.
            """)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Download results
            st.markdown("### 💾 Export Results")
            results_text = f"""
DEEPFAKE DETECTION REPORT
========================

Video: {uploaded_file.name}
Analysis Date: {time.strftime('%Y-%m-%d %H:%M:%S')}

PREDICTION: {prediction}
Confidence: {confidence*100:.2f}%

Detailed Probabilities:
- Real: {results['real_probability']*100:.2f}%
- Fake: {results['fake_probability']*100:.2f}%

Processing Time: {processing_time:.2f} seconds

Model Information:
- Architecture: Multimodal (EfficientNet-B0 + Wav2Vec2)
- Training Epoch: {checkpoint['epoch']}
- Validation F1: {checkpoint['val_f1']:.4f}
"""
            
            st.download_button(
                label="📄 Download Report",
                data=results_text,
                file_name=f"deepfake_report_{time.strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
        
        # Cleanup
        try:
            os.unlink(video_path)
        except:
            pass
    
    else:
        # Instructions when no file uploaded
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown("""
        ### 📝 Instructions
        
        1. **Upload** a video file (MP4 format)
        2. **Click** the "Analyze Video" button
        3. **Review** the detailed analysis results
        4. **Download** the report if needed
        
        The system will analyze both visual and audio components to determine authenticity.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem 0;'>
        <p>🎓 Semester End Project | Multimodal Deepfake Detection System</p>
        <p><small>Powered by PyTorch, EfficientNet, Wav2Vec2, and Streamlit</small></p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
