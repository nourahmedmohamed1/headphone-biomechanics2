import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import math
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# UI Configuration
st.set_page_config(page_title="Headphone Weight & Neck Biomechanics", layout="wide")

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Biomechanics Calculations
def calculate_stress_multiplier(angle):
    """
    Simulates the Hansraj 'Text Neck' progression.
    0 deg = 12 lbs
    15 deg = 27 lbs
    30 deg = 40 lbs
    45 deg = 49 lbs
    60 deg = 60 lbs
    """
    if angle <= 0:
        stress = 12
    elif angle <= 15:
        stress = 12 + (27 - 12) * (angle / 15)
    elif angle <= 30:
        stress = 27 + (40 - 27) * ((angle - 15) / 15)
    elif angle <= 45:
        stress = 40 + (49 - 40) * ((angle - 30) / 15)
    elif angle <= 60:
        stress = 49 + (60 - 49) * ((angle - 45) / 15)
    else:
        # Cap or extrapolate extrapolate
        stress = 60 + (angle - 60) * ((60 - 49) / 15)
    return stress / 12.0

def calculate_angle(ear, shoulder, width, height, is_webcam=False):
    """
    Calculates the forward head angle relative to the vertical axis.
    """
    dx = abs(ear.x - shoulder.x) * width
    dy = abs(ear.y - shoulder.y) * height
    # Angle from vertical
    angle = math.degrees(math.atan2(dx, dy))
    return angle

def get_risk_level(angle):
    if angle < 15:
        return "Low", (0, 255, 0) # Green BGR
    elif angle < 30:
        return "Medium", (0, 165, 255) # Orange BGR
    else:
        return "High", (0, 0, 255) # Red BGR

def process_frame(image, headphone_weight_g=0):
    headphone_weight_lbs = headphone_weight_g * 0.00220462
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    h, w, _ = image.shape
    info = {}
    
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        
        # We rely on ear and shoulder for proximal Tragus and C7 locations.
        left_ear = landmarks[mp_pose.PoseLandmark.LEFT_EAR.value]
        right_ear = landmarks[mp_pose.PoseLandmark.RIGHT_EAR.value]
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        
        # Pick the side with better visibility
        if left_ear.visibility > right_ear.visibility:
            ear = left_ear
            shoulder = left_shoulder
        else:
            ear = right_ear
            shoulder = right_shoulder
            
        if ear.visibility > 0.5 and shoulder.visibility > 0.5:
            angle = calculate_angle(ear, shoulder, w, h)
            multiplier = calculate_stress_multiplier(angle)
            
            # Base head weight is ~12 lbs
            total_weight_lbs = 12 + headphone_weight_lbs
            effective_stress = total_weight_lbs * multiplier
            
            # Draw lines
            ear_pt = (int(ear.x * w), int(ear.y * h))
            shoulder_pt = (int(shoulder.x * w), int(shoulder.y * h))
            
            # Draw vertical reference line from C7
            vertical_pt = (int(shoulder.x * w), int(shoulder.y * h) - int(100 * (h/480)))
            
            # Overlay geometry
            cv2.line(image, shoulder_pt, ear_pt, (0, 255, 255), 3) # Vector line (Yellow)
            cv2.line(image, shoulder_pt, vertical_pt, (255, 0, 0), 2) # Vertical standard (Blue)
            
            cv2.circle(image, ear_pt, 6, (0, 0, 255), -1)
            cv2.circle(image, shoulder_pt, 6, (0, 0, 255), -1)
            
            info = {"angle": angle, "stress": effective_stress}
            
            risk, color = get_risk_level(angle)
            # Display text overlays
            cv2.putText(image, f"Angle: {angle:.1f} deg", (20, 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(image, f"Neck Stress: {effective_stress:.1f} lbs", (20, 80), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(image, f"Risk: {risk}", (20, 120), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2)
            
    return image, info

# WebRTC Video Processor
class PostureVideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.headphone_weight_g = 0
        
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        processed_img, _ = process_frame(img, self.headphone_weight_g)
        return av.VideoFrame.from_ndarray(processed_img, format="bgr24")

# UI Configuration (Moved to top)

st.sidebar.title("🎧 Navigation")
menu = st.sidebar.radio("Select Mode", ["Welcome & Guide", "Live Simulation", "Upload Video/Pic"])

st.sidebar.markdown("---")
st.sidebar.header("Configuration")
hp_weight = st.sidebar.slider("Additional Headphone Weight (grams)", min_value=10, max_value=500, value=250, step=10)
st.sidebar.caption("Simulate standard consumer to heavy audiophile headphones.")

if menu == "Welcome & Guide":
    st.title("Headphone Weight & Neck Biomechanics")
    st.markdown("""
    ### Welcome to the Biomechanics Simulator!
    
    This application simulates the physical stress placed on your cervical spine (neck) when wearing heavy headphones alongside a forward head posture.
    
    **The Science:**
    - An average human head weighs **10-12 lbs** in a neutral (0°) position.
    - As the head tilts forward, gravitational torque multiplies the effective stress on the neck.
    - At a **60° tilt**, the cervical spine experiences roughly **60 lbs** of stress!
    - Heavy headphones (e.g., 250g-500g Audiophile or Gaming models) exacerbate this stress significantly because the added weight is multiplied by the forward head angle.
    
    ### How to Use the Prototype:
    1. **Live Simulation**: Select 'Live Simulation' in the sidebar to use your webcam. Position yourself side-on to the camera to measure the Craniovertebral Angle.
    2. **Upload Video/Pic**: Upload an existing side-profile picture for offline analysis.
    3. **Adjust Weight**: Use the slider on the left to simulate different headphone weights dynamically.
    """)

elif menu == "Live Simulation":
    st.title("📸 Live Posture Simulation")
    st.markdown("Please position your camera so you are viewed from a side-on (profile) angle. Make sure your shoulder and ear are visible.")
    
    # Live Webcam Streamer
    ctx = webrtc_streamer(
        key="biomechanics",
        video_processor_factory=PostureVideoProcessor,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        }
    )
    
    if ctx.video_processor:
        # pass the slider state into the processor
        ctx.video_processor.headphone_weight_g = hp_weight

elif menu == "Upload Video/Pic":
    st.title("📁 Offline Image Analysis")
    
    uploaded_file = st.file_uploader("Upload an image (side profile)", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        
        if img is not None:
            # Process Frame
            processed_img, info = process_frame(img, hp_weight)
            
            # Dashboard Layout
            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(processed_img, channels="BGR", use_container_width=True)
                
            with col2:
                st.subheader("Biomechanics Dashboard")
                if "angle" in info:
                    risk, _ = get_risk_level(info["angle"])
                    
                    st.metric("Forward Head Angle", f"{info['angle']:.1f}°")
                    
                    base_stress = 12.0
                    delta_stress = info['stress'] - base_stress
                    st.metric("Effective Neck Stress", f"{info['stress']:.1f} lbs", delta=f"+{delta_stress:.1f} lbs vs neutral", delta_color="inverse")
                    
                    st.markdown("---")
                    st.markdown(f"### Risk Level: **{risk}**")
                    if risk == "Low":
                        st.success("Perfect posture! Your neck is bearing appropriate weight.")
                    elif risk == "Medium":
                        st.warning("Moderate forward tilt. Neck muscles are working harder than they should.")
                    else:
                        st.error("Severe forward head posture! Long-term exposure may lead to pain, muscle fatigue, and injury.")
                else:
                    st.warning("Could not clearly detect the Ear and Shoulder landmarks. Please upload a clear side-profile.")
