
import streamlit as st
import cv2
import time
import pandas as pd
import mediapipe as mp
from ultralytics import YOLO
from datetime import datetime
import os

# INITIALIZATION & MODEL LOADING 

st.set_page_config(page_title="AI Smart Study Monitor", layout="wide")
st.title("AI Smart Study Monitoring System")

@st.cache_resource
def load_models():
    # Load YOLOv8s
    yolo = YOLO("yolov8s.pt")

    # Load Face Mesh model to track facial landmarks and eye movement.
    mp_mesh = mp.solutions.face_mesh.FaceMesh(
        refine_landmarks=True, 
        max_num_faces=1, 
        min_detection_confidence=0.5
    )
    return yolo, mp_mesh

model, face_mesh = load_models()

# SIDEBAR SETTINGS 

st.sidebar.header("Session Settings")
duration = st.sidebar.slider("Session Duration (seconds)", 10, 60, 30)
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.3, 0.9, 0.5, 0.05)

if st.button(f"Start {duration}s Monitoring Session"):
    video = cv2.VideoCapture(0)
    frame_placeholder = st.empty()
    
    # Session Variables
    start_time = time.time()
    stats = {"total": 0, "focused": 0, "drowsy": 0}
    distractions = set()
    study_aids = set()

    while time.time() - start_time < duration:
        suc, frame = video.read()
        if not suc:
            st.error("Camera access failed.")
            break
        
        stats["total"] += 1
        h, w, c = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 1. BEHAVIORAL ANALYSIS (MediaPipe)
        mesh_results = face_mesh.process(rgb_frame)
        if mesh_results.multi_face_landmarks:
            landmarks = mesh_results.multi_face_landmarks[0].landmark
            
            # FOCUS CALCULATION 
            # Landmark 1(nose center / bridge area) used to estimate face direction.
            #  If the nose is within the center 30% of the screen,The student is assumed to be looking forward (focused).
          

            nose = landmarks[1]
            if 0.35 < nose.x < 0.65:
                stats["focused"] += 1
                cv2.putText(frame, "FOCUSED", (30, 40), 0, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "LOOKING AWAY", (30, 40), 0, 1, (0, 0, 255), 2)
            
            
            # DROWSINESS CALCULATION 
            # Right eye(upper eyelid and lower eyelid)
            #to measure the vertical distance between the eyelids to detect whether the eye is open or closed.
            right_eye = abs(landmarks[159].y - landmarks[145].y)

            # Left eye
            left_eye = abs(landmarks[386].y - landmarks[374].y)

            # Average eye opening
            ear = (right_eye + left_eye) / 2

            # Detect drowsiness
            if ear < 0.012:
                stats["drowsy"] += 1
                cv2.putText(frame, "DROWSY", (30, 80), 0, 1, (0, 0, 255), 2)

        # 2. CONTEXTUAL ANALYSIS (YOLOv8)
        # Using the user-defined confidence to filter out 'False Positives'
        yolo_results = model(frame, verbose=False, conf=conf_threshold)
        
        for r in yolo_results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = model.names[cls]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # CATEGORY: STUDY AIDS (Book, Laptop) 
                if label in ["book", "laptop"]:
                    study_aids.add(label)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, "Study Aid", (x1, y1-10), 0, 0.5, (0, 255, 0), 2)

                # CATEGORY: PHONE 
                elif label == "cell phone":
                    center_x = (x1 + x2) / 2
                    # If phone is in center 40% of frame = Study Tool
                    if (0.3 * w) < center_x < (0.7 * w):
                        study_aids.add("Phone (Study Aid)")
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    else:
                        distractions.add("Phone (Distraction)")
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

                #  CATEGORY: DISTRACTIONS 
                # List of objects to completely ignore 
                ignore = ["person", "chair", "potted plant", "cat", "dog"]
                if label not in ignore and label not in ["book", "laptop", "cell phone"]:
                    distractions.add(label)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

        # Show live feed
        frame_placeholder.image(frame, channels="BGR")

    video.release()

    #  FINAL ANALYTICS & CSV LOGGING 
    st.divider()
    if stats["total"] > 0:
        focus_score = int((stats["focused"] / stats["total"]) * 100)
        drowsy_rate = int((stats["drowsy"] / stats["total"]) * 100)
        
        m1, m2, m3 = st.columns(3)
        m1.metric("Overall Focus", f"{focus_score}%")
        m2.metric("Drowsiness Rate", f"{drowsy_rate}%")
        m3.metric("Objects Logged", len(study_aids) + len(distractions))

        c1, c2 = st.columns(2)
        with c1:
            st.write("### Study Tools Used")
            st.write(", ".join(study_aids) if study_aids else "None")
        with c2:
            st.write("### Distractions")
            st.write(", ".join(distractions) if distractions else "None")

        # LOGGING TO CSV (saved to csv file)
        entry= {
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Focus_Score": focus_score,
            "Drowsy_Rate": drowsy_rate,
            "Distractions": str(list(distractions)),
            "Study_Aids": str(list(study_aids))
        }
        df = pd.DataFrame([entry])
        file_name = "study_performance_logs.csv"
        df.to_csv(file_name, mode='a', index=False, header=not os.path.exists(file_name))
        st.success(f" Session results saved to {file_name}")