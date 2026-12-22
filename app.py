import streamlit as st
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import tempfile
import subprocess
from pathlib import Path
from ultralytics import YOLO

st.set_page_config(page_title="RunVision AI", page_icon="🏃", layout="wide")
st.title("RunVision AI")
st.caption("Running form and movement analysis")

@st.cache_resource
def load_model():
    return YOLO("yolo11n-pose.pt")

def angle(a, b, c):
    u, v = a-b, c-b
    den = np.linalg.norm(u)*np.linalg.norm(v)
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/den,-1,1)))) if den > 1e-6 else np.nan

JOINTS = {"left_knee": (11,13,15), "right_knee": (12,14,16),
          "left_elbow": (5,7,9), "right_elbow": (6,8,10)}
EDGES = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]

def analyse(path, folder, blur):
    model = load_model()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not cap.isOpened() or fps <= 0 or min(w,h) < 2:
        cap.release()
        raise ValueError("Invalid video")
    raw, out = folder/"raw.mp4", folder/"analysis.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w,h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Video writer unavailable")
    records = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            result = model.predict(frame, conf=0.4, verbose=False)[0]
            row = {"time_s": len(records)/fps, **{k: np.nan for k in JOINTS}}
            if result.boxes is not None and len(result.boxes):
                boxes = result.boxes.xyxy.cpu().numpy()
                if blur:
                    for x1,y1,x2,y2 in boxes.astype(int):
                        x1,x2 = max(0,x1),min(w,x2)
                        y1,y2 = max(0,y1),min(h,y2)
                        bottom = y1+int((y2-y1)*0.3)
                        if x2>x1 and bottom>y1:
                            frame[y1:bottom,x1:x2] = cv2.GaussianBlur(frame[y1:bottom,x1:x2],(51,51),0)
                idx = int(np.argmax((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])))
                if result.keypoints is not None and result.keypoints.conf is not None:
                    p = result.keypoints.xy[idx].cpu().numpy()
                    conf = result.keypoints.conf[idx].cpu().numpy()
                    for a,b in EDGES:
                        if min(conf[a],conf[b]) > 0.5:
                            cv2.line(frame,tuple(p[a].astype(int)),tuple(p[b].astype(int)),(0,255,255),2)
                    for name,(a,b,c) in JOINTS.items():
                        if min(conf[a],conf[b],conf[c]) > 0.5:
                            row[name] = angle(p[a],p[b],p[c])
            cv2.putText(frame, f"RunVision | {row['time_s']:.2f}s", (10,25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,(0,255,255),2)
            writer.write(frame)
            records.append(row)
    finally:
        cap.release()
        writer.release()
    if not records:
        raise ValueError("No frames decoded")
    subprocess.run(["ffmpeg","-y","-loglevel","error","-i",str(raw),"-vf","pad=ceil(iw/2)*2:ceil(ih/2)*2","-c:v","libx264","-pix_fmt","yuv420p","-an",str(out)],check=True)
    return pd.DataFrame(records), out, len(records)/fps

video = st.file_uploader("Upload running video", type=["mp4"])
blur = st.checkbox("Blur detected head regions", value=True)
distance = st.number_input("Known distance in clip (metres; 0 if unknown)", min_value=0.0)
if video is not None and st.button("Analyse video"):
    folder = Path(tempfile.mkdtemp())
    path = folder/"input.mp4"
    path.write_bytes(video.getvalue())
    try:
        with st.spinner("Analysing frames..."):
            df, out, duration = analyse(path, folder, blur)
        st.session_state["result"] = (df, str(out), duration, distance)
    except Exception as e:
        st.error(str(e))
if "result" in st.session_state:
    df, out, duration, distance = st.session_state["result"]
    st.subheader("Performance dashboard")
    a,b,c = st.columns(3)
    a.metric("Duration",f"{duration:.2f} s")
    b.metric("Frames",len(df))
    c.metric("Average speed",f"{distance/duration*3.6:.2f} km/h" if distance else "Unknown")
    st.video(out)
    st.caption("Review all frames before sharing: head blurring can miss people. Angles are 2D estimates.")
    st.plotly_chart(px.line(df,x="time_s",y=list(JOINTS),title="Joint angles"))
    st.dataframe(df.describe().T)
    st.download_button("Download metrics CSV",df.to_csv(index=False),"metrics.csv","text/csv")
    st.download_button("Download analysed video",Path(out).read_bytes(),"analysis.mp4","video/mp4")
