# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if _os.path.basename(_os.path.dirname(_os.path.abspath(__file__))) == 'tools' else _os.path.dirname(_os.path.abspath(__file__)))
import core._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import streamlit as st
import os
import time
import psutil

st.error("⚠️ WARNING: You are running the OLD Streamlit interface.")
st.info("Please close this and run 'chromanator_gui.py' or 'run_chromanator.bat' for the new native Desktop App.")

from core.config import PROFILES, Profile
from core.engine import AnalysisEngine
from utils_ui import select_video_file, select_folder

st.set_page_config(page_title="Chromanator", layout="wide", page_icon="🎨")

# Custom CSS for "Professional" feel
st.markdown("""
<style>
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; }
    .reportview-container { background: #0e1117; }
    div[data-testid="stMetricValue"] { font-size: 1.2rem; }
</style>
""", unsafe_allow_html=True)

st.title("🎨 Chromanator")

# --- Session State ---
if 'selected_video' not in st.session_state: st.session_state.selected_video = None
if 'output_dir' not in st.session_state: st.session_state.output_dir = os.path.join(os.getcwd(), "outputs")
if 'is_running' not in st.session_state: st.session_state.is_running = False

# --- Helper: System Monitor ---
def get_system_stats():
    cpu = psutil.cpu_percent(interval=None)
    mem = psutil.virtual_memory().percent
    # GPU check is complex without nvml, assuming simple CPU/RAM for now
    # If torch is loaded, we could ask torch.cuda.memory_allocated()
    return cpu, mem

# --- Sidebar: Configuration & Monitor ---
with st.sidebar:
    st.header("⚙️ Settings")
    
    # 1. Profile Selection
    profile_name = st.selectbox("Operation Mode", list(PROFILES.keys()), index=0)
    
    # LOAD PROFILE
    # We copy it so modifying Custom doesn't break the original template in memory
    import copy
    current_profile = copy.deepcopy(PROFILES[profile_name])
    
    # 2. Custom Controls (Only if Custom is selected)
    if profile_name == "Custom":
        st.subheader("🛠️ Processing Params")
        pc = current_profile.processing
        
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            pc.saliency_backend = st.selectbox("Saliency Backend", ["u2net", "spectral_residual"], index=0 if pc.saliency_backend=="u2net" else 1)
            pc.cut_sensitivity = st.slider("Scene Sensitivity", 1, 100, pc.cut_sensitivity, help="Higher = More scenes")
            pc.palette_k = st.slider("Palette Size", 3, 16, pc.palette_k)
        
        with col_p2:
            pc.saliency_roi_percent = st.slider("ROI %", 5, 100, pc.saliency_roi_percent)
            pc.min_scene_duration = st.slider("Min Scene (s)", 0.5, 10.0, pc.min_scene_duration)
            pc.max_resolution = st.selectbox("Analysis Res", [360, 480, 720, 1080], index=2)

        st.subheader("⚖️ Weighting Model")
        w_c1, w_c2 = st.columns(2)
        with w_c1:
            pc.weight_center = st.checkbox("Center Bias", pc.weight_center)
            pc.weight_contrast = st.checkbox("Contrast", pc.weight_contrast)
        with w_c2:
            pc.weight_chroma = st.checkbox("Chroma", pc.weight_chroma)
            pc.weight_motion = st.checkbox("Motion (Slow)", pc.weight_motion)

        st.subheader("📂 Outputs")
        oc = current_profile.outputs
        oc.export_methodology = st.checkbox("Methodology Grid", oc.export_methodology)
        oc.export_overlays = st.checkbox("Debug Overlays", oc.export_overlays)
        oc.export_txt = st.checkbox("Text Reports", oc.export_txt)
    else:
        st.info(f"**{profile_name}:** {current_profile.description}")
        with st.expander("View Parameters (Read-Only)"):
            st.write(current_profile.processing)
    
    st.divider()
    
    # 3. System Monitor Placeholder
    st.header("💻 System Monitor")
    monitor_cpu = st.progress(0, text="CPU Usage")
    monitor_ram = st.progress(0, text="RAM Usage")
    monitor_text = st.empty()

# --- Main Area ---
c1, c2 = st.columns([2, 1])
with c1:
    st.subheader("1. Input")
    if st.button("📂 Select Video", use_container_width=True):
        f = select_video_file()
        if f: st.session_state.selected_video = f
    if st.session_state.selected_video:
        st.code(os.path.basename(st.session_state.selected_video))

with c2:
    st.subheader("2. Output")
    if st.button("📂 Target Folder", use_container_width=True):
        d = select_folder()
        if d: st.session_state.output_dir = d
    st.code(os.path.basename(st.session_state.output_dir))

# --- Execution & Progress ---
start_btn = st.button("▶ START ANALYSIS", type="primary", disabled=st.session_state.is_running or not st.session_state.selected_video)

if start_btn:
    st.session_state.is_running = True
    
    # Progress UI
    st.divider()
    status_header = st.empty()
    main_bar = st.progress(0)
    
    m1, m2, m3, m4 = st.columns(4)
    metric_scene = m1.empty()
    metric_eta = m2.empty()
    metric_fps = m3.empty()
    metric_stage = m4.empty()

    # Engine Init
    # We must patch the PROFILES map temporarily or pass the custom profile object directly.
    # The current Engine takes a profile NAME. We should probably update Engine to accept an object too, 
    # but for now we'll monkey-patch the config dict.
    PROFILES["Custom"] = current_profile
    
    engine = AnalysisEngine(profile_name, st.session_state.output_dir)
    
    start_time = time.time()
    # Mutable holder: this code runs at module level (Streamlit), where
    # `nonlocal` is a SyntaxError — the previous version crashed on import.
    last_update = [time.time()]

    def update_ui_callback(pct, msg):
        # Update Progress
        main_bar.progress(pct)
        status_header.markdown(f"### {msg}")

        # Update Metrics (every 0.5s to save UI redraws)
        now = time.time()
        if now - last_update[0] > 0.5:
            # System Stats
            cpu, mem = get_system_stats()
            monitor_cpu.progress(cpu/100.0, text=f"CPU: {cpu}%")
            monitor_ram.progress(mem/100.0, text=f"RAM: {mem}%")
            
            # ETA
            elapsed = now - start_time
            if pct > 0.01:
                total_est = elapsed / pct
                rem = total_est - elapsed
                metric_eta.metric("ETA", f"{int(rem//60)}m {int(rem%60)}s")
            
            last_update[0] = now

    try:
        res = engine.process_video(st.session_state.selected_video, progress_callback=update_ui_callback)
        st.success(f"Done! Processed {res['scenes']} scenes.")
        st.balloons()
    except Exception as e:
        st.error(f"Failed: {e}")
        st.exception(e)
    finally:
        st.session_state.is_running = False
