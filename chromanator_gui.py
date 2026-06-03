import sys
import os
import time
import psutil
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QComboBox, QProgressBar, 
    QTabWidget, QCheckBox, QSpinBox, QGroupBox, 
    QTextEdit, QSplitter, QFrame, QStatusBar
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QFont, QColor, QPalette

import qdarktheme

# GPU Stats
try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False

import glob

# Import Core Logic
from core.config import PROFILES, Profile
from core.engine import AnalysisEngine
from tools.youtube_runner import process_youtube_video
from tools.visualize_thesis import visualize_thesis_data, generate_thesis_visualizations
from tools.art_module import create_art_gallery
from tools.compare_visuals import generate_comparison


MODERN_STUDIO_STYLESHEET = """
QMainWindow {
    background: #0b0f17;
}
QWidget {
    color: #edf2ff;
    font-size: 13px;
}
QFrame[card="true"], QGroupBox {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #121826, stop:1 #0f1523);
    border: 1px solid #233046;
    border-radius: 18px;
}
QGroupBox {
    margin-top: 12px;
    padding-top: 10px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 16px;
    padding: 0 8px;
    color: #dbe7ff;
}
QLabel#BrandTitle {
    font-size: 28px;
    font-weight: 700;
    color: #f8fbff;
}
QLabel#HeroTitle {
    font-size: 26px;
    font-weight: 700;
    color: #f8fbff;
}
QLabel#HeroEyebrow {
    color: #7dd3fc;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}
QLabel#CardTitle {
    font-size: 16px;
    font-weight: 650;
    color: #f8fbff;
}
QLabel[role="subtitle"] {
    color: #96a5bf;
    line-height: 1.4;
}
QLabel[role="chip"] {
    background: rgba(124, 211, 252, 0.10);
    border: 1px solid rgba(124, 211, 252, 0.22);
    border-radius: 14px;
    padding: 7px 12px;
    color: #d7ecff;
    font-size: 12px;
    font-weight: 600;
}
QLabel[role="path"] {
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 9px 12px;
    color: #d7e0f0;
}
QLabel[role="muted-path"] {
    background: rgba(148, 163, 184, 0.05);
    border: 1px dashed rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 9px 12px;
    color: #7f8da6;
}
QTabWidget::pane {
    border: none;
}
QTabBar::tab {
    background: rgba(19, 26, 38, 0.95);
    border: 1px solid #233046;
    border-bottom: none;
    color: #a9b7ce;
    min-height: 40px;
    min-width: 132px;
    padding: 8px 16px;
    margin-right: 8px;
    border-top-left-radius: 14px;
    border-top-right-radius: 14px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #182235, stop:1 #111a2c);
    color: #f4f8ff;
}
QTabBar::tab:hover:!selected {
    background: rgba(31, 41, 59, 0.95);
    color: #dbe7ff;
}
QPushButton {
    background: #161f2e;
    border: 1px solid #2a3950;
    border-radius: 12px;
    padding: 10px 16px;
    font-weight: 600;
    color: #eef4ff;
}
QPushButton:hover {
    background: #1b2638;
    border-color: #3d5675;
}
QPushButton:pressed {
    background: #101826;
}
QPushButton[variant="primary"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3b82f6, stop:1 #2563eb);
    border-color: #3b82f6;
    color: #ffffff;
}
QPushButton[variant="success"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #16a34a, stop:1 #15803d);
    border-color: #22c55e;
    color: #ffffff;
}
QPushButton[variant="warning"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #f97316, stop:1 #ea580c);
    border-color: #fb923c;
    color: #ffffff;
}
QPushButton[variant="danger"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #ef4444, stop:1 #dc2626);
    border-color: #f87171;
    color: #ffffff;
}
QPushButton[variant="accent"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8b5cf6, stop:1 #7c3aed);
    border-color: #a78bfa;
    color: #ffffff;
}
QPushButton:disabled {
    background: #111827;
    border-color: #1f2937;
    color: #6b7280;
}
QComboBox, QSpinBox, QTextEdit {
    background: #0e1523;
    border: 1px solid #233046;
    border-radius: 12px;
    padding: 8px 12px;
    selection-background-color: #2563eb;
}
QComboBox:focus, QSpinBox:focus, QTextEdit:focus {
    border-color: #4f8cff;
}
QComboBox::drop-down {
    border: none;
    width: 26px;
}
QCheckBox {
    spacing: 10px;
    color: #dce6f8;
}
QCheckBox::indicator {
    width: 18px;
    height: 18px;
    border-radius: 6px;
    border: 1px solid #41536f;
    background: #0d1420;
}
QCheckBox::indicator:checked {
    background: #2563eb;
    border-color: #60a5fa;
}
QProgressBar {
    background: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    text-align: center;
    color: #eff5ff;
}
QProgressBar::chunk {
    border-radius: 9px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #38bdf8, stop:1 #3b82f6);
}
QProgressBar#CpuBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #38bdf8, stop:1 #0ea5e9);
}
QProgressBar#RamBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #a78bfa, stop:1 #8b5cf6);
}
QProgressBar#GpuBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #fb7185, stop:1 #ef4444);
}
QTextEdit#LogConsole {
    background: #090e17;
    border: 1px solid #202a3c;
    border-radius: 14px;
    padding: 10px;
    font-family: Consolas, 'Courier New', monospace;
    color: #d8e4fb;
}
QStatusBar {
    background: #0d131f;
    color: #b7c6dd;
    border-top: 1px solid #1d2737;
}
"""

# ==============================================================================
# WORKER THREADS
# ==============================================================================
class ThesisVisualsWorker(QThread):
    finished_signal = pyqtSignal(str)
    
    def __init__(self, analysis_dir, second_dir=None):
        super().__init__()
        self.analysis_dir = analysis_dir
        self.second_dir = second_dir
        
    def run(self):
        try:
            msg = generate_thesis_visualizations(self.analysis_dir, self.second_dir)
            self.finished_signal.emit(msg)
        except Exception as e:
            import traceback
            self.finished_signal.emit(f"Error: {e}\n{traceback.format_exc()}")

class ArtWorker(QThread):
    finished_signal = pyqtSignal(str)
    
    def __init__(self, analysis_dir):
        super().__init__()
        self.analysis_dir = analysis_dir
        
    def run(self):
        try:
            result = create_art_gallery(self.analysis_dir)
            self.finished_signal.emit(f"Art Generated in {os.path.basename(result['output_dir'])}")
        except Exception as e:
            import traceback
            self.finished_signal.emit(f"Error: {e}\n{traceback.format_exc()}")

class YouTubeWorker(QThread):
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, url, profile_name, output_dir):
        super().__init__()
        self.url = url
        self.profile_name = profile_name
        self.output_dir = output_dir

    def run(self):
        try:
            def cb(pct, msg):
                self.progress_signal.emit(int(pct * 100), msg)
            
            process_youtube_video(self.url, self.output_dir, self.profile_name, progress_callback=cb)
            self.finished_signal.emit({"status": "completed"})
        except Exception as e:
            import traceback
            self.error_signal.emit(f"{str(e)}\n{traceback.format_exc()}")

class BatchWorker(QThread):
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, input_dir, output_dir, profile_name):
        super().__init__()
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.profile_name = profile_name
        self.stop_requested = False

    def run(self):
        try:
            # Find videos
            exts = ['*.mp4', '*.mkv', '*.mov', '*.avi']
            files = []
            for ext in exts:
                files.extend(glob.glob(os.path.join(self.input_dir, "**", ext), recursive=True))
            files = sorted(list(set(files)))
            
            total_files = len(files)
            if total_files == 0:
                self.error_signal.emit("No videos found in input directory.")
                return

            engine = AnalysisEngine(self.profile_name, self.output_dir)
            success = 0
            failed = 0
            
            for idx, vid_path in enumerate(files):
                if self.stop_requested: break
                
                vid_name = os.path.basename(vid_path)
                self.progress_signal.emit(0, f"Processing [{idx+1}/{total_files}]: {vid_name}")
                
                try:
                    def cb(pct, msg):
                        # Show file progress, but main bar updates per file in loop
                        # Ideally we show sub-progress. For now just emit message.
                        pass
                        
                    engine.process_video(vid_path, progress_callback=cb)
                    success += 1
                except Exception as e:
                    failed += 1
                    print(f"Failed {vid_name}: {e}")
                
                # Update overall progress
                overall_pct = int(((idx + 1) / total_files) * 100)
                self.progress_signal.emit(overall_pct, f"Completed {idx+1}/{total_files} videos")

            self.finished_signal.emit({"scenes": total_files, "success": success, "failed": failed})
        except Exception as e:
            self.error_signal.emit(str(e))

class ComparisonWorker(QThread):
    finished_signal = pyqtSignal(str)
    
    def __init__(self, folder_a, folder_b, output_dir):
        super().__init__()
        self.folder_a = folder_a
        self.folder_b = folder_b
        self.output_dir = output_dir
        
    def run(self):
        try:
            res_dir = generate_comparison(self.folder_a, self.folder_b, output_dir=self.output_dir)
            if res_dir:
                self.finished_signal.emit(f"Comparison Generated in {os.path.basename(res_dir)}!")
            else:
                self.finished_signal.emit("Error: Missing data for comparison.")
        except Exception as e:
            import traceback
            self.finished_signal.emit(f"Error: {e}\n{traceback.format_exc()}")

class ThesisWorker(QThread):
    finished_signal = pyqtSignal(str)
    
    def __init__(self, csv_path, out_dir, folder_a=None, folder_b=None):
        super().__init__()
        self.csv_path = csv_path
        self.out_dir = out_dir
        self.folder_a = folder_a
        self.folder_b = folder_b
        
    def run(self):
        try:
            visualize_thesis_data(self.csv_path, self.out_dir, self.folder_a, self.folder_b)
            self.finished_signal.emit("Comparison Charts Generated!")
        except Exception as e:
            self.finished_signal.emit(f"Error: {e}")

class AnalysisWorker(QThread):
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, profile_name, video_path, output_dir, custom_profile_obj=None):
        super().__init__()
        self.profile_name = profile_name
        self.video_path = video_path
        self.output_dir = output_dir
        self.custom_profile_obj = custom_profile_obj

    def run(self):
        try:
            if self.profile_name == "Custom" and self.custom_profile_obj:
                PROFILES["Custom"] = self.custom_profile_obj

            engine = AnalysisEngine(self.profile_name, self.output_dir)

            def cb(pct, msg):
                self.progress_signal.emit(int(pct * 100), msg)

            ext = os.path.splitext(self.video_path)[1].lower()
            if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                result = engine.process_image(self.video_path, progress_callback=cb)
            else:
                result = engine.process_video(self.video_path, progress_callback=cb)
            
            self.finished_signal.emit(result)
        except Exception as e:
            import traceback
            self.error_signal.emit(f"{str(e)}\n{traceback.format_exc()}")

# ==============================================================================
# MODERN MAIN WINDOW
# ==============================================================================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Chromanator Studio")
        self.resize(1420, 920)
        self.setMinimumSize(1240, 820)
        
        # Init GPU
        self.gpu_handle = None
        if HAS_NVML:
            try:
                pynvml.nvmlInit()
                self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except:
                self.gpu_handle = None

        self.video_path = None
        self.output_dir = os.path.join(os.getcwd(), "outputs")
        self.worker = None

        self.setup_ui()
        
        # Monitor Timer
        self.sys_timer = QTimer()
        self.sys_timer.timeout.connect(self.update_system_stats)
        self.sys_timer.start(1000)

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(22, 22, 22, 22)
        main_layout.setSpacing(22)

        # ================= LEFT SIDEBAR (Controls) =================
        sidebar = QWidget()
        sidebar.setFixedWidth(360)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(16)

        # 1. PROFILE SELECTOR
        grp_mode = QGroupBox("Workflow Profile")
        v_mode = QVBoxLayout()
        
        self.combo_profile = QComboBox()
        self.combo_profile.addItems(list(PROFILES.keys()))
        self.combo_profile.currentTextChanged.connect(self.on_profile_change)
        
        self.lbl_desc = QLabel("Description...")
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setProperty("role", "subtitle")
        
        v_mode.addWidget(self.combo_profile)
        v_mode.addWidget(self.lbl_desc)
        grp_mode.setLayout(v_mode)
        side_layout.addWidget(grp_mode)

        # 2. CUSTOM SETTINGS (Stacked Widget logic via Tabs)
        self.tabs_custom = QTabWidget()
        self.tabs_custom.setVisible(False)
        self.tabs_custom.setDocumentMode(True)
        
        # Tab: Core
        t_core = QWidget()
        f_core = QVBoxLayout()
        
        h_res = QHBoxLayout()
        h_res.addWidget(QLabel("Analysis Res:"))
        self.spin_res = QComboBox()
        self.spin_res.addItems(["360", "480", "720", "1080"])
        self.spin_res.setCurrentIndex(2) 
        h_res.addWidget(self.spin_res)
        f_core.addLayout(h_res)

        h_sens = QHBoxLayout()
        h_sens.addWidget(QLabel("Cut Sensitivity:"))
        self.spin_sens = QSpinBox()
        self.spin_sens.setRange(1, 100); self.spin_sens.setValue(30)
        h_sens.addWidget(self.spin_sens)
        f_core.addLayout(h_sens)
        
        h_pal = QHBoxLayout()
        h_pal.addWidget(QLabel("Palette Size (K):"))
        self.spin_pal_k = QSpinBox()
        self.spin_pal_k.setRange(2, 32); self.spin_pal_k.setValue(10)
        h_pal.addWidget(self.spin_pal_k)
        f_core.addLayout(h_pal)

        self.chk_hud = QCheckBox("Remove Game HUD")
        f_core.addWidget(self.chk_hud)

        h_speed = QHBoxLayout()
        h_speed.addWidget(QLabel("Analysis Speed:"))
        self.combo_speed = QComboBox()
        self.combo_speed.addItems(["1x", "2x", "5x", "10x", "20x", "50x"])
        h_speed.addWidget(self.combo_speed)
        f_core.addLayout(h_speed)

        t_core.setLayout(f_core)
        self.tabs_custom.addTab(t_core, "Core")

        # Tab: Weights
        t_w = QWidget()
        f_w = QVBoxLayout()
        
        h_sal = QHBoxLayout()
        h_sal.addWidget(QLabel("Saliency Backend:"))
        self.combo_sal = QComboBox()
        self.combo_sal.addItems(["u2net", "spectral_residual"])
        h_sal.addWidget(self.combo_sal)
        f_w.addLayout(h_sal)

        h_roi = QHBoxLayout()
        h_roi.addWidget(QLabel("ROI Threshold %:"))
        self.spin_roi = QSpinBox()
        self.spin_roi.setRange(1, 100); self.spin_roi.setValue(25)
        h_roi.addWidget(self.spin_roi)
        f_w.addLayout(h_roi)

        self.chk_center = QCheckBox("Center Bias"); self.chk_center.setChecked(True)
        self.chk_contrast = QCheckBox("Contrast"); self.chk_contrast.setChecked(True)
        self.chk_chroma = QCheckBox("Chroma"); self.chk_chroma.setChecked(True)
        self.chk_motion = QCheckBox("Motion (Slow)")
        f_w.addWidget(self.chk_center)
        f_w.addWidget(self.chk_contrast)
        f_w.addWidget(self.chk_chroma)
        f_w.addWidget(self.chk_motion)
        t_w.setLayout(f_w)
        self.tabs_custom.addTab(t_w, "Model")

        # Tab: Outputs
        t_out = QWidget()
        f_out = QVBoxLayout()
        self.chk_out_frames = QCheckBox("Keyframes"); self.chk_out_frames.setChecked(True)
        self.chk_out_scenes = QCheckBox("Scene Palettes"); self.chk_out_scenes.setChecked(True)
        self.chk_out_bc_sal = QCheckBox("Barcode: Saliency"); self.chk_out_bc_sal.setChecked(True)
        self.chk_out_bc_dom = QCheckBox("Barcode: Dominant"); self.chk_out_bc_dom.setChecked(True)
        self.chk_out_csv = QCheckBox("Data (CSV)"); self.chk_out_csv.setChecked(True)
        self.chk_out_txt = QCheckBox("Report (TXT)"); self.chk_out_txt.setChecked(False)
        self.chk_out_color_script = QCheckBox("Color Script (Full-Length)"); self.chk_out_color_script.setChecked(True)
        
        f_out.addWidget(self.chk_out_frames)
        f_out.addWidget(self.chk_out_scenes)
        f_out.addWidget(self.chk_out_bc_sal)
        f_out.addWidget(self.chk_out_bc_dom)
        f_out.addWidget(self.chk_out_csv)
        f_out.addWidget(self.chk_out_txt)
        f_out.addWidget(self.chk_out_color_script)

        t_out.setLayout(f_out)
        self.tabs_custom.addTab(t_out, "Outputs")
        
        side_layout.addWidget(self.tabs_custom)

        side_layout.addStretch()

        # 3. SYSTEM MONITOR
        grp_mon = QGroupBox("System Resources")
        v_mon = QVBoxLayout()
        
        # CPU
        self.lbl_cpu = QLabel("CPU")
        self.bar_cpu = QProgressBar()
        self.bar_cpu.setObjectName("CpuBar")
        self.bar_cpu.setFixedHeight(10)
        self.bar_cpu.setTextVisible(False)
        
        # RAM
        self.lbl_ram = QLabel("RAM")
        self.bar_ram = QProgressBar()
        self.bar_ram.setObjectName("RamBar")
        self.bar_ram.setFixedHeight(10)
        self.bar_ram.setTextVisible(False)
        
        # GPU
        self.lbl_gpu = QLabel("GPU")
        self.bar_gpu = QProgressBar()
        self.bar_gpu.setObjectName("GpuBar")
        self.bar_gpu.setFixedHeight(10)
        self.bar_gpu.setTextVisible(False)
        
        v_mon.addWidget(self.lbl_cpu); v_mon.addWidget(self.bar_cpu)
        v_mon.addWidget(self.lbl_ram); v_mon.addWidget(self.bar_ram)
        v_mon.addWidget(self.lbl_gpu); v_mon.addWidget(self.bar_gpu)
        
        grp_mon.setLayout(v_mon)
        side_layout.addWidget(grp_mon)

        main_layout.addWidget(sidebar)

        # ================= RIGHT PANEL (Content) =================
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(18)

        self.lbl_workspace_eyebrow = QLabel("Studio Workspace")
        self.lbl_workspace_eyebrow.setObjectName("HeroEyebrow")
        self.lbl_workspace_title = QLabel("Analyze footage, compare datasets, and turn color fingerprints into art.")
        self.lbl_workspace_title.setObjectName("HeroTitle")
        self.lbl_workspace_desc = QLabel("Chromanator now groups every workflow into a cleaner studio layout so you can move from analysis to presentation without leaving the app.")
        self.lbl_workspace_desc.setWordWrap(True)
        self.lbl_workspace_desc.setProperty("role", "subtitle")
        content_layout.addWidget(self.lbl_workspace_eyebrow)
        content_layout.addWidget(self.lbl_workspace_title)
        content_layout.addWidget(self.lbl_workspace_desc)

        # TABS
        self.tabs_main = QTabWidget()
        self.tabs_main.setDocumentMode(True)
        
        # --- TAB 1: SINGLE ANALYSIS ---
        tab_single = QWidget()
        l_single = QVBoxLayout(tab_single)
        l_single.setSpacing(16)
        
        card_files = QFrame()
        card_files.setProperty("card", True)
        l_files = QVBoxLayout(card_files)
        l_files.setContentsMargins(20, 18, 20, 18)
        l_files.setSpacing(14)
        
        l_files.addWidget(QLabel("<b>Input Media (Video/Image)</b>"))
        h_inp = QHBoxLayout()
        self.btn_vid = QPushButton("📂 Browse...")
        self.btn_vid.setFixedWidth(100)
        self.btn_vid.clicked.connect(self.select_video)
        self.btn_vid.setText("Browse Media")
        self.btn_vid.setProperty("variant", "primary")
        self.btn_vid.setFixedWidth(132)
        self.lbl_vid_path = QLabel("No file selected")
        self.lbl_vid_path.setStyleSheet("")
        self.lbl_vid_path.setWordWrap(True)
        self.lbl_vid_path.setProperty("role", "muted-path")
        h_inp.addWidget(self.btn_vid)
        h_inp.addWidget(self.lbl_vid_path)
        l_files.addLayout(h_inp)
        
        l_files.addSpacing(10)
        
        l_files.addWidget(QLabel("<b>Output Location</b>"))
        h_out = QHBoxLayout()
        self.btn_out = QPushButton("📂 Browse...")
        self.btn_out.setFixedWidth(100)
        self.btn_out.clicked.connect(self.select_folder)
        self.btn_out.setText("Choose Folder")
        self.btn_out.setProperty("variant", "primary")
        self.btn_out.setFixedWidth(132)
        self.lbl_out_path = QLabel(self.output_dir)
        self.lbl_out_path.setStyleSheet("")
        self.lbl_out_path.setWordWrap(True)
        self.lbl_out_path.setProperty("role", "path")
        h_out.addWidget(self.btn_out)
        h_out.addWidget(self.lbl_out_path)
        l_files.addLayout(h_out)
        
        l_single.addWidget(card_files)
        
        # Action Bar for Single
        self.btn_run = QPushButton("▶ RUN ANALYSIS")
        self.btn_run.setFixedHeight(45)
        self.btn_run.setStyleSheet("background-color: #27ae60; color: white; font-weight: bold; font-size: 14px; border-radius: 4px;")
        self.btn_run.clicked.connect(self.start_run)
        self.btn_run.setText("Run Analysis")
        self.btn_run.setProperty("variant", "success")
        self.btn_run.setFixedHeight(50)
        self.btn_run.setStyleSheet("")
        l_single.addWidget(self.btn_run)
        l_single.addStretch()
        
        self.tabs_main.addTab(tab_single, "Single File")

        # --- TAB 2: BATCH ---
        tab_batch = QWidget()
        l_batch = QVBoxLayout(tab_batch)
        
        card_batch = QFrame()
        card_batch.setStyleSheet("background-color: #25262b; border-radius: 8px; border: 1px solid #3d3d3d;")
        lb_layout = QVBoxLayout(card_batch)
        
        lb_layout.addWidget(QLabel("<b>Input Directory (Recursive Scan)</b>"))
        h_b_in = QHBoxLayout()
        self.btn_batch_in = QPushButton("📂 Select Folder...")
        self.btn_batch_in.clicked.connect(self.select_batch_input)
        self.btn_batch_in.setText("Select Folder")
        self.btn_batch_in.setProperty("variant", "primary")
        self.lbl_batch_in = QLabel("None")
        self.lbl_batch_in.setWordWrap(True)
        self.lbl_batch_in.setProperty("role", "muted-path")
        h_b_in.addWidget(self.btn_batch_in)
        h_b_in.addWidget(self.lbl_batch_in)
        lb_layout.addLayout(h_b_in)
        
        lb_layout.addWidget(QLabel("<b>Output Directory</b>"))
        h_b_out = QHBoxLayout()
        self.btn_batch_out = QPushButton("📂 Select Folder...")
        self.btn_batch_out.clicked.connect(self.select_folder) # Reuse output dir
        self.btn_batch_out.setText("Use Output Folder")
        self.btn_batch_out.setProperty("variant", "primary")
        self.lbl_batch_out = QLabel("Same as Global Output") # Dynamic update?
        self.lbl_batch_out.setWordWrap(True)
        self.lbl_batch_out.setProperty("role", "path")
        h_b_out.addWidget(self.btn_batch_out)
        h_b_out.addWidget(self.lbl_batch_out)
        lb_layout.addLayout(h_b_out)

        l_batch.addWidget(card_batch)
        
        self.btn_run_batch = QPushButton("▶ RUN BATCH")
        self.btn_run_batch.setFixedHeight(45)
        self.btn_run_batch.setStyleSheet("background-color: #d35400; color: white; font-weight: bold;")
        self.btn_run_batch.clicked.connect(self.start_batch)
        self.btn_run_batch.setText("Run Batch")
        self.btn_run_batch.setProperty("variant", "warning")
        self.btn_run_batch.setFixedHeight(50)
        self.btn_run_batch.setStyleSheet("")
        l_batch.addWidget(self.btn_run_batch)
        l_batch.addStretch()
        
        self.tabs_main.addTab(tab_batch, "Batch Mode")

        # --- TAB 3: YOUTUBE ---
        tab_yt = QWidget()
        l_yt = QVBoxLayout(tab_yt)
        l_yt.setSpacing(16)
        
        l_yt.addWidget(QLabel("<b>YouTube URL</b>"))
        self.txt_yt_url = QTextEdit()
        self.txt_yt_url.setFixedHeight(40)
        self.txt_yt_url.setPlaceholderText("Paste https://www.youtube.com/watch?v=... here")
        self.txt_yt_url.setFixedHeight(64)
        l_yt.addWidget(self.txt_yt_url)
        
        self.btn_run_yt = QPushButton("▶ DOWNLOAD & ANALYZE")
        self.btn_run_yt.setFixedHeight(45)
        self.btn_run_yt.setStyleSheet("background-color: #c0392b; color: white; font-weight: bold;")
        self.btn_run_yt.clicked.connect(self.start_yt)
        self.btn_run_yt.setText("Download and Analyze")
        self.btn_run_yt.setProperty("variant", "danger")
        self.btn_run_yt.setFixedHeight(50)
        self.btn_run_yt.setStyleSheet("")
        l_yt.addWidget(self.btn_run_yt)
        l_yt.addStretch()
        
        self.tabs_main.addTab(tab_yt, "YouTube")

        # --- TAB 4: RESEARCH TOOLS ---
        tab_tools = QWidget()
        l_tools = QVBoxLayout(tab_tools)
        
        # Compare Tool
        grp_cmp = QGroupBox("Research Comparison")
        l_cmp = QVBoxLayout()
        
        h_ca = QHBoxLayout()
        self.btn_fa = QPushButton("Select Folder A (e.g. Movies)")
        self.lbl_fa = QLabel("None")
        self.btn_fa.clicked.connect(lambda: self.select_folder_generic(self.lbl_fa))
        self.btn_fa.setText("Select Folder A")
        self.btn_fa.setProperty("variant", "primary")
        self.lbl_fa.setWordWrap(True)
        self.lbl_fa.setProperty("role", "muted-path")
        h_ca.addWidget(self.btn_fa); h_ca.addWidget(self.lbl_fa)
        
        h_cb = QHBoxLayout()
        self.btn_fb = QPushButton("Select Folder B (e.g. Games)")
        self.lbl_fb = QLabel("None")
        self.btn_fb.clicked.connect(lambda: self.select_folder_generic(self.lbl_fb))
        self.btn_fb.setText("Select Folder B")
        self.btn_fb.setProperty("variant", "primary")
        self.lbl_fb.setWordWrap(True)
        self.lbl_fb.setProperty("role", "muted-path")
        h_cb.addWidget(self.btn_fb); h_cb.addWidget(self.lbl_fb)
        
        self.btn_run_cmp = QPushButton("📊 Generate Comparison Charts")
        self.btn_run_cmp.clicked.connect(self.start_compare)
        self.btn_run_cmp.setText("Generate Comparison Charts")
        self.btn_run_cmp.setProperty("variant", "primary")
        
        l_cmp.addLayout(h_ca); l_cmp.addLayout(h_cb); l_cmp.addWidget(self.btn_run_cmp)
        grp_cmp.setLayout(l_cmp)
        l_tools.addWidget(grp_cmp)
        l_tools.addStretch()
        
        self.tabs_main.addTab(tab_tools, "Research Tools")

        # --- TAB: THESIS VISUALS ---
        tab_thesis = QWidget()
        l_thesis = QVBoxLayout(tab_thesis)
        l_thesis.setSpacing(16)
        
        l_thesis.addWidget(QLabel("<b>Thesis Information Design Visualizations</b>"))
        l_thesis.addWidget(QLabel("<i>Select an analysis output folder (e.g. outputs/VideoName)</i>"))
        
        h_th = QHBoxLayout()
        self.btn_select_analysis = QPushButton("📂 Primary Dataset")
        self.lbl_analysis_path = QLabel("None selected")
        self.btn_select_analysis.clicked.connect(self.select_analysis_folder)
        self.btn_select_analysis.setText("Primary Dataset")
        self.btn_select_analysis.setProperty("variant", "primary")
        self.lbl_analysis_path.setWordWrap(True)
        self.lbl_analysis_path.setProperty("role", "muted-path")
        h_th.addWidget(self.btn_select_analysis)
        h_th.addWidget(self.lbl_analysis_path)
        l_thesis.addLayout(h_th)
        
        h_th2 = QHBoxLayout()
        self.btn_select_analysis2 = QPushButton("📂 Secondary Dataset (Optional)")
        self.lbl_analysis_path2 = QLabel("None selected")
        self.btn_select_analysis2.clicked.connect(lambda: self.select_folder_generic(self.lbl_analysis_path2))
        self.btn_select_analysis2.setText("Secondary Dataset")
        self.btn_select_analysis2.setProperty("variant", "primary")
        self.lbl_analysis_path2.setWordWrap(True)
        self.lbl_analysis_path2.setProperty("role", "muted-path")
        h_th2.addWidget(self.btn_select_analysis2)
        h_th2.addWidget(self.lbl_analysis_path2)
        l_thesis.addLayout(h_th2)
        
        self.btn_run_thesis_vis = QPushButton("🎨 GENERATE THESIS VISUALS")
        self.btn_run_thesis_vis.setFixedHeight(45)
        self.btn_run_thesis_vis.setStyleSheet("background-color: #2980b9; color: white; font-weight: bold;")
        self.btn_run_thesis_vis.clicked.connect(self.start_thesis_visuals)
        self.btn_run_thesis_vis.setText("Generate Thesis Visuals")
        self.btn_run_thesis_vis.setProperty("variant", "primary")
        self.btn_run_thesis_vis.setFixedHeight(50)
        self.btn_run_thesis_vis.setStyleSheet("")
        l_thesis.addWidget(self.btn_run_thesis_vis)
        l_thesis.addStretch()
        
        self.tabs_main.addTab(tab_thesis, "Thesis Visuals")

        # --- TAB 5: SOCIAL MEDIA ---
        tab_social = QWidget()
        l_soc = QVBoxLayout(tab_social)
        
        l_soc.addWidget(QLabel("<b>Generate Instagram/Twitter Cards</b>"))
        
        # Video Selector
        h_vs = QHBoxLayout()
        self.combo_soc_vid = QComboBox()
        self.btn_refresh_soc = QPushButton("🔄")
        self.btn_refresh_soc.setFixedWidth(30)
        self.btn_refresh_soc.clicked.connect(self.refresh_social_videos)
        self.btn_refresh_soc.setText("Refresh")
        self.btn_refresh_soc.setProperty("variant", "primary")
        self.btn_refresh_soc.setFixedWidth(84)
        h_vs.addWidget(QLabel("Video:"))
        h_vs.addWidget(self.combo_soc_vid)
        h_vs.addWidget(self.btn_refresh_soc)
        l_soc.addLayout(h_vs)
        
        # Mode
        h_md = QHBoxLayout()
        self.combo_soc_mode = QComboBox()
        self.combo_soc_mode.addItems(["global", "scene"])
        self.combo_soc_mode.currentTextChanged.connect(self.toggle_scene_spin)
        h_md.addWidget(QLabel("Mode:"))
        h_md.addWidget(self.combo_soc_mode)
        l_soc.addLayout(h_md)
        
        # Scene Index
        h_si = QHBoxLayout()
        self.lbl_soc_idx = QLabel("Scene Index:")
        self.spin_soc_idx = QSpinBox()
        self.spin_soc_idx.setRange(0, 9999)
        self.spin_soc_idx.setEnabled(False) # Default global
        h_si.addWidget(self.lbl_soc_idx)
        h_si.addWidget(self.spin_soc_idx)
        l_soc.addLayout(h_si)
        
        self.btn_gen_card = QPushButton("✨ Create Social Card")
        self.btn_gen_card.setFixedHeight(45)
        self.btn_gen_card.setStyleSheet("background-color: #8e44ad; color: white; font-weight: bold;")
        self.btn_gen_card.clicked.connect(self.start_social_card)
        self.btn_gen_card.setText("Create Social Card")
        self.btn_gen_card.setProperty("variant", "accent")
        self.btn_gen_card.setFixedHeight(50)
        self.btn_gen_card.setStyleSheet("")
        l_soc.addWidget(self.btn_gen_card)
        l_soc.addStretch()
        
        self.tabs_main.addTab(tab_social, "Social Media")

        tab_art = QWidget()
        l_art = QVBoxLayout(tab_art)
        l_art.setSpacing(16)
        l_art.addWidget(QLabel("<b>Create gallery-style artworks from an analyzed video folder</b>"))
        l_art.addWidget(QLabel("<i>The Art module creates multiple original pieces from the analysis data and saves them into an Art folder inside the selected dataset.</i>"))

        h_art = QHBoxLayout()
        self.btn_select_art = QPushButton("Select Analysis Folder")
        self.lbl_art_path = QLabel("None selected")
        self.btn_select_art.clicked.connect(lambda: self.select_folder_generic(self.lbl_art_path))
        self.btn_select_art.setProperty("variant", "primary")
        self.lbl_art_path.setWordWrap(True)
        self.lbl_art_path.setProperty("role", "muted-path")
        h_art.addWidget(self.btn_select_art)
        h_art.addWidget(self.lbl_art_path)
        l_art.addLayout(h_art)

        self.btn_gen_art = QPushButton("Generate Art Collection")
        self.btn_gen_art.setFixedHeight(45)
        self.btn_gen_art.setStyleSheet("background-color: #8e44ad; color: white; font-weight: bold;")
        self.btn_gen_art.clicked.connect(self.start_art_generation)
        self.btn_gen_art.setProperty("variant", "accent")
        self.btn_gen_art.setFixedHeight(52)
        self.btn_gen_art.setStyleSheet("")
        l_art.addWidget(self.btn_gen_art)
        l_art.addStretch()

        art_index = self.tabs_main.addTab(tab_art, "Art")
        social_index = self.tabs_main.indexOf(tab_social)
        if social_index != -1:
            self.tabs_main.removeTab(social_index)
            if art_index > social_index:
                art_index -= 1
        self.tabs_main.setCurrentIndex(art_index)

        content_layout.addWidget(self.tabs_main)

        # 2. LOG WINDOW (Shared)
        self.log_box = QTextEdit()
        self.log_box.setObjectName("LogConsole")
        self.log_box.setReadOnly(True)
        self.log_box.setFixedHeight(170)
        self.log_box.setStyleSheet("")
        content_layout.addWidget(self.log_box)

        # 3. GLOBAL PROGRESS
        self.lbl_progress_hint = QLabel("Idle. Pick a workflow and the session feed will keep you updated while Chromanator works.")
        self.lbl_progress_hint.setWordWrap(True)
        self.lbl_progress_hint.setProperty("role", "subtitle")
        content_layout.addWidget(self.lbl_progress_hint)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setFixedHeight(34)
        content_layout.addWidget(self.progress_bar)

        main_layout.addWidget(content)

        
        # STATUS BAR
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Initial Logic
        self.on_profile_change(self.combo_profile.currentText())

    # --- Logic ---
    def log(self, msg):
        self.log_box.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def update_system_stats(self):
        # CPU
        cpu = psutil.cpu_percent()
        mem = psutil.virtual_memory().percent
        self.bar_cpu.setValue(int(cpu))
        self.lbl_cpu.setText(f"CPU: {int(cpu)}%")
        
        self.bar_ram.setValue(int(mem))
        self.lbl_ram.setText(f"RAM: {int(mem)}%")
        
        # GPU
        if HAS_NVML and self.gpu_handle:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle)
                self.bar_gpu.setValue(util.gpu)
                self.lbl_gpu.setText(f"GPU: {util.gpu}%")
            except:
                self.lbl_gpu.setText("GPU Err")
        else:
            self.lbl_gpu.setText("GPU N/A")
            self.bar_gpu.setValue(0)

    def on_profile_change(self, text):
        if text in PROFILES:
            self.lbl_desc.setText(PROFILES[text].description)
            self.tabs_custom.setVisible(text == "Custom")
            self.lbl_progress_hint.setText(f"Active workflow: {text}. Choose a tab and Chromanator will guide the next step.")

    def select_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Media", "", "Media (*.mp4 *.mov *.mkv *.avi *.jpg *.png *.jpeg)")
        if path:
            self.video_path = path
            self.lbl_vid_path.setText(os.path.basename(path))
            self.lbl_vid_path.setStyleSheet("")
            self.lbl_workspace_desc.setText(f"Source ready: {os.path.basename(path)}. You can analyze it directly or move into Art, Research, or Thesis Visuals next.")
            self.log(f"Target Media: {path}")

    def select_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output")
        if path:
            self.output_dir = path
            self.lbl_out_path.setText(path)
            self.lbl_out_path.setStyleSheet("")
            self.lbl_batch_out.setText(path)
            self.lbl_batch_out.setStyleSheet("")
            self.log(f"Target Folder: {path}")

    def start_run(self):
        if not self.video_path:
            self.log("❌ Error: Select a video first.")
            return

        self.btn_run.setEnabled(False)
        self.log(f"Starting {self.combo_profile.currentText()} Analysis...")
        self.progress_bar.setValue(0)
        self.lbl_progress_hint.setText("Analysis in progress. The session feed and status bar will update as processing moves through the pipeline.")
        self.run_start_time = time.time()
        
        # Config Custom
        custom_obj = None
        if self.combo_profile.currentText() == "Custom":
            import copy
            custom_obj = copy.deepcopy(PROFILES["Custom"])
            pc = custom_obj.processing
            pc.max_resolution = int(self.spin_res.currentText())
            pc.cut_sensitivity = self.spin_sens.value()
            pc.palette_k = self.spin_pal_k.value()
            pc.detect_hud = self.chk_hud.isChecked()
            pc.speed_multiplier = float(self.combo_speed.currentText().replace("x", ""))
            
            pc.saliency_backend = self.combo_sal.currentText()
            pc.saliency_roi_percent = self.spin_roi.value()
            pc.weight_center = self.chk_center.isChecked()
            pc.weight_contrast = self.chk_contrast.isChecked()
            pc.weight_chroma = self.chk_chroma.isChecked()
            pc.weight_motion = self.chk_motion.isChecked()

            oc = custom_obj.outputs
            oc.export_frames = self.chk_out_frames.isChecked()
            oc.export_scene_palettes = self.chk_out_scenes.isChecked()
            oc.export_barcode_saliency = self.chk_out_bc_sal.isChecked()
            oc.export_barcode_dominant = self.chk_out_bc_dom.isChecked()
            oc.export_csv = self.chk_out_csv.isChecked()
            oc.export_txt = self.chk_out_txt.isChecked()
            oc.export_color_script = self.chk_out_color_script.isChecked()
            
            # If ONLY stacked barcode is requested, we can disable some folders to stay minimal
            if not any([oc.export_frames, oc.export_scene_palettes, oc.export_csv, oc.export_color_script]):
                oc.save_data_vis = False
                oc.save_reports = False

        self.worker = AnalysisWorker(self.combo_profile.currentText(), self.video_path, self.output_dir, custom_obj)
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    # --- NEW METHODS ---
    def select_batch_input(self):
        path = QFileDialog.getExistingDirectory(self, "Select Root Folder for Batch")
        if path:
            self.lbl_batch_in.setText(path)
            self.lbl_batch_in.setStyleSheet("")
            self.log(f"Batch Input: {path}")

    def select_folder_generic(self, label_widget):
        path = QFileDialog.getExistingDirectory(self, "Select Folder")
        if path:
            label_widget.setText(path)
            label_widget.setStyleSheet("")

    def start_batch(self):
        inp = self.lbl_batch_in.text()
        if inp == "None" or not os.path.exists(inp):
            self.log("❌ Select a valid input folder.")
            return
        
        self.btn_run_batch.setEnabled(False)
        self.log(f"Starting Batch Analysis ({self.combo_profile.currentText()})...")
        self.lbl_progress_hint.setText("Batch processing started. Chromanator will report progress file by file.")
        self.worker = BatchWorker(inp, self.output_dir, self.combo_profile.currentText())
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.finished_signal.connect(self.on_batch_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    def start_yt(self):
        url = self.txt_yt_url.toPlainText().strip()
        if not url:
            self.log("❌ Enter a YouTube URL.")
            return
            
        self.btn_run_yt.setEnabled(False)
        self.log(f"Downloading & Analyzing: {url}")
        self.lbl_progress_hint.setText("YouTube intake started. Download progress and analysis updates will appear live.")
        self.worker = YouTubeWorker(url, self.combo_profile.currentText(), self.output_dir)
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.finished_signal.connect(self.on_yt_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    def start_compare(self):
        fa = self.lbl_fa.text()
        fb = self.lbl_fb.text()
        if not os.path.exists(fa) or not os.path.exists(fb):
            self.log("❌ Select both Folder A and Folder B.")
            return
            
        self.btn_run_cmp.setEnabled(False)
        name_a = os.path.basename(os.path.normpath(fa)).replace("_", " ")[:20]
        name_b = os.path.basename(os.path.normpath(fb)).replace("_", " ")[:20]
        self.log(f"Generating Comparison: {name_a} vs {name_b}...")
        out_charts = os.path.join(self.output_dir, f"Comparison_{name_a}_vs_{name_b}".replace(" ", "_"))
        self.worker = ComparisonWorker(fa, fb, out_charts)
        self.worker.finished_signal.connect(self.on_thesis_finished)
        self.worker.start()

    def refresh_social_videos(self):
        self.combo_soc_vid.clear()
        if os.path.exists(self.output_dir):
            # List directories in output_dir
            dirs = [d for d in os.listdir(self.output_dir) if os.path.isdir(os.path.join(self.output_dir, d))]
            self.combo_soc_vid.addItems(sorted(dirs))

    def toggle_scene_spin(self, text):
        self.spin_soc_idx.setEnabled(text == "scene")

    def start_social_card(self):
        vid = self.combo_soc_vid.currentText()
        if not vid:
            self.log("❌ No video selected.")
            return
            
        mode = self.combo_soc_mode.currentText()
        idx = self.spin_soc_idx.value() if mode == "scene" else None
        
        self.btn_gen_card.setEnabled(False)
        self.log(f"Generating Social Card ({mode})...")
        self.worker = SocialWorker(self.output_dir, vid, idx, mode)
        self.worker.finished_signal.connect(self.on_social_finished)
        self.worker.start()

    def start_art_generation(self):
        path = self.lbl_art_path.text()
        if path == "None selected" or not os.path.exists(path):
            self.log("ERROR: Select a valid analysis folder.")
            return

        self.btn_gen_art.setEnabled(False)
        self.log(f"Generating Art Collection for: {os.path.basename(path)}...")
        self.lbl_progress_hint.setText("Art generation is running. High-resolution pieces will be written into the selected dataset folder.")
        self.worker = ArtWorker(path)
        self.worker.finished_signal.connect(self.on_art_finished)
        self.worker.start()

    def select_analysis_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select Analysis Output Folder")
        if path:
            self.lbl_analysis_path.setText(path)
            self.log(f"Analysis Folder Selected: {path}")

    def start_thesis_visuals(self):
        path = self.lbl_analysis_path.text()
        if path == "None selected" or not os.path.exists(path):
            self.log("❌ Select a valid primary analysis output folder.")
            return
            
        path2 = self.lbl_analysis_path2.text()
        second_dir = path2 if (path2 != "None selected" and os.path.exists(path2)) else None

        self.btn_run_thesis_vis.setEnabled(False)
        self.log(f"Generating Thesis Visualizations for: {os.path.basename(path)}...")
        self.lbl_progress_hint.setText("Thesis visual generation is underway. The resulting charts and layouts will be saved into the chosen output structure.")
        self.worker = ThesisVisualsWorker(path, second_dir)
        self.worker.finished_signal.connect(self.on_thesis_visuals_finished)
        self.worker.start()

    def on_thesis_visuals_finished(self, msg):
        self.btn_run_thesis_vis.setEnabled(True)
        self.log(f"✅ {msg}")
        self.status_bar.showMessage("Visuals Generated")

    def on_social_finished(self, msg):
        self.btn_gen_card.setEnabled(True)
        self.log(f"✅ {msg}")
        self.status_bar.showMessage("Card Generated")

    def on_art_finished(self, msg):
        self.btn_gen_art.setEnabled(True)
        self.log(f"DONE: {msg}")
        self.status_bar.showMessage("Art Generated")

    def on_batch_finished(self, res):
        self.btn_run_batch.setEnabled(True)
        self.log(f"✅ Batch Complete! {res['success']} success, {res['failed']} failed.")
        self.status_bar.showMessage("Batch Complete")

    def on_yt_finished(self, res):
        self.btn_run_yt.setEnabled(True)
        self.log("✅ YouTube Analysis Complete.")
        self.status_bar.showMessage("YouTube Complete")

    def on_thesis_finished(self, msg):
        self.btn_run_cmp.setEnabled(True)
        self.log(f"✅ {msg}")
        self.status_bar.showMessage("Charts Generated")

    def on_progress(self, pct, msg):
        self.progress_bar.setValue(pct)
        self.status_bar.showMessage(msg)
        self.progress_bar.setFormat(f"{msg} ({pct}%)")

    def on_finished(self, res):
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("Completed")
        
        duration = time.time() - self.run_start_time
        mins = int(duration // 60)
        secs = int(duration % 60)
        time_str = f"{mins}m {secs}s"
        
        scene_count = res.get('scenes', 0)
        msg = f"Analysis Completed in {time_str}. Processed {scene_count} items."
        
        self.status_bar.showMessage(msg)
        self.log(f"✅ {msg}")
        self.btn_run.setEnabled(True)

    def on_error(self, err):
        self.log(f"❌ CRITICAL ERROR: {err}")
        self.status_bar.showMessage("Analysis Failed")
        self.btn_run.setEnabled(True)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(qdarktheme.load_stylesheet() + MODERN_STUDIO_STYLESHEET)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
