# Must precede any OpenCV import: FFmpeg reads its log level once, at load.
import chromanator._bootstrap  # noqa: F401  (sets OPENCV_FFMPEG_LOGLEVEL)

import sys
import os
import time
import psutil
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QLabel, QFileDialog, QComboBox, QProgressBar, 
    QTabWidget, QCheckBox, QSpinBox, QGroupBox, 
    QTextEdit, QSplitter, QFrame, QStatusBar, QScrollArea, QToolButton, QMenu, QSystemTrayIcon
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QIcon, QKeySequence, QShortcut


# GPU Stats
try:
    import pynvml
    HAS_NVML = True
except ImportError:
    HAS_NVML = False


# Import Core Logic
from chromanator.core.config import PROFILES, MEASUREMENT_KEYS, OUTPUT_LEVELS
from chromanator.core.utils import media_kind
from chromanator.analysis.reporting import methods_paragraph
from chromanator.gui.theme import THEMES, DEFAULT_THEME, apply_theme, tip, set_current
from chromanator._version import __version__
from chromanator.paths import asset, session_file
from chromanator.saliency import weights as _weights
from chromanator.gui.workers import (
    CorpusFiguresWorker, ArtWorker, CommandWorker, WatchWorker, SocialWorker, WeightsDownloadWorker, YouTubeWorker, BatchWorker, ComparisonWorker, AnalysisWorker,
)


# Themes (Graphite, Phosphor, Midnight, Paper) live in chromanator.gui.theme.
ICON_PATH = str(asset("chromanator.ico"))


def _hide_menu_arrow(button):
    """Menu buttons carry a ▾ in their label; hide the arrow Qt draws over the text."""
    button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")




class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle(f"Chromanator {__version__}")
        self.resize(1420, 920)
        self.setMinimumSize(1240, 820)
        
        # Init GPU
        self.gpu_handle = None
        if HAS_NVML:
            try:
                pynvml.nvmlInit()
                self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                self.gpu_handle = None

        self.video_path = None
        self.output_dir = os.path.join(os.getcwd(), "outputs")
        self.worker = None

        # Session memory: folders and profile persist between launches, so a
        # multi-week corpus build doesn't mean re-picking paths every time.
        self.settings_path = str(session_file())
        self.session = self._load_session()
        self.output_dir = self.session.get("output_dir", self.output_dir)
        self.theme_name = self.session.get("theme", DEFAULT_THEME)
        if self.theme_name not in THEMES:
            self.theme_name = DEFAULT_THEME
        set_current(self.theme_name)
        self.recent_inputs = [p for p in self.session.get("recent_inputs", [])
                              if os.path.exists(p)][:10]
        if os.path.isfile(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))
        self.setAcceptDrops(True)

        self.setup_ui()
        self._apply_session()
        
        # Monitor Timer
        self.sys_timer = QTimer()
        self.sys_timer.timeout.connect(self.update_system_stats)
        self.sys_timer.start(1000)

    def setup_ui(self):
        central = QWidget()
        central.setObjectName("Root")
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_top_bar())
        body = QWidget()
        body.setObjectName("Body")
        root_layout.addWidget(body, 1)
        main_layout = QHBoxLayout(body)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(12)

        # ================= LEFT SIDEBAR (Controls) =================
        sidebar = QWidget()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(292)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(6)

        # 1. PROFILE SELECTOR
        grp_mode = QGroupBox("PROFILE")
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

        # Measurement readout: the settings that must be identical across
        # every title in a comparison (core/config.py, MEASUREMENT_KEYS).
        # Shown read-only so the instrument settings are always visible.
        grp_meas = QGroupBox("MEASUREMENT")
        v_meas = QVBoxLayout(grp_meas)
        self.lbl_meas = QLabel("")
        self.lbl_meas.setProperty("role", "mono")
        self.lbl_meas.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_meas.setToolTip(
            "Settings that change the numbers. Every title in a comparison\n"
            "must share them; the Results step warns when they differ.")
        v_meas.addWidget(self.lbl_meas)
        side_layout.addWidget(grp_meas)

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
        self.spin_sens.setRange(1, 100)
        self.spin_sens.setValue(30)
        h_sens.addWidget(self.spin_sens)
        f_core.addLayout(h_sens)
        
        h_pal = QHBoxLayout()
        h_pal.addWidget(QLabel("Palette Size (K):"))
        self.spin_pal_k = QSpinBox()
        self.spin_pal_k.setRange(2, 32)
        self.spin_pal_k.setValue(10)
        h_pal.addWidget(self.spin_pal_k)
        f_core.addLayout(h_pal)

        h_fps_scene = QHBoxLayout()
        h_fps_scene.addWidget(QLabel("Frames per Scene:"))
        self.spin_frames_scene = QSpinBox()
        self.spin_frames_scene.setRange(1, 15)
        self.spin_frames_scene.setValue(3)
        self.spin_frames_scene.setToolTip(
            "How many frames represent each scene's colour.\n"
            "1 = single midpoint keyframe (fastest, legacy behaviour).\n"
            "3+ = sample across the scene and average — more robust to\n"
            "lighting changes within a shot, and easier to defend.")
        h_fps_scene.addWidget(self.spin_frames_scene)
        f_core.addLayout(h_fps_scene)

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
        self.combo_sal.addItems(["unisal", "u2net", "spectral_residual"])
        h_sal.addWidget(self.combo_sal)
        f_w.addLayout(h_sal)

        h_roi = QHBoxLayout()
        h_roi.addWidget(QLabel("ROI Threshold %:"))
        self.spin_roi = QSpinBox()
        self.spin_roi.setRange(1, 100)
        self.spin_roi.setValue(25)
        h_roi.addWidget(self.spin_roi)
        f_w.addLayout(h_roi)

        self.chk_center = QCheckBox("Center Bias")
        self.chk_center.setChecked(True)
        self.chk_contrast = QCheckBox("Contrast")
        self.chk_contrast.setChecked(True)
        self.chk_chroma = QCheckBox("Chroma")
        self.chk_chroma.setChecked(True)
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
        self.chk_out_frames = QCheckBox("Keyframes")
        self.chk_out_frames.setChecked(True)
        self.chk_out_scenes = QCheckBox("Scene Palettes")
        self.chk_out_scenes.setChecked(True)
        self.chk_out_bc_sal = QCheckBox("Barcode: Saliency")
        self.chk_out_bc_sal.setChecked(True)
        self.chk_out_bc_dom = QCheckBox("Barcode: Dominant")
        self.chk_out_bc_dom.setChecked(True)
        self.chk_out_csv = QCheckBox("Data (CSV)")
        self.chk_out_csv.setChecked(True)
        self.chk_out_txt = QCheckBox("Report (TXT)")
        self.chk_out_txt.setChecked(False)
        self.chk_out_color_script = QCheckBox("Color Script (Full-Length)")
        self.chk_out_color_script.setChecked(True)
        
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

        # 2.5 SALIENCY MODEL STATUS (transparency: never analyze with a
        # different backend than the user thinks is active)
        grp_sal_status = QGroupBox("SALIENCY")
        v_ss = QVBoxLayout()
        self.lbl_sal_status = QLabel("")
        self.lbl_sal_status.setWordWrap(True)
        self.lbl_sal_status.setProperty("role", "subtitle")
        self.btn_dl_weights = QPushButton("Download model weights")
        self.btn_dl_weights.setProperty("variant", "warning")
        self.btn_dl_weights.clicked.connect(self.start_weights_download)
        v_ss.addWidget(self.lbl_sal_status)
        v_ss.addWidget(self.btn_dl_weights)
        grp_sal_status.setLayout(v_ss)
        side_layout.addWidget(grp_sal_status)
        self.refresh_saliency_status()

        side_layout.addStretch()

        # 3. SYSTEM MONITOR
        grp_mon = QGroupBox("SYSTEM")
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
        
        v_mon.addWidget(self.lbl_cpu)
        v_mon.addWidget(self.bar_cpu)
        v_mon.addWidget(self.lbl_ram)
        v_mon.addWidget(self.bar_ram)
        v_mon.addWidget(self.lbl_gpu)
        v_mon.addWidget(self.bar_gpu)
        
        grp_mon.setLayout(v_mon)
        side_layout.addWidget(grp_mon)

        main_layout.addWidget(sidebar)

        # ================= RIGHT PANEL (Content) =================
        content = QWidget()
        content.setObjectName("Content")
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(6)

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
        self.btn_vid = QPushButton("Browse...")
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
        self.btn_out = QPushButton("Browse...")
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
        
        self.tabs_main.addTab(tab_single, "Analyze One")

        # --- TAB 2: BATCH ---
        tab_batch = QWidget()
        l_batch = QVBoxLayout(tab_batch)
        
        card_batch = QFrame()
        card_batch.setProperty("card", True)
        lb_layout = QVBoxLayout(card_batch)
        
        lb_layout.addWidget(QLabel("<b>Input Directory (Recursive Scan)</b>"))
        h_b_in = QHBoxLayout()
        self.btn_batch_in = QPushButton("Select Folder...")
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
        self.btn_batch_out = QPushButton("Select Folder...")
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
        
        self.chk_batch_watch = QCheckBox(
            "Keep watching — auto-analyze new files as they appear (for OBS captures)")
        self.chk_batch_watch.setToolTip(
            "Off: analyze what is in the folder now, then stop.\n"
            "On:  stay running; each new recording is analyzed once it finishes\n"
            "     writing, then moved into _done/. Press Stop to end.")
        l_batch.addWidget(self.chk_batch_watch)

        self.chk_batch_resume = QCheckBox(
            "Resume — skip videos already completed (manifest.json present)")
        self.chk_batch_resume.setChecked(True)
        self.chk_batch_resume.setToolTip(
            "Safe to leave on. Lets you stop a long corpus run and continue\n"
            "later without re-analyzing finished videos.")
        l_batch.addWidget(self.chk_batch_resume)

        h_batch_btns = QHBoxLayout()
        self.btn_run_batch = QPushButton("▶ RUN BATCH")
        self.btn_run_batch.setFixedHeight(45)
        self.btn_run_batch.setStyleSheet("background-color: #d35400; color: white; font-weight: bold;")
        self.btn_run_batch.clicked.connect(self.start_batch)
        self.btn_run_batch.setText("Run Batch")
        self.btn_run_batch.setProperty("variant", "warning")
        self.btn_run_batch.setFixedHeight(50)
        self.btn_run_batch.setStyleSheet("")
        h_batch_btns.addWidget(self.btn_run_batch, stretch=1)
        self.btn_stop_batch = QPushButton("Stop")
        self.btn_stop_batch.setProperty("variant", "danger")
        self.btn_stop_batch.setFixedHeight(50)
        self.btn_stop_batch.setEnabled(False)
        self.btn_stop_batch.clicked.connect(self.stop_batch)
        h_batch_btns.addWidget(self.btn_stop_batch)
        l_batch.addLayout(h_batch_btns)
        l_batch.addStretch()
        
        self.tabs_main.addTab(tab_batch, "Analyze Folder")

        # --- TAB 3: YOUTUBE ---
        tab_yt = QWidget()
        l_yt = QVBoxLayout(tab_yt)
        l_yt.setSpacing(16)
        
        l_yt.addWidget(QLabel("<b>YouTube Queue</b> — one URL per line; add an optional "
                              "clip range with <code>| 5:00-25:00</code>; playlists expand automatically"))
        self.txt_yt_url = QTextEdit()
        self.txt_yt_url.setPlaceholderText(
            "https://www.youtube.com/watch?v=AAAA\n"
            "https://www.youtube.com/watch?v=BBBB | 5:00-25:00\n"
            "https://www.youtube.com/playlist?list=CCCC\n"
            "# lines starting with # are ignored")
        self.txt_yt_url.setMinimumHeight(140)
        l_yt.addWidget(self.txt_yt_url)

        h_yt_btns = QHBoxLayout()
        # Age-restricted videos: YouTube only serves them to a signed-in
        # account. Chromanator still does the downloading — it just borrows the
        # proof-of-login from a browser you are already signed into.
        h_cookie = QHBoxLayout()
        h_cookie.addWidget(QLabel("Sign-in for age-restricted videos:"))
        self.combo_cookies = QComboBox()
        self.combo_cookies.addItems([
            "Not needed (default)",
            "Firefox  (recommended)",
            "Chrome", "Edge", "Brave", "Chromium", "Opera", "Vivaldi",
            "cookies.txt file…",
        ])
        self.combo_cookies.setToolTip(
            "Only needed if a video fails with 'Sign in to confirm your age'.\n\n"
            "Chromanator does the downloading either way — this just tells it\n"
            "which browser to read your existing YouTube login from.\n\n"
            "Firefox is recommended: Windows encrypts Chrome/Edge cookies in a\n"
            "way that usually cannot be read.")
        self.combo_cookies.currentTextChanged.connect(self.on_cookie_source_changed)
        h_cookie.addWidget(self.combo_cookies, stretch=1)
        self.lbl_cookie_file = QLabel("")
        self.lbl_cookie_file.setWordWrap(True)
        self.lbl_cookie_file.setProperty("role", "subtitle")
        h_cookie.addWidget(self.lbl_cookie_file, stretch=1)
        l_yt.addLayout(h_cookie)

        self.btn_run_yt = QPushButton("▶ DOWNLOAD & ANALYZE")
        self.btn_run_yt.setFixedHeight(45)
        self.btn_run_yt.setStyleSheet("background-color: #c0392b; color: white; font-weight: bold;")
        self.btn_run_yt.clicked.connect(self.start_yt)
        self.btn_run_yt.setText("Run Queue")
        self.btn_run_yt.setProperty("variant", "danger")
        self.btn_run_yt.setFixedHeight(50)
        self.btn_run_yt.setStyleSheet("")
        h_yt_btns.addWidget(self.btn_run_yt, stretch=1)
        self.btn_stop_yt = QPushButton("Stop")
        self.btn_stop_yt.setProperty("variant", "danger")
        self.btn_stop_yt.setFixedHeight(50)
        self.btn_stop_yt.setEnabled(False)
        self.btn_stop_yt.clicked.connect(self.stop_yt)
        h_yt_btns.addWidget(self.btn_stop_yt)
        l_yt.addLayout(h_yt_btns)
        l_yt.addStretch()
        
        self.tabs_main.addTab(tab_yt, "Analyze YouTube")

        # --- TAB 4: RESEARCH TOOLS ---
        tab_tools = QWidget()
        l_tools = QVBoxLayout(tab_tools)
        
        # Compare Tool
        grp_cmp = QGroupBox("STEP 3 — Visual Comparison: A vs B figures")
        l_cmp = QVBoxLayout()
        
        h_ca = QHBoxLayout()
        self.btn_fa = QPushButton("Select Folder A (e.g. Movies)")
        self.lbl_fa = QLabel("None")
        self.btn_fa.clicked.connect(lambda: self.select_folder_generic(self.lbl_fa))
        self.btn_fa.setText("Select Folder A")
        self.btn_fa.setProperty("variant", "primary")
        self.lbl_fa.setWordWrap(True)
        self.lbl_fa.setProperty("role", "muted-path")
        h_ca.addWidget(self.btn_fa)
        h_ca.addWidget(self.lbl_fa)
        
        h_cb = QHBoxLayout()
        self.btn_fb = QPushButton("Select Folder B (e.g. Games)")
        self.lbl_fb = QLabel("None")
        self.btn_fb.clicked.connect(lambda: self.select_folder_generic(self.lbl_fb))
        self.btn_fb.setText("Select Folder B")
        self.btn_fb.setProperty("variant", "primary")
        self.lbl_fb.setWordWrap(True)
        self.lbl_fb.setProperty("role", "muted-path")
        h_cb.addWidget(self.btn_fb)
        h_cb.addWidget(self.lbl_fb)
        
        self.btn_run_cmp = QPushButton("Generate Comparison Charts")
        self.btn_run_cmp.clicked.connect(self.start_compare)
        self.btn_run_cmp.setText("Generate Comparison Charts")
        self.btn_run_cmp.setProperty("variant", "primary")
        
        l_cmp.addLayout(h_ca)
        l_cmp.addLayout(h_cb)
        l_cmp.addWidget(self.btn_run_cmp)
        grp_cmp.setLayout(l_cmp)
        l_tools.addWidget(grp_cmp)
        l_tools.addStretch()
        # grp_cmp is re-parented into the Research tab below as step 3, so the
        # whole research workflow lives in one tab.

        # --- TAB: RESEARCH PIPELINE (everything the CLI tools do) ---
        # Six stacked steps need ~1080px; a laptop tab area is ~350-450px, so
        # without a scroll area the later steps (Validation, Calibration) are
        # simply unreachable. Wrap the page rather than shrink the content.
        tab_research_scroll = QScrollArea()
        tab_research_scroll.setWidgetResizable(True)
        tab_research_scroll.setFrameShape(QFrame.Shape.NoFrame)
        tab_research_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        tab_research = QWidget()
        tab_research_scroll.setWidget(tab_research)
        l_res = QVBoxLayout(tab_research)
        l_res.setSpacing(14)

        l_res.addWidget(QLabel("<b>Research Pipeline</b>"))
        l_res.addWidget(QLabel(
            "<i>Dataset folder = the group you analyzed (e.g. outputs/Games). "
            "Every step writes into it and logs below.</i>"))

        h_ds = QHBoxLayout()
        self.btn_res_dataset = QPushButton("Dataset Folder (Group A)")
        self.btn_res_dataset.setProperty("variant", "primary")
        self.lbl_res_dataset = QLabel("None selected")
        self.lbl_res_dataset.setWordWrap(True)
        self.lbl_res_dataset.setProperty("role", "muted-path")
        self.btn_res_dataset.clicked.connect(
            lambda: self.select_folder_generic(self.lbl_res_dataset))
        h_ds.addWidget(self.btn_res_dataset)
        h_ds.addWidget(self.lbl_res_dataset)
        l_res.addLayout(h_ds)

        h_ds2 = QHBoxLayout()
        self.btn_res_compare = QPushButton("Compare With (Group B, optional)")
        self.btn_res_compare.setProperty("variant", "primary")
        self.lbl_res_compare = QLabel("None selected")
        self.lbl_res_compare.setWordWrap(True)
        self.lbl_res_compare.setProperty("role", "muted-path")
        self.btn_res_compare.clicked.connect(
            lambda: self.select_folder_generic(self.lbl_res_compare))
        h_ds2.addWidget(self.btn_res_compare)
        h_ds2.addWidget(self.lbl_res_compare)
        l_res.addLayout(h_ds2)

        # Step 0 — study selection (one corpus can serve several articles)
        grp_study = QGroupBox("STEP 0 — Study: which article are you building?")
        v_st = QVBoxLayout()
        v_st.addWidget(QLabel(
            "<i>Each article has its own question, footage rule and title set. "
            "Leave blank to use every analyzed title.</i>"))
        h_st = QHBoxLayout()
        h_st.addWidget(QLabel("Study:"))
        self.combo_study = QComboBox()
        self.combo_study.setEditable(True)
        self.combo_study.setMinimumWidth(180)
        h_st.addWidget(self.combo_study, stretch=1)
        self.btn_study_new = QPushButton("New Study")
        self.btn_study_new.clicked.connect(self.run_study_new)
        self.btn_study_refresh = QPushButton("Refresh")
        self.btn_study_refresh.clicked.connect(self.refresh_studies)
        self.btn_study_open = QPushButton("Open Protocol")
        self.btn_study_open.clicked.connect(self.open_study_protocol)
        self.btn_study_check = QPushButton("Check Study")
        self.btn_study_check.clicked.connect(self.run_study_check)
        for b in (self.btn_study_new, self.btn_study_refresh,
                  self.btn_study_open, self.btn_study_check):
            h_st.addWidget(b)
        v_st.addLayout(h_st)
        grp_study.setLayout(v_st)
        l_res.addWidget(grp_study)

        # Step 1 — corpus metadata
        grp_corpus = QGroupBox("STEP 1 — Corpus Metadata: declare what each title is")
        v_c = QVBoxLayout()
        h_c = QHBoxLayout()
        self.btn_corpus_init = QPushButton("Create / Update corpus.csv")
        self.btn_corpus_init.clicked.connect(self.run_corpus_init)
        self.btn_corpus_open = QPushButton("Open corpus.csv")
        self.btn_corpus_open.clicked.connect(self.open_corpus_file)
        self.btn_corpus_check = QPushButton("Check corpus")
        self.btn_corpus_check.clicked.connect(self.run_corpus_check)
        for b in (self.btn_corpus_init, self.btn_corpus_open, self.btn_corpus_check):
            h_c.addWidget(b)
        v_c.addLayout(h_c)
        v_c.addWidget(QLabel(
            "<i>Fill the 'medium' column (Game / Movie) in Excel, then Check. "
            "Titles without a medium are excluded from statistics.</i>"))
        grp_corpus.setLayout(v_c)
        l_res.addWidget(grp_corpus)

        # Step 2 — analysis pipeline
        grp_pipe = QGroupBox("STEP 2 — Results: statistics, tables and drafted text for the paper")
        v_p = QVBoxLayout()
        self.btn_run_pipeline = QPushButton("Generate Results & Article Outputs")
        self.btn_run_pipeline.setProperty("variant", "success")
        self.btn_run_pipeline.setFixedHeight(46)
        self.btn_run_pipeline.clicked.connect(self.run_full_pipeline)
        v_p.addWidget(self.btn_run_pipeline)
        v_p.addWidget(QLabel(
            "<i>Produces master CSV, comparison charts, Holm-corrected statistics, "
            "LaTeX/Markdown tables, a drafted Results section, effect-size forest "
            "plot and per-title small multiples.</i>"))
        grp_pipe.setLayout(v_p)
        l_res.addWidget(grp_pipe)

        # Step 3 — validation
        grp_val = QGroupBox("STEP 5 — Validation: evidence for the methods chapter")
        v_v = QVBoxLayout()
        h_v = QHBoxLayout()
        self.btn_robustness = QPushButton("Backend Robustness Check")
        self.btn_robustness.clicked.connect(self.run_robustness)
        self.btn_dl_mit = QPushButton("Download Eye-Tracking Set")
        self.btn_dl_mit.clicked.connect(self.run_download_mit)
        self.btn_validate_sal = QPushButton("Validate Saliency vs Humans")
        self.btn_validate_sal.clicked.connect(self.run_validate_saliency)
        for b in (self.btn_robustness, self.btn_dl_mit, self.btn_validate_sal):
            h_v.addWidget(b)
        v_v.addLayout(h_v)
        v_v.addWidget(QLabel(
            "<i>Robustness = do conclusions survive changing the attention model. "
            "Validation = how well the model predicts real human fixations.</i>"))
        grp_val.setLayout(v_v)
        self._grp_val = grp_val

        # Step 4 — calibration
        grp_cal = QGroupBox("STEP 6 — Report Calibration (optional)")
        v_cal = QVBoxLayout()
        self.btn_calibrate = QPushButton("Calibrate Report Language to This Corpus")
        self.btn_calibrate.clicked.connect(self.run_calibrate)
        v_cal.addWidget(self.btn_calibrate)
        v_cal.addWidget(QLabel(
            "<i>Replaces heuristic words ('muted', 'vivid') with quartiles from "
            "your own dataset.</i>"))
        grp_cal.setLayout(v_cal)
        # Step 3b: the A-vs-B visual comparison (built above as grp_cmp)
        l_res.addWidget(grp_cmp)
        self._grp_cal = grp_cal

        self.btn_res_stop = QPushButton("Stop Current Step")
        self.btn_res_stop.setProperty("variant", "danger")
        self.btn_res_stop.setEnabled(False)
        self.btn_res_stop.clicked.connect(self.stop_research_task)

        # grp_figures (step 5) is constructed further down; the tail of this
        # layout is finished there so the sections stay in workflow order.
        self._l_res = l_res

        self.tabs_main.addTab(tab_research_scroll, "Research")
        self._research_buttons = []

        # --- TAB: WATCH FOLDER (drop-and-forget intake) ---
        tab_watch = QWidget()
        l_watch = QVBoxLayout(tab_watch)
        l_watch.setSpacing(14)
        l_watch.addWidget(QLabel("<b>Watch Folder — auto-analyze recordings as they land</b>"))
        l_watch.addWidget(QLabel(
            "<i>Drop OBS captures or downloaded footage into the watched folder. "
            "Each file is analyzed once it finishes writing, then moved to _done/. "
            "Leave this running while you record.</i>"))

        h_w = QHBoxLayout()
        self.btn_watch_dir = QPushButton("Select Watch Folder")
        self.btn_watch_dir.setProperty("variant", "primary")
        self.lbl_watch_dir = QLabel("None selected")
        self.lbl_watch_dir.setWordWrap(True)
        self.lbl_watch_dir.setProperty("role", "muted-path")
        self.btn_watch_dir.clicked.connect(lambda: self.select_folder_generic(self.lbl_watch_dir))
        h_w.addWidget(self.btn_watch_dir)
        h_w.addWidget(self.lbl_watch_dir)
        l_watch.addLayout(h_w)

        h_wb = QHBoxLayout()
        self.btn_watch_start = QPushButton("▶ Start Watching")
        self.btn_watch_start.setProperty("variant", "success")
        self.btn_watch_start.setFixedHeight(50)
        self.btn_watch_start.clicked.connect(self.start_watch)
        h_wb.addWidget(self.btn_watch_start, stretch=1)
        self.btn_watch_stop = QPushButton("Stop")
        self.btn_watch_stop.setProperty("variant", "danger")
        self.btn_watch_stop.setFixedHeight(50)
        self.btn_watch_stop.setEnabled(False)
        self.btn_watch_stop.clicked.connect(self.stop_watch)
        h_wb.addWidget(self.btn_watch_stop)
        l_watch.addLayout(h_wb)
        l_watch.addStretch()

        # Watch mode now lives inside "Analyze Folder" as a checkbox — it was the
        # same action (point at a folder) with one extra behaviour (keep waiting),
        # and having it as a separate tab made the two look like different jobs.
        # The widgets remain constructed so the existing handlers stay valid.
        tab_watch.setVisible(False)

        # --- TAB: DATASET FIGURES ---
        grp_figures = QGroupBox("STEP 4 — Dataset Figures: presentation visuals for one dataset")
        l_figures = QVBoxLayout(grp_figures)
        l_figures.setSpacing(10)

        l_figures.addWidget(QLabel(
            "<i>Colour-signature map, dominant palette strip, hue heatmap and "
            "warm/cool balance for a single analyzed dataset.</i>"))

        h_th = QHBoxLayout()
        self.btn_select_analysis = QPushButton("Primary Dataset")
        self.lbl_analysis_path = QLabel("None selected")
        self.btn_select_analysis.clicked.connect(self.select_analysis_folder)
        self.btn_select_analysis.setText("Primary Dataset")
        self.btn_select_analysis.setProperty("variant", "primary")
        self.lbl_analysis_path.setWordWrap(True)
        self.lbl_analysis_path.setProperty("role", "muted-path")
        h_th.addWidget(self.btn_select_analysis)
        h_th.addWidget(self.lbl_analysis_path)
        l_figures.addLayout(h_th)
        
        h_th2 = QHBoxLayout()
        self.btn_select_analysis2 = QPushButton("Secondary Dataset (Optional)")
        self.lbl_analysis_path2 = QLabel("None selected")
        self.btn_select_analysis2.clicked.connect(lambda: self.select_folder_generic(self.lbl_analysis_path2))
        self.btn_select_analysis2.setText("Secondary Dataset")
        self.btn_select_analysis2.setProperty("variant", "primary")
        self.lbl_analysis_path2.setWordWrap(True)
        self.lbl_analysis_path2.setProperty("role", "muted-path")
        h_th2.addWidget(self.btn_select_analysis2)
        h_th2.addWidget(self.lbl_analysis_path2)
        l_figures.addLayout(h_th2)
        
        self.btn_run_figures_vis = QPushButton("GENERATE DATASET FIGURES")
        self.btn_run_figures_vis.setFixedHeight(45)
        self.btn_run_figures_vis.setStyleSheet("background-color: #2980b9; color: white; font-weight: bold;")
        self.btn_run_figures_vis.clicked.connect(self.start_corpus_figures)
        self.btn_run_figures_vis.setText("Generate dataset figures")
        self.btn_run_figures_vis.setProperty("variant", "primary")
        self.btn_run_figures_vis.setFixedHeight(50)
        self.btn_run_figures_vis.setStyleSheet("")
        l_figures.addWidget(self.btn_run_figures_vis)

        # Finish the Research tab: step 5, then the shared Stop button.
        self._l_res.addWidget(grp_figures)
        self._l_res.addWidget(self._grp_val)
        self._l_res.addWidget(self._grp_cal)
        self._l_res.addWidget(self.btn_res_stop)
        self._l_res.addStretch()

        # --- TAB 5: SOCIAL MEDIA ---
        tab_social = QWidget()
        l_soc = QVBoxLayout(tab_social)
        
        l_soc.addWidget(QLabel("<b>Generate Instagram/Twitter Cards</b>"))
        
        # Video Selector
        h_vs = QHBoxLayout()
        self.combo_soc_vid = QComboBox()
        self.btn_refresh_soc = QPushButton("Refresh")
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
        
        self.btn_gen_card = QPushButton("Create Social Card")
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

        art_index = self.tabs_main.addTab(tab_art, "Artworks")
        social_index = self.tabs_main.indexOf(tab_social)
        if social_index != -1:
            self.tabs_main.removeTab(social_index)
            if art_index > social_index:
                art_index -= 1
        # Start on the primary workflow (Single File), not the Art tab
        self.tabs_main.setCurrentIndex(0)

        self.split_main = QSplitter(Qt.Orientation.Vertical)
        self.split_main.setChildrenCollapsible(False)
        self.split_main.addWidget(self.tabs_main)

        # 2. LOG WINDOW (Shared)
        self.log_box = QTextEdit()
        self.log_box.setObjectName("LogConsole")
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(70)
        self.log_box.setPlaceholderText("log - every step writes here")
        self.log_box.setStyleSheet("")
        self.split_main.addWidget(self.log_box)
        self.split_main.setStretchFactor(0, 5)
        self.split_main.setStretchFactor(1, 1)
        self.split_main.setSizes([640, 150])
        content_layout.addWidget(self.split_main, 1)

        # 3. GLOBAL PROGRESS
        self.lbl_progress_hint = QLabel("Idle.")
        self.lbl_progress_hint.setWordWrap(True)
        self.lbl_progress_hint.setProperty("role", "subtitle")
        content_layout.addWidget(self.lbl_progress_hint)
        h_prog = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setFixedHeight(24)
        h_prog.addWidget(self.progress_bar, stretch=1)
        self.btn_open_out = QPushButton("Open Results")
        self.btn_open_out.setEnabled(False)
        self.btn_open_out.setFixedHeight(24)
        self.btn_open_out.clicked.connect(self.open_last_output)
        h_prog.addWidget(self.btn_open_out)
        content_layout.addLayout(h_prog)
        self.last_output_dir = None

        main_layout.addWidget(content)

        
        # STATUS BAR
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready")

        # Initial Logic
        self._apply_instrument_roles()
        self._apply_research_ux()
        self.on_profile_change(self.combo_profile.currentText())

    # --- Session persistence ---
    # ------------------------------------------------------------------
    # Instrument chrome
    # ------------------------------------------------------------------
    def _build_top_bar(self):
        bar = QFrame()
        bar.setObjectName("TopBar")
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 6, 12, 6)
        h.setSpacing(14)
        name = QLabel("CHROMANATOR")
        name.setObjectName("AppName")
        meta = QLabel(f"v{__version__}")
        meta.setObjectName("TopMeta")
        self.lbl_top_profile = QLabel("")
        self.lbl_top_profile.setObjectName("TopMeta")
        self.lbl_top_backend = QLabel("")
        self.lbl_top_backend.setObjectName("TopMeta")
        h.addWidget(name)
        h.addWidget(meta)
        h.addStretch(1)
        h.addWidget(self.lbl_top_profile)
        h.addWidget(self.lbl_top_backend)
        return bar

    def _set_top_backend(self, text, warn=False):
        lbl = getattr(self, "lbl_top_backend", None)
        if lbl is None:
            return
        lbl.setText(text)
        lbl.setObjectName("TopWarn" if warn else "TopMeta")
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)

    def _show_measurement(self, profile):
        proc = getattr(profile, "processing", None)
        if proc is None or not hasattr(self, "lbl_meas"):
            return
        short = {"max_resolution": "resolution", "saliency_backend": "saliency",
                 "saliency_roi_percent": "roi_percent", "weight_center": "w_center",
                 "weight_contrast": "w_contrast", "weight_chroma": "w_chroma",
                 "weight_motion": "w_motion", "cut_sensitivity": "cut_sens",
                 "min_scene_duration": "min_scene_s", "speed_multiplier": "speed",
                 "frames_per_scene": "frames/scene", "low_signal_L": "low_signal_L",
                 "palette_k": "palette_k", "achromatic_chroma": "achrom_C"}
        lines = []
        for k in MEASUREMENT_KEYS:
            v = getattr(proc, k, None)
            if isinstance(v, bool):
                v = "on" if v else "off"
            lines.append(f"{short.get(k, k):<13}{v}")
        self.lbl_meas.setText("\n".join(lines))
        if hasattr(self, "lbl_top_profile"):
            self.lbl_top_profile.setText(f"PROFILE {profile.name}")

    def _apply_instrument_roles(self):
        """One visual role per button: RUN (solid ink), STOP (red outline)
        or plain. Emoji are stripped from labels, and section titles get
        numbered, uppercase names."""
        run = [self.btn_run, self.btn_run_batch, self.btn_run_yt,
               self.btn_run_pipeline, self.btn_run_cmp, self.btn_run_figures_vis,
               self.btn_gen_art, self.btn_gen_card, self.btn_watch_start]
        stop = [self.btn_stop_batch, self.btn_stop_yt, self.btn_res_stop,
                self.btn_watch_stop]
        for b in self.findChildren(QPushButton):
            v = b.property("variant")
            if b in run:
                v = "run"
            elif b in stop:
                v = "stop"
            elif v != "warning":
                v = ""
            b.setProperty("variant", v)
            txt = b.text().strip()
            if v == "run":
                txt = txt.upper()
            # A single "&" is a Qt shortcut marker and would vanish.
            if "&" in txt and "&&" not in txt:
                txt = txt.replace("&", "&&")
            b.setText(txt)
            b.style().unpolish(b)
            b.style().polish(b)
            if v in ("run", "stop"):
                b.setFixedHeight(32)
            elif b.maximumHeight() > 40 and b.maximumHeight() < 1000:
                b.setFixedHeight(28)
        titles = {
            "STEP 0": "00  STUDY / which article is this for",
            "STEP 1": "01  CORPUS / declare what each title is",
            "STEP 2": "02  RESULTS / statistics, tables, drafted text",
            "STEP 3": "03  A-B FIGURES / two analysed titles side by side",
            "STEP 4": "04  TITLE FIGURES / one analysed title",
            "STEP 5": "05  VALIDATION / evidence for the methods chapter",
            "STEP 6": "06  CALIBRATION / optional",
        }
        for g in self.findChildren(QGroupBox):
            for k, v in titles.items():
                if g.title().startswith(k):
                    g.setTitle(v)
        # Help lines: plain grey text instead of italics.
        for lbl in self.findChildren(QLabel):
            t = lbl.text()
            if t.startswith("<i>") and t.endswith("</i>"):
                lbl.setText(t[3:-4])
                lbl.setWordWrap(True)
                lbl.setProperty("role", "subtitle")
                lbl.style().unpolish(lbl)
                lbl.style().polish(lbl)
        for lbl in (self.lbl_cpu, self.lbl_ram, self.lbl_gpu):
            lbl.setProperty("role", "mono")

    # ------------------------------------------------------------------
    # Research UX layer: presets, outputs, themes, hover help,
    # drag and drop, recent inputs, shortcuts, notifications.
    # ------------------------------------------------------------------
    TIPS = {
        "combo_outputs": ("Outputs",
            "What a run writes.<br><b>data</b> tables and manifest only, fastest, for big batches."
            "<br><b>standard</b> + keyframes, palette strips, barcodes, colour script."
            "<br><b>full</b> + saliency overlays, methodology grids, text report."
            "<br><b>preset</b> whatever the preset defines.",
            "Never changes a measured value."),
        "lbl_meas": ("Measurement",
            "Settings that change the numbers. Every title in a comparison must "
            "share them; Results warns when they differ.", ""),
        "btn_copy_methods": ("Copy methods text",
            "Copies a Methods paragraph that states exactly these settings. "
            "Paste it into the paper and edit.", "Ctrl+Shift+C"),
        "spin_res": ("Analysis resolution",
            "Short side in pixels after letterbox removal. Higher is slower; "
            "colour statistics change little above 720.", "Changes the numbers."),
        "spin_sens": ("Cut sensitivity",
            "Threshold for starting a new colour segment. Lower gives more, "
            "shorter segments.", "Changes the numbers."),
        "spin_pal_k": ("Palette size k",
            "Colours per segment palette (weighted k-means in CIELAB).",
            "Changes the numbers."),
        "spin_frames_scene": ("Frames per segment",
            "Frames sampled across each segment and averaged. 1 = midpoint only. "
            "3 is the research default and also reports within-segment spread.",
            "Changes the numbers."),
        "chk_hud": ("Remove HUD",
            "Finds interface overlays that stay still over time and excludes them "
            "from every measurement.", "Only removes interface pixels; comparability is kept."),
        "combo_speed": ("Scan speed",
            "Frame step for segment detection. Faster can miss short segments.",
            "Changes the numbers."),
        "combo_sal": ("Saliency model",
            "<b>unisal</b> eye-fixation model, validated default (GPU or CPU).<br>"
            "<b>u2net</b> salient-object model: outlines the main object.<br>"
            "<b>spectral_residual</b> fast, image statistics only.", "Changes the numbers."),
        "spin_roi": ("ROI %",
            "Share of the weight map counted as the attended region.",
            "Changes the numbers."),
        "chk_center": ("Centre bias", "Weights the frame centre, where viewers look first.", "Changes the numbers."),
        "chk_contrast": ("Contrast", "Weights local luminance contrast.", "Changes the numbers."),
        "chk_chroma": ("Chroma", "Weights saturated regions.", "Changes the numbers."),
        "chk_motion": ("Motion", "Weights moving regions. Needs an extra frame per sample, so it is slower.", "Changes the numbers."),
        "chk_out_frames": ("Keyframes", "Saves the representative frame of each segment.", ""),
        "chk_out_scenes": ("Segment palettes", "Saves palette strips for each segment.", ""),
        "chk_out_bc_sal": ("Barcode: saliency", "One stripe per segment, attention-weighted colour, width = duration.", ""),
        "chk_out_bc_dom": ("Barcode: dominant", "One stripe per segment, plain mean colour, width = duration.", ""),
        "chk_out_csv": ("Data", "scenes.csv, palettes.csv and dominant_palettes.csv. Needed for Research.", ""),
        "chk_out_txt": ("Report", "Plain-language narrative per segment.", ""),
        "chk_out_color_script": ("Colour script", "Full-length palette image of the whole title.", ""),
        "btn_dl_weights": ("Model weights",
            "Downloads the attention models once (UNISAL 15 MB, U2Net 176 MB). "
            "Without them the spectral-residual fallback runs and the top bar warns.", ""),
        "btn_vid": ("Open media", "A video, an image, or with Stills a folder of images. "
            "You can also drop files or folders on the window.", "Ctrl+O"),
        "btn_vid_folder": ("Image folder", "Analyse every image in a folder as one title "
            "(one row per image).", "Ctrl+Shift+O"),
        "btn_vid_recent": ("Recent", "Inputs used before.", ""),
        "btn_out": ("Output folder", "Each title gets a subfolder: Data/ (CSV, manifest), "
            "Visuals_Aesthetic/, Visuals_Data/, Reports/.", ""),
        "btn_run": ("Run", "Analyse the input with the selected preset.", "Ctrl+R"),
        "btn_open_out": ("Open results", "Opens the last output folder.", "Ctrl+E"),
        "btn_batch_in": ("Input folder", "Scanned recursively. Videos for Film, Game and Trailer; "
            "with Stills every folder that holds images becomes one title.", ""),
        "btn_run_batch": ("Run batch", "Analyses every item in the input folder.", "Ctrl+R"),
        "chk_batch_resume": ("Skip completed", "Titles that already have Data/manifest.json "
            "are not analysed again. Safe to stop and restart.", ""),
        "chk_batch_watch": ("Keep watching", "Stays running and analyses new files as they "
            "finish writing (OBS captures), then moves them to _done/.", ""),
    }

    def _apply_research_ux(self):
        # Inline colour styles from older builds would override the theme.
        for w in self.findChildren(QWidget):
            ss = w.styleSheet()
            if ss and ("background-color: #" in ss or "color: #" in ss):
                w.setStyleSheet("")

        # --- PROFILE group: outputs level + not-comparable chip
        self.lbl_desc.setProperty("role", "warn")
        self.lbl_desc.setVisible(False)
        v_mode = self.combo_profile.parentWidget().layout()
        h_o = QHBoxLayout()
        lbl_o = QLabel("outputs")
        lbl_o.setProperty("role", "head")
        self.combo_outputs = QComboBox()
        self.combo_outputs.addItems(["preset"] + list(OUTPUT_LEVELS))
        h_o.addWidget(lbl_o)
        h_o.addWidget(self.combo_outputs, 1)
        v_mode.insertLayout(1, h_o)

        # --- MEASUREMENT group: copy methods
        meas_layout = self.lbl_meas.parentWidget().layout()
        self.btn_copy_methods = QPushButton("Copy methods text")
        self.btn_copy_methods.clicked.connect(self.copy_methods_text)
        meas_layout.addWidget(self.btn_copy_methods)

        # --- Single tab: image folder + recent
        row = self._layout_of(self.btn_vid)
        if row is not None:
            lay, idx = row
            self.btn_vid_recent = QToolButton()
            self.btn_vid_recent.setText("RECENT ▾")
            _hide_menu_arrow(self.btn_vid_recent)
            self.btn_vid_recent.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            self._recent_menu = QMenu(self)
            self._recent_menu.aboutToShow.connect(self._fill_recent_menu)
            self.btn_vid_recent.setMenu(self._recent_menu)
            self.btn_vid_folder = QPushButton("Image folder")
            self.btn_vid_folder.clicked.connect(self.select_image_folder)
            self.btn_vid_folder.setVisible(False)
            lay.insertWidget(idx + 1, self.btn_vid_folder)
            lay.insertWidget(idx + 2, self.btn_vid_recent)
        self.btn_vid.setText("Open")
        self.btn_vid.setFixedWidth(90)
        self.btn_out.setText("Choose")
        self.btn_out.setFixedWidth(90)
        if not self.video_path:
            self.lbl_vid_path.setText("drop a video, image or folder anywhere on the window")

        # --- RESULTS group: figure and table style
        row = self._layout_of(self.btn_run_pipeline)
        if row is not None:
            lay, idx = row
            from chromanator.analysis import plot_style as _ps
            from chromanator.analysis.article import TABLE_STYLES
            h_s = QHBoxLayout()
            for txt in ("figures",):
                l_ = QLabel(txt)
                l_.setProperty("role", "head")
                h_s.addWidget(l_)
            self.combo_fig_style = QComboBox()
            for key, st_ in _ps.STYLES.items():
                self.combo_fig_style.addItem(st_["label"], key)
            self.combo_fig_style.setCurrentIndex(self.combo_fig_style.findData(_ps.DEFAULT_STYLE))
            h_s.addWidget(self.combo_fig_style, 1)
            l_ = QLabel("tables")
            l_.setProperty("role", "head")
            h_s.addWidget(l_)
            self.combo_table_style = QComboBox()
            self.combo_table_style.addItems(list(TABLE_STYLES))
            h_s.addWidget(self.combo_table_style, 1)
            lay.insertLayout(idx, h_s)
            self.combo_fig_style.currentIndexChanged.connect(self._apply_output_styles)
            self.combo_table_style.currentIndexChanged.connect(self._apply_output_styles)
            self.combo_fig_style.setToolTip(tip("Figure style",
                "Palette, type size and surface for every research figure. "
                "<b>Journal</b> 7 pt compact (default). <b>Standard</b> blue/orange 8.5 pt. <b>Okabe-Ito</b> classic colour-blind-safe pair. "
                "<b>Mono print</b> greyscale. "
                "<b>Slides</b> dark, large type.", "Never changes a number."))
            self.combo_table_style.setToolTip(tip("Table style",
                "results_table.html layout. <b>apa</b> M (SD), g [CI], p. "
                "<b>booktabs</b> every column. <b>annotated</b> family rows and effect bars. "
                "LaTeX and Markdown tables are always written too.", ""))

        # --- Shorter labels; explanations move to hover
        rename = {
            "<b>Input Media (Video/Image)</b>": "INPUT",
            "<b>Output Location</b>": "OUTPUT",
            "<b>Input Directory (Recursive Scan)</b>": "INPUT FOLDER (recursive)",
            "<b>Output Directory</b>": "OUTPUT",
            "<b>Watch Folder — auto-analyze recordings as they land</b>": "WATCH FOLDER",
            "<b>Create gallery-style artworks from an analyzed video folder</b>": "ARTWORKS",
            "<b>Research Pipeline</b>": "RESEARCH",
            "Sign-in for age-restricted videos:": "sign-in",
            "Study:": "study",
        }
        for lbl in self.findChildren(QLabel):
            t = lbl.text()
            if t in rename:
                lbl.setText(rename[t])
                if rename[t].isupper() or rename[t].split(" ")[0].isupper():
                    lbl.setProperty("role", "head")
            elif t.startswith("<b>YouTube Queue</b>"):
                lbl.setToolTip(tip("YouTube queue", __import__("re").sub("<[^>]+>", "", t)))
                lbl.setText("YOUTUBE QUEUE")
                lbl.setProperty("role", "head")
        self.chk_batch_watch.setText("Keep watching")
        self.chk_batch_resume.setText("Skip completed")

        # Group titles: "02  RESULTS / statistics, ..." -> "02  RESULTS",
        # the rest on hover.
        for g in self.findChildren(QGroupBox):
            title = g.title()
            if " / " in title:
                head, rest = title.split(" / ", 1)
                g.setTitle(head)
                g.setToolTip(tip(head.strip(), rest))

        # Long help paragraphs: hidden; their text becomes the hover text of
        # the section they explain, marked with [?].
        for lbl in self.findChildren(QLabel):
            if lbl.property("role") != "subtitle" or len(lbl.text()) < 60:
                continue
            if not self.tabs_main.isAncestorOf(lbl):
                continue
            text = __import__("re").sub("<[^>]+>", "", lbl.text())
            grp = lbl.parentWidget()
            while grp is not None and not isinstance(grp, QGroupBox):
                grp = grp.parentWidget()
            if grp is not None:
                old = grp.toolTip()
                body = text if not old else None
                if body is None:
                    grp.setToolTip(old.replace("</qt>", f"<p style='margin:4px 0 0 0'>{text}</p></qt>"))
                else:
                    grp.setToolTip(tip(grp.title().strip(), text))
                if not grp.title().endswith("[?]"):
                    grp.setTitle(grp.title().rstrip() + "   [?]")
                lbl.setVisible(False)
            else:
                lbl.setText("[?]")
                lbl.setProperty("role", "info")
                lbl.setToolTip(tip("Note", text))
                lbl.setWordWrap(False)
                lbl.setMaximumWidth(28)
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

        # --- Hover help: curated tips, then house-format any plain ones left
        for attr, (title, body, extra) in self.TIPS.items():
            w = getattr(self, attr, None)
            if w is not None:
                w.setToolTip(tip(title, body, extra))
        for w in self.findChildren(QWidget):
            tt = w.toolTip()
            if tt and not tt.startswith("<qt>"):
                title = w.text() if hasattr(w, "text") and callable(w.text) else ""
                title = title.strip() or "Info"
                w.setToolTip(tip(title, tt.replace("\n\n", "<br><br>").replace("\n", " ")))

        # --- Top bar: theme menu and shortcut list
        bar = self.lbl_top_profile.parentWidget()
        h = bar.layout()
        self.btn_theme = QToolButton()
        self.btn_theme.setText(f"THEME {self.theme_name.upper()} ▾")
        _hide_menu_arrow(self.btn_theme)
        self.btn_theme.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        m = QMenu(self)
        for name in THEMES:
            act = m.addAction(name)
            act.triggered.connect(lambda _=False, n=name: self.set_theme(n))
        self.btn_theme.setMenu(m)
        keys = QLabel("KEYS")
        keys.setObjectName("TopMeta")
        keys.setToolTip(tip("Shortcuts",
            "Ctrl+O open media<br>Ctrl+Shift+O image folder<br>"
            "Ctrl+R run this page<br>Esc stop this page<br>Ctrl+E open results<br>"
            "Ctrl+Shift+C copy methods text<br>Ctrl+1 ... Ctrl+6 pages<br>"
            "Drop a file or folder anywhere to load it"))
        h.addWidget(keys)
        h.addWidget(self.btn_theme)

        for w in self.findChildren(QLabel):
            w.style().unpolish(w)
            w.style().polish(w)

        # --- Shortcuts
        def sc(seq, fn):
            QShortcut(QKeySequence(seq), self, activated=fn)
        sc("Ctrl+O", self.select_video)
        sc("Ctrl+Shift+O", self.select_image_folder)
        sc("Ctrl+R", self.run_current_page)
        sc("F5", self.run_current_page)
        sc("Esc", self.stop_current_page)
        sc("Ctrl+E", self.open_last_output)
        sc("Ctrl+Shift+C", self.copy_methods_text)
        for i in range(min(9, self.tabs_main.count())):
            sc(f"Ctrl+{i + 1}", lambda i=i: self.tabs_main.setCurrentIndex(i))

    def _apply_output_styles(self, *_):
        """Figure/table style for research steps: environment for the CLI
        subprocesses, and the in-process plot style for figure workers."""
        if not hasattr(self, "combo_fig_style"):
            return
        fig = self.combo_fig_style.currentData() or "journal"
        os.environ["CHROMANATOR_FIG_STYLE"] = fig
        os.environ["CHROMANATOR_TABLE_STYLE"] = self.combo_table_style.currentText()
        try:
            from chromanator.analysis import plot_style as _ps
            _ps.use(fig)
        except Exception:
            pass

    def _layout_of(self, widget):
        """(layout, index) of the layout that directly holds widget."""

        def walk(lay):
            for i in range(lay.count()):
                it = lay.itemAt(i)
                if it.widget() is widget:
                    return lay, i
                if it.layout() is not None:
                    r = walk(it.layout())
                    if r:
                        return r
            return None
        parent = widget.parentWidget()
        while parent is not None:
            if parent.layout() is not None:
                r = walk(parent.layout())
                if r:
                    return r
            parent = parent.parentWidget()
        return None

    def _output_level(self):
        if not hasattr(self, "combo_outputs"):
            return None
        v = self.combo_outputs.currentText()
        return None if v == "preset" else v

    def set_theme(self, name):
        if name not in THEMES:
            return
        self.theme_name = name
        set_current(name)
        apply_theme(QApplication.instance(), name)
        self.btn_theme.setText(f"THEME {name.upper()} ▾")
        # re-render hover text in the new colours
        for attr, (title, body, extra) in self.TIPS.items():
            w = getattr(self, attr, None)
            if w is not None:
                w.setToolTip(tip(title, body, extra))
        self.on_profile_change(self.combo_profile.currentText())
        self._save_session()

    def set_input(self, path, quiet=False):
        """Single entry for picking, dropping or restoring an input."""
        path = os.path.normpath(path)
        kind = media_kind(path)
        if kind == "" and os.path.isdir(path):
            # A folder of videos: that is a batch
            self.lbl_batch_in.setText(path)
            self.tabs_main.setCurrentIndex(1)
            if not quiet:
                self.log(f"Batch input  {path}")
            return
        if not kind:
            if not quiet:
                self.log(f"WARN Not a video, image or image folder: {path}")
            return
        if kind == "image_set" and self.combo_profile.currentText() != "Stills":
            self.combo_profile.setCurrentText("Stills")
            if not quiet:
                self.log("Preset switched to Stills (image folder).")
        self.video_path = path
        self.lbl_vid_path.setText(path)
        self.lbl_vid_path.setProperty("role", "path")
        self.lbl_vid_path.style().unpolish(self.lbl_vid_path)
        self.lbl_vid_path.style().polish(self.lbl_vid_path)
        if path in self.recent_inputs:
            self.recent_inputs.remove(path)
        self.recent_inputs.insert(0, path)
        del self.recent_inputs[10:]
        if not quiet:
            self.log(f"Input  {path}")

    def select_image_folder(self):
        start = self.video_path if self.video_path and os.path.isdir(self.video_path) else ""
        path = QFileDialog.getExistingDirectory(self, "Select image folder", start)
        if path:
            self.set_input(path)

    def _fill_recent_menu(self):
        self._recent_menu.clear()
        items = [p for p in self.recent_inputs if os.path.exists(p)]
        if not items:
            a = self._recent_menu.addAction("(none yet)")
            a.setEnabled(False)
            return
        for p in items:
            a = self._recent_menu.addAction(p)
            a.triggered.connect(lambda _=False, p=p: self.set_input(p))
        self._recent_menu.addSeparator()
        a = self._recent_menu.addAction("Clear list")
        a.triggered.connect(lambda: self.recent_inputs.clear())

    def copy_methods_text(self):
        name = self.combo_profile.currentText()
        if name not in PROFILES:
            return
        QApplication.clipboard().setText(methods_paragraph(PROFILES[name]))
        self.log(f"Methods text for {name} copied to clipboard.")
        self.status_bar.showMessage("Methods text copied", 3000)

    def _page_buttons(self, variant):
        page = self.tabs_main.currentWidget()
        return [b for b in page.findChildren(QPushButton)
                if b.property("variant") == variant and b.isVisible() and b.isEnabled()]

    def run_current_page(self):
        btns = self._page_buttons("run")
        if btns:
            btns[0].click()

    def stop_current_page(self):
        for b in self._page_buttons("stop"):
            b.click()
            return

    def _notify(self, title, msg):
        """Taskbar flash, plus a tray message when the window is not in front."""
        try:
            QApplication.alert(self, 0)
            if self.isActiveWindow():
                return
            if not hasattr(self, "_tray"):
                self._tray = QSystemTrayIcon(self.windowIcon(), self)
                self._tray.setToolTip("Chromanator")
            if QSystemTrayIcon.isSystemTrayAvailable():
                self._tray.show()
                self._tray.showMessage(title, msg, QSystemTrayIcon.MessageIcon.Information, 6000)
        except Exception:
            pass

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.set_input(urls[0])
            if len(urls) > 1:
                self.log(f"WARN {len(urls)} items dropped; loaded the first. "
                         "Use a folder for several.")
        event.acceptProposedAction()

    def _load_session(self):
        try:
            import json
            with open(self.settings_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_session(self):
        try:
            import json
            data = {
                "output_dir": self.output_dir,
                "profile": self.combo_profile.currentText(),
                "batch_input": self.lbl_batch_in.text(),
                "res_dataset": self.lbl_res_dataset.text(),
                "res_compare": self.lbl_res_compare.text(),
                "watch_dir": self.lbl_watch_dir.text(),
                "batch_resume": self.chk_batch_resume.isChecked(),
                "theme": self.theme_name,
                "outputs": self.combo_outputs.currentText() if hasattr(self, "combo_outputs") else "",
                "recent_inputs": self.recent_inputs[:10],
                "fig_style": self.combo_fig_style.currentData() if hasattr(self, "combo_fig_style") else "",
                "table_style": self.combo_table_style.currentText() if hasattr(self, "combo_table_style") else "",
                "last_input": self.video_path or "",
            }
            os.makedirs(os.path.dirname(self.settings_path), exist_ok=True)
            with open(self.settings_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass  # never let persistence failure break the app

    def _apply_session(self):
        s = self.session
        if not s:
            return
        prof = s.get("profile")
        if prof and prof in PROFILES:
            self.combo_profile.setCurrentText(PROFILES[prof].name)
        outs = s.get("outputs")
        if outs and hasattr(self, "combo_outputs"):
            self.combo_outputs.setCurrentText(outs)
        if hasattr(self, "combo_fig_style"):
            i = self.combo_fig_style.findData(s.get("fig_style", "journal"))
            if i >= 0:
                self.combo_fig_style.setCurrentIndex(i)
            if s.get("table_style"):
                self.combo_table_style.setCurrentText(s["table_style"])
            self._apply_output_styles()
        last = s.get("last_input")
        if last and os.path.exists(last):
            self.set_input(last, quiet=True)
        for key, widget in (("batch_input", self.lbl_batch_in),
                            ("res_dataset", self.lbl_res_dataset),
                            ("res_compare", self.lbl_res_compare),
                            ("watch_dir", self.lbl_watch_dir)):
            val = s.get(key)
            if val and val not in ("None", "None selected") and os.path.isdir(val):
                widget.setText(val)
        if os.path.isdir(self.output_dir):
            self.lbl_out_path.setText(self.output_dir)
            self.lbl_batch_out.setText(self.output_dir)
        self.chk_batch_resume.setChecked(bool(s.get("batch_resume", True)))
        self.log("Session restored.")

    def closeEvent(self, event):
        self._save_session()
        super().closeEvent(event)

    # --- Logic ---
    def log(self, msg):
        self.log_box.append(f"{time.strftime('%H:%M:%S')}  {msg}")
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def refresh_saliency_status(self):
        """Show whether the deep saliency model is actually available."""
        grp = self.lbl_sal_status.parentWidget()
        if _weights.available("unisal"):
            self.lbl_sal_status.setText("unisal ready")
            self._set_top_backend("SALIENCY unisal", warn=False)
            self.btn_dl_weights.setVisible(False)
            # The top bar already says it; the panel only appears when
            # something needs doing.
            if isinstance(grp, QGroupBox):
                grp.setVisible(False)
        else:
            self.lbl_sal_status.setText(
                "UNISAL weights missing. Runs fall back to spectral residual "
                "(logged and written to the manifest).")
            self._set_top_backend("SALIENCY spectral_residual (fallback)", warn=True)
            self.btn_dl_weights.setVisible(True)
            if isinstance(grp, QGroupBox):
                grp.setVisible(True)

    def start_weights_download(self):
        self.btn_dl_weights.setEnabled(False)
        self.log("Downloading attention-model weights (UNISAL 15 MB, U2Net 176 MB)...")
        self.dl_worker = WeightsDownloadWorker()
        self.dl_worker.progress_signal.connect(self.on_progress)
        self.dl_worker.finished_signal.connect(self.on_weights_downloaded)
        self.dl_worker.start()

    def on_weights_downloaded(self, ok, msg):
        self.btn_dl_weights.setEnabled(True)
        self.log(msg if ok else "Error: " + msg)
        self.refresh_saliency_status()
        if ok:
            self.status_bar.showMessage("Model weights ready")
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("%p%")

    def _set_run_buttons_enabled(self, enabled: bool):
        for b in (self.btn_run, self.btn_run_batch, self.btn_run_yt):
            b.setEnabled(enabled)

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
            except Exception:
                self.lbl_gpu.setText("GPU Err")
        else:
            self.lbl_gpu.setText("GPU N/A")
            self.bar_gpu.setValue(0)

    def on_profile_change(self, text):
        if text in PROFILES:
            prof = PROFILES[text]
            self.lbl_desc.setText("NOT COMPARABLE - quick look only"
                                  if not prof.comparable else "")
            self.lbl_desc.setVisible(not prof.comparable)
            self.combo_profile.setToolTip(tip(prof.name, prof.description,
                "Film, Game, Trailer and Stills measure identically, so their "
                "results can be pooled and compared."))
            self.tabs_custom.setVisible(text == "Custom")
            self.lbl_progress_hint.setText("Idle.")
            self._show_measurement(prof)
            if hasattr(self, "btn_vid_folder"):
                self.btn_vid_folder.setVisible(prof.name == "Stills")

    def select_video(self):
        start = os.path.dirname(self.video_path) if self.video_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select media", start,
            "Media (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)")
        if path:
            self.set_input(path)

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
            self.log("ERROR Select a video, image or image folder first (Ctrl+O).")
            return

        self._set_run_buttons_enabled(False)
        self.btn_open_out.setEnabled(False)
        self.log(f"Run  {self.combo_profile.currentText()}  {self.video_path}")
        self.progress_bar.setValue(0)
        self.lbl_progress_hint.setText("Analysing.")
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
            pc.frames_per_scene = self.spin_frames_scene.value()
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

        self.worker = AnalysisWorker(self.combo_profile.currentText(), self.video_path,
                                     self.output_dir, custom_obj,
                                     outputs=self._output_level())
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
            self.log("Error: Select a valid input folder.")
            return
        
        self._set_run_buttons_enabled(False)
        self.btn_stop_batch.setEnabled(True)
        profile = self.combo_profile.currentText()

        if self.chk_batch_watch.isChecked():
            # Same folder, but stay running and pick up new drops.
            self.log(f"Watching {inp} — new recordings will be analyzed "
                     f"automatically ({profile}). Press Stop to end.")
            self.lbl_progress_hint.setText(
                "Watch mode active. Drop recordings into the folder; each is "
                "analyzed once it finishes writing, then moved to _done/.")
            self.worker = WatchWorker(inp, self.output_dir, profile)
            self.worker.progress_signal.connect(self.on_progress)
            self.worker.finished_signal.connect(self.on_watch_finished)
            self.worker.error_signal.connect(self.on_error)
            self.worker.start()
            return

        self.log(f"Batch  {profile}  {inp}")
        self.lbl_progress_hint.setText("Batch running.")
        self.run_start_time = time.time()
        self.worker = BatchWorker(inp, self.output_dir, profile,
                                  resume=self.chk_batch_resume.isChecked(),
                                  outputs=self._output_level())
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.finished_signal.connect(self.on_batch_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    # ---------- Research pipeline ----------
    def _research_dataset(self):
        """Dataset folder for research steps; falls back to the global output dir."""
        p = self.lbl_res_dataset.text()
        if p and p != "None selected" and os.path.isdir(p):
            return p
        if os.path.isdir(self.output_dir):
            self.log(f"No dataset folder chosen — using output folder: {self.output_dir}")
            return self.output_dir
        return None

    def _research_compare(self):
        p = self.lbl_res_compare.text()
        return p if (p and p != "None selected" and os.path.isdir(p)) else None

    def _all_research_buttons(self):
        return [self.btn_corpus_init, self.btn_corpus_check, self.btn_run_pipeline,
                self.btn_robustness, self.btn_dl_mit, self.btn_validate_sal,
                self.btn_calibrate]

    def _run_research(self, args, label, busy_hint=None):
        if getattr(self, "research_worker", None) and self.research_worker.isRunning():
            self.log("A research step is already running — wait or press Stop.")
            return
        for b in self._all_research_buttons():
            b.setEnabled(False)
        self.btn_res_stop.setEnabled(True)
        self.log(f"▶ {label} ...")
        if busy_hint:
            self.lbl_progress_hint.setText(busy_hint)
        self.progress_bar.setRange(0, 0)          # indeterminate while running
        self.research_worker = CommandWorker(args, label)
        self.research_worker.line_signal.connect(self.log)
        self.research_worker.finished_signal.connect(self.on_research_finished)
        self.research_worker.start()

    def on_research_finished(self, code, label):
        for b in self._all_research_buttons():
            b.setEnabled(True)
        self.btn_res_stop.setEnabled(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if code == 0 else 0)
        if code == 0:
            self.log(f"{label} finished.")
            self.status_bar.showMessage(f"{label} complete")
            ds = self._research_dataset()
            if ds:
                self.last_output_dir = ds
                self.btn_open_out.setEnabled(True)
        else:
            self.log(f"Error: {label} failed (exit {code}). See the log above.")
            self.status_bar.showMessage(f"{label} failed")

    def stop_research_task(self):
        if getattr(self, "research_worker", None) and self.research_worker.isRunning():
            self.research_worker.stop()
            self.btn_res_stop.setEnabled(False)
            self.log("Stopping current research step...")

    # ---------- studies ----------
    def _current_study(self):
        s = self.combo_study.currentText().strip()
        return s or None

    def refresh_studies(self):
        """List study folders under the dataset."""
        ds = self._research_dataset()
        self.combo_study.clear()
        if not ds:
            return
        sdir = os.path.join(ds, "studies")
        if os.path.isdir(sdir):
            names = sorted(n for n in os.listdir(sdir)
                           if os.path.isdir(os.path.join(sdir, n)))
            self.combo_study.addItems([""] + names)
            self.log(f"Found {len(names)} study/studies in {sdir}")
        else:
            self.log("No studies yet — click 'New Study' to create one.")

    def run_study_new(self):
        ds = self._research_dataset()
        if not ds:
            self.log("Error: Select a dataset folder first.")
            return
        from PyQt6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "New Study",
                                        "Short name (e.g. pacing, saturation):")
        if not ok or not name.strip():
            return
        question, _ = QInputDialog.getText(self, "New Study",
                                           "Research question for this article:")
        args = ["-m", "chromanator", "study", "new", "-d", ds, "-n", name.strip()]
        if question.strip():
            args += ["-q", question.strip()]
        self._run_research(args, f"Create study '{name.strip()}'")
        self.combo_study.setCurrentText(name.strip())

    def open_study_protocol(self):
        ds = self._research_dataset()
        study = self._current_study()
        if not ds or not study:
            self.log("Error: Select a dataset folder and a study first.")
            return
        path = os.path.join(ds, "studies", study, "protocol.md")
        if not os.path.exists(path):
            self.log(f"No protocol at {path} — create the study first.")
            return
        try:
            os.startfile(path)
            self.log(f"Opened {path} — fill in the sampling rule before analyzing.")
        except Exception as e:
            self.log(f"Could not open protocol: {e}")

    def run_study_check(self):
        ds = self._research_dataset()
        study = self._current_study()
        if not ds or not study:
            self.log("Error: Select a dataset folder and a study first.")
            return
        self._run_research(["-m", "chromanator", "study", "check", "-d", ds, "-n", study],
                           f"Check study '{study}'")

    def run_corpus_init(self):
        ds = self._research_dataset()
        if not ds:
            self.log("Error: Select a dataset folder first.")
            return
        self._run_research(["-m", "chromanator", "corpus", "init", "-d", ds],
                           "Create/update corpus.csv")

    def run_corpus_check(self):
        ds = self._research_dataset()
        if not ds:
            self.log("Error: Select a dataset folder first.")
            return
        self._run_research(["-m", "chromanator", "corpus", "check", "-d", ds], "Check corpus")

    def open_corpus_file(self):
        ds = self._research_dataset()
        if not ds:
            self.log("Error: Select a dataset folder first.")
            return
        path = os.path.join(ds, "corpus.csv")
        if not os.path.exists(path):
            self.log("corpus.csv does not exist yet — click 'Create / Update corpus.csv'.")
            return
        try:
            os.startfile(path)
            self.log(f"Opened {path}")
        except Exception as e:
            self.log(f"Could not open corpus.csv: {e}")

    def run_full_pipeline(self):
        ds = self._research_dataset()
        if not ds:
            self.log("Error: Select a dataset folder first.")
            return
        args = ["-m", "chromanator", "run", "-o", ds, "--skip-analysis"]
        study = self._current_study()
        if study:
            args += ["--study", study]
        cmp_dir = self._research_compare()
        if cmp_dir:
            args += ["--compare", cmp_dir]
            label = "Results + statistics (two-group comparison)"
        else:
            label = "Results + article outputs (single group)"
        if study:
            label += f" — study '{study}'"
        self._run_research(args, label,
                           "Building master dataset, charts, statistics and "
                           "article-ready files.")

    def run_robustness(self):
        ds = self._research_dataset()
        if not ds:
            self.log("Error: Select a dataset folder first.")
            return
        out = os.path.join(ds, "robustness_report.csv")
        self._run_research(
            ["-m", "chromanator", "robustness", "-i", ds, "-n", "50", "-o", out],
            "Backend robustness check",
            "Comparing metrics under both saliency backends.")

    def run_download_mit(self):
        self._run_research(
            ["-m", "chromanator", "validate-saliency", "--download", "-d", "data/mit1003"],
            "Download eye-tracking dataset (~245 MB)",
            "Downloading MIT1003 benchmark. This runs once.")

    def run_validate_saliency(self):
        ds = self._research_dataset() or os.getcwd()
        out = os.path.join(ds, "saliency_validation")
        self._run_research(
            ["-m", "chromanator", "validate-saliency", "-d", "data/mit1003", "-n", "120",
             "-o", out],
            "Saliency validation vs human fixations",
            "Scoring the attention model against human eye-tracking data.")

    def run_calibrate(self):
        ds = self._research_dataset()
        if not ds:
            self.log("Error: Select a dataset folder first.")
            return
        from chromanator.analysis.aggregate import find_master
        master = find_master(ds)
        if not os.path.exists(master):
            self.log("Error: master_data.csv not found — run step 2 first.")
            return
        self._run_research(["-m", "chromanator", "calibrate", "-i", master],
                           "Calibrate report language")

    def start_watch(self):
        wdir = self.lbl_watch_dir.text()
        if wdir == "None selected" or not os.path.isdir(wdir):
            self.log("Error: Select a valid folder to watch.")
            return
        self._set_run_buttons_enabled(False)
        self.btn_watch_start.setEnabled(False)
        self.btn_watch_stop.setEnabled(True)
        self.log(f"Watching {wdir} — drop videos in; they analyze automatically.")
        self.lbl_progress_hint.setText(
            "Watch mode active. New recordings are analyzed as soon as they finish writing.")
        self.worker = WatchWorker(wdir, self.output_dir, self.combo_profile.currentText())
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.finished_signal.connect(self.on_watch_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    def stop_watch(self):
        if isinstance(self.worker, WatchWorker) and self.worker.isRunning():
            self.worker.stop_requested = True
            self.btn_watch_stop.setEnabled(False)
            self.log("Stopping watch mode after the current file...")

    def on_watch_finished(self, res):
        self._set_run_buttons_enabled(True)
        self.btn_watch_start.setEnabled(True)
        self.btn_watch_stop.setEnabled(False)
        self.log(f"Watch stopped. {res.get('completed', 0)} analyzed, "
                 f"{res.get('failed', 0)} failed.")
        if os.path.isdir(self.output_dir):
            self.last_output_dir = self.output_dir
            self.btn_open_out.setEnabled(True)
        self.status_bar.showMessage("Watch mode stopped")

    def stop_batch(self):
        if isinstance(self.worker, BatchWorker) and self.worker.isRunning():
            self.worker.stop_requested = True
            self.btn_stop_batch.setEnabled(False)
            self.log("Stop requested — finishing the current video, then stopping. "
                     "(Progress is checkpointed; you can resume later.)")

    def start_yt(self):
        lines = [ln for ln in self.txt_yt_url.toPlainText().splitlines() if ln.strip()]
        if not lines:
            self.log("Error: Enter at least one YouTube URL.")
            return

        self._set_run_buttons_enabled(False)
        self.btn_stop_yt.setEnabled(True)
        n = len([ln for ln in lines if not ln.strip().startswith('#')])
        self.log(f"Starting YouTube queue ({n} line(s), profile: {self.combo_profile.currentText()})...")
        self.lbl_progress_hint.setText("YouTube queue: download, analyse, delete; one video at a time.")
        browser = self._selected_cookie_browser()
        if browser:
            self.log(f"Using {browser} cookies for age-restricted videos "
                     f"(close {browser} first if it fails).")
        self.worker = YouTubeWorker(lines, self.combo_profile.currentText(),
                                    self.output_dir, cookies_from_browser=browser)
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.finished_signal.connect(self.on_yt_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    def on_cookie_source_changed(self, text):
        """Pick a cookies.txt file, or clear it when a browser is chosen."""
        if text.startswith("cookies.txt"):
            path, _ = QFileDialog.getOpenFileName(
                self, "Select cookies.txt", "", "Cookies (*.txt);;All files (*)")
            if path:
                self.cookie_file = path
                self.lbl_cookie_file.setText(os.path.basename(path))
                os.environ["CHROMANATOR_COOKIES"] = path
                self.log(f"Using cookie file: {path}")
            else:
                self.combo_cookies.setCurrentIndex(0)
        else:
            self.cookie_file = None
            self.lbl_cookie_file.setText("")
            os.environ.pop("CHROMANATOR_COOKIES", None)

    def _selected_cookie_browser(self):
        """Return the yt-dlp browser key, or None for auto/none."""
        text = self.combo_cookies.currentText()
        if text.startswith(("Not needed", "cookies.txt")):
            return None
        return text.split()[0].lower()

    def stop_yt(self):
        if isinstance(self.worker, YouTubeWorker) and self.worker.isRunning():
            self.worker.stop_requested = True
            self.btn_stop_yt.setEnabled(False)
            self.log("Stop requested — finishing the current video, then stopping.")

    def start_compare(self):
        fa = self.lbl_fa.text()
        fb = self.lbl_fb.text()
        if not os.path.exists(fa) or not os.path.exists(fb):
            self.log("Error: Select both Folder A and Folder B.")
            return
            
        self.btn_run_cmp.setEnabled(False)
        name_a = os.path.basename(os.path.normpath(fa)).replace("_", " ")[:20]
        name_b = os.path.basename(os.path.normpath(fb)).replace("_", " ")[:20]
        self.log(f"Generating Comparison: {name_a} vs {name_b}...")
        out_charts = os.path.join(self.output_dir, f"Comparison_{name_a}_vs_{name_b}".replace(" ", "_"))
        self.worker = ComparisonWorker(fa, fb, out_charts)
        self.worker.finished_signal.connect(self.on_figures_finished)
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
            self.log("Error: No video selected.")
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
        self.lbl_progress_hint.setText("Generating artworks.")
        self.worker = ArtWorker(path)
        self.worker.finished_signal.connect(self.on_art_finished)
        self.worker.start()

    def select_analysis_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select Analysis Output Folder")
        if path:
            self.lbl_analysis_path.setText(path)
            self.log(f"Analysis Folder Selected: {path}")

    def start_corpus_figures(self):
        path = self.lbl_analysis_path.text()
        if path == "None selected" or not os.path.exists(path):
            self.log("Error: Select a valid primary analysis output folder.")
            return
            
        path2 = self.lbl_analysis_path2.text()
        second_dir = path2 if (path2 != "None selected" and os.path.exists(path2)) else None

        self.btn_run_figures_vis.setEnabled(False)
        self.log(f"Generating dataset figures for: {os.path.basename(path)}...")
        self.lbl_progress_hint.setText("Generating figures.")
        self.worker = CorpusFiguresWorker(path, second_dir)
        self.worker.finished_signal.connect(self.on_corpus_figures_finished)
        self.worker.start()

    def on_corpus_figures_finished(self, msg):
        self.btn_run_figures_vis.setEnabled(True)
        self.log(f"{msg}")
        self.status_bar.showMessage("Visuals Generated")

    def on_social_finished(self, msg):
        self.btn_gen_card.setEnabled(True)
        self.log(f"{msg}")
        self.status_bar.showMessage("Card Generated")

    def on_art_finished(self, msg):
        self.btn_gen_art.setEnabled(True)
        self.log(f"DONE: {msg}")
        self.status_bar.showMessage("Art Generated")

    def on_batch_finished(self, res):
        self._set_run_buttons_enabled(True)
        self.btn_stop_batch.setEnabled(False)
        msg = f"Batch done: {res['success']} ok, {res['failed']} failed"
        if getattr(self, "run_start_time", None):
            d = time.time() - self.run_start_time
            msg += f" in {int(d // 60)}m {int(d % 60):02d}s"
        self.log(f"{msg}.")
        if os.path.isdir(self.output_dir):
            self.last_output_dir = self.output_dir
            self.btn_open_out.setEnabled(True)
        self.status_bar.showMessage(msg)
        self.progress_bar.setFormat("Done")
        self._notify("Batch finished", msg)

    def on_yt_finished(self, res):
        self._set_run_buttons_enabled(True)
        self.btn_stop_yt.setEnabled(False)
        done, total, failed = res.get('completed', 0), res.get('total', 0), res.get('failed', 0)
        self.log(f"YouTube queue finished: {done}/{total} analyzed, {failed} failed.")
        for err in res.get('errors', []):
            self.log(f"  {err}")
        req, act = res.get('requested'), res.get('active')
        if req and act and act != req:
            self.log(f"Warning: SALIENCY FALLBACK during queue: requested '{req}', ran '{act}'.")
        if os.path.isdir(self.output_dir):
            self.last_output_dir = self.output_dir
            self.btn_open_out.setEnabled(True)
        self.status_bar.showMessage("YouTube Queue Complete")

    def on_figures_finished(self, msg):
        self.btn_run_cmp.setEnabled(True)
        self.log(f"{msg}")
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

        msg = f"Done in {time_str}"
        if res.get("type") == "image_set":
            msg += f" ({res.get('images', 0)} images)"

        # Surface which saliency backend ACTUALLY ran (methodology honesty)
        req, act = res.get('requested'), res.get('active')
        if act:
            if req and act != req:
                self.log(f"Warning: SALIENCY FALLBACK: requested '{req}' but ran with "
                         f"'{act}'. {res.get('message', '')}")
                self.log("Warning: Note this in your methodology, or download the model "
                         "weights (sidebar) and re-run.")
            else:
                self.log(f"Saliency backend used: {act}")
            if res.get('fallback_count', 0) > 0:
                self.log(f"Warning: Runtime fallbacks on {res['fallback_count']} frame(s).")

        out_dir = res.get('output_dir')
        if out_dir and os.path.isdir(out_dir):
            self.last_output_dir = out_dir
            self.btn_open_out.setEnabled(True)
            self._report_scene_quality(out_dir)

        self.status_bar.showMessage(msg)
        self.log(f"{msg}  ->  {out_dir}")
        self._set_run_buttons_enabled(True)
        self._notify("Analysis finished", f"{os.path.basename(str(out_dir))}: {msg}")

    def _report_scene_quality(self, out_dir):
        """Surface data-quality facts the user would otherwise have to dig for."""
        try:
            import pandas as pd
            import json
            csv_p = os.path.join(out_dir, "Data", "scenes.csv")
            if not os.path.exists(csv_p):
                return
            df = pd.read_csv(csv_p)
            if 'low_signal' in df.columns:
                n = int(df['low_signal'].fillna(False).astype(bool).sum())
                if n:
                    self.log(f"Warning: {n}/{len(df)} scenes are near-black (fades/title "
                             f"cards) — flagged and excluded from statistics.")
            if 'avg_L_sd_within' in df.columns and df['avg_L_sd_within'].notna().any():
                sd = float(df['avg_L_sd_within'].mean())
                if sd > 12:
                    self.log(f"Warning: High within-scene variation (mean SD L*={sd:.1f}): "
                             f"scenes are visually unstable — consider raising "
                             f"Frames per Scene or cut sensitivity.")
            man_p = os.path.join(out_dir, "Data", "manifest.json")
            if os.path.exists(man_p):
                man = json.load(open(man_p, encoding="utf-8"))
                lb = man.get("letterbox_crop", {})
                if lb.get("top") or lb.get("left"):
                    self.log(f"Letterbox removed: top/bottom {lb.get('top',0)}/"
                             f"{lb.get('bottom',0)} px, left/right {lb.get('left',0)}/"
                             f"{lb.get('right',0)} px.")
                if man.get("source", {}).get("possible_hdr"):
                    self.log("Warning: Source may be HDR — colour values are not directly "
                             "comparable with SDR sources. Note in limitations.")
        except Exception:
            pass

    def open_last_output(self):
        if self.last_output_dir and os.path.isdir(self.last_output_dir):
            os.startfile(self.last_output_dir)

    def on_error(self, err):
        self.log(f"Error: {err}")
        self.status_bar.showMessage("Analysis Failed")
        self.progress_bar.setFormat("Failed — see log")
        self._set_run_buttons_enabled(True)
        self.btn_stop_batch.setEnabled(False)

def main():
    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows the Chromanator icon
        # instead of the Python one.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "Chromanator.ResearchTool")
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    if os.path.isfile(ICON_PATH):
        app.setWindowIcon(QIcon(ICON_PATH))
    try:
        import json as _json
        _sess = _json.load(open(session_file(), encoding="utf-8"))
        _theme = _sess.get("theme", DEFAULT_THEME)
    except Exception:
        _theme = DEFAULT_THEME
    apply_theme(app, _theme if _theme in THEMES else DEFAULT_THEME)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
