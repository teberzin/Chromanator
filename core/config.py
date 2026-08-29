from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class OutputConfig:
    # Folder structure
    save_aesthetic: bool = True     # outputs/.../Visuals_Aesthetic
    save_data_vis: bool = True      # outputs/.../Visuals_Data
    save_reports: bool = True       # outputs/.../Reports
    
    # Specific Assets
    export_frames: bool = True      # Save original keyframes
    export_overlays: bool = False   # Save saliency overlays
    export_scene_palettes: bool = True # Save per-scene palette strips
    export_barcode_saliency: bool = True
    export_barcode_dominant: bool = True
    export_methodology: bool = False # Save 4-panel grid (Methodology)
    export_csv: bool = True         # Save scenes.csv, palettes.csv
    export_json: bool = True        # Save manifest.json
    export_txt: bool = False        # Save narrative text report
    export_color_script: bool = True # Save full-length color script (massive stitched image)

    @property
    def export_luts(self) -> bool:
        """Legacy compatibility"""
        return self.export_scene_palettes or self.export_barcode_saliency or self.export_barcode_dominant

@dataclass
class ProcessingConfig:
    # Performance
    max_resolution: int = 720       # Downscale for analysis speed
    use_gpu: bool = True
    batch_size: int = 1
    resume_run: bool = True
    
    # Saliency
    saliency_backend: str = "u2net" # u2net, spectral_residual
    saliency_roi_percent: int = 15
    
    # Weighting (The "Thesis Model")
    weight_center: bool = True
    weight_contrast: bool = True
    weight_chroma: bool = True
    weight_motion: bool = False
    
    # Scene Detection
    cut_sensitivity: int = 28       # 1-100
    min_scene_duration: float = 2.0
    speed_multiplier: float = 1.0   # 1.0 = Normal, 10.0 = 10x faster (skip frames)

    # Scene sampling: how many frames represent a scene's colour.
    # 1 = legacy single midpoint keyframe (one arbitrary instant stands in for
    # the whole scene). >1 samples evenly across the scene and averages the
    # metrics, which is far more robust to lighting changes within a shot.
    frames_per_scene: int = 3

    # Scene quality: scenes whose ROI lightness falls below this are fades,
    # black frames or title cards rather than art direction. They are still
    # analyzed and written to the CSV, but flagged (low_signal=True) so the
    # statistics can exclude them instead of averaging blackness into a title.
    low_signal_L: float = 5.0
    
    # Color
    palette_k: int = 8
    
    # Gameplay Specific
    detect_hud: bool = False        # Auto-detect and mask static overlays (HUDs)

    # Manual HUD regions, as normalized (x0, y0, x1, y1) in 0..1 of the frame.
    # Automatic detection reliably catches HUD chrome and containered widgets,
    # but a bar that sweeps its entire track, or bare text with no container,
    # varies too much to be found by temporal statistics. When a game's HUD
    # layout is known, declaring it here is exact and reproducible.
    # Example: [(0.0, 0.88, 0.30, 1.0)] masks a bottom-left widget.
    hud_regions: Optional[List[tuple]] = None

@dataclass
class Profile:
    name: str
    description: str
    outputs: OutputConfig
    processing: ProcessingConfig

# ==============================================================================
# PROFILES
# ==============================================================================

# 1. CINEMATIC (Formerly Academic)
CINEMATIC_PROFILE = Profile(
    name="Cinematic",
    description="Optimized for Movies/TV. Full analysis with methodology grids, text reports, and detailed CSVs.",
    outputs=OutputConfig(
        save_aesthetic=True,
        save_data_vis=True,
        save_reports=True,
        export_frames=True,
        export_overlays=True,
        export_scene_palettes=True,
        export_barcode_saliency=True,
        export_barcode_dominant=True,
        export_methodology=True,
        export_csv=True,
        export_json=True,
        export_txt=True,
        export_color_script=True
    ),
    processing=ProcessingConfig(
        max_resolution=720,
        use_gpu=True,
        resume_run=True,
        saliency_backend="u2net",
        saliency_roi_percent=25,
        weight_center=True,
        weight_contrast=True,
        weight_chroma=True,
        weight_motion=False,
        cut_sensitivity=30,
        min_scene_duration=2.0,
        frames_per_scene=3,
        palette_k=10,
        detect_hud=False
    )
)

# 2. GAMEPLAY
GAMEPLAY_PROFILE = Profile(
    name="Gameplay",
    description="Optimized for Games. Removes HUDs/Static UI elements automatically and accounts for motion.",
    outputs=OutputConfig(
        save_aesthetic=True,
        save_data_vis=True,
        save_reports=True,
        export_frames=True,
        export_overlays=True,
        export_scene_palettes=True,
        export_barcode_saliency=True,
        export_barcode_dominant=True,
        export_methodology=True,
        export_csv=True,
        export_json=True,
        export_txt=True,
        export_color_script=True
    ),
    processing=ProcessingConfig(
        max_resolution=720,
        use_gpu=True,
        resume_run=True,
        saliency_backend="u2net",
        saliency_roi_percent=25,
        weight_center=True,
        weight_contrast=True,
        weight_chroma=True,
        weight_motion=True,
        cut_sensitivity=35,
        min_scene_duration=1.5,
        frames_per_scene=3,
        palette_k=10,
        detect_hud=True
    )
)

# 3. DEBUG
DEBUG_PROFILE = Profile(
    name="Debug",
    description="Fast test run. Low res, minimal outputs, first 5 scenes only.",
    outputs=OutputConfig(
        save_aesthetic=True,
        save_data_vis=True,
        save_reports=False,
        export_frames=True,
        export_overlays=True,
        export_scene_palettes=True,
        export_barcode_saliency=True,
        export_barcode_dominant=True,
        export_methodology=False,
        export_csv=True,
        export_json=True,
        export_txt=False,
        export_color_script=False
    ),
    processing=ProcessingConfig(
        max_resolution=360,
        use_gpu=True,
        resume_run=False,
        saliency_backend="spectral_residual",
        saliency_roi_percent=30,
        weight_center=True,
        weight_contrast=False,
        weight_chroma=False,
        cut_sensitivity=40,
        min_scene_duration=4.0,
        frames_per_scene=1,
        palette_k=6,
        detect_hud=False
    )
)

# 4. CUSTOM
CUSTOM_PROFILE = Profile(
    name="Custom",
    description="Manual control over all parameters.",
    outputs=OutputConfig(
        save_aesthetic=True,
        save_data_vis=True,
        save_reports=True,
        export_frames=True,
        export_overlays=True,
        export_scene_palettes=True,
        export_barcode_saliency=True,
        export_barcode_dominant=True,
        export_methodology=True,
        export_csv=True,
        export_json=True,
        export_txt=True,
        export_color_script=True
    ),
    processing=ProcessingConfig(
        max_resolution=720,
        use_gpu=True,
        resume_run=True,
        saliency_backend="u2net",
        saliency_roi_percent=25,
        weight_center=True,
        weight_contrast=True,
        weight_chroma=True,
        cut_sensitivity=30,
        min_scene_duration=2.0,
        frames_per_scene=3,
        palette_k=10,
        detect_hud=False
    )
)



PROFILES = {
    "Cinematic": CINEMATIC_PROFILE,
    "Gameplay": GAMEPLAY_PROFILE,
    "Debug": DEBUG_PROFILE,
    "Custom": CUSTOM_PROFILE
}
