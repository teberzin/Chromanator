from dataclasses import dataclass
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

@dataclass
class ProcessingConfig:
    # Performance
    max_resolution: int = 720       # Downscale for analysis speed
    use_gpu: bool = True
    batch_size: int = 1
    resume_run: bool = True
    # Worker threads for per-scene colour maths (0 = automatic). Performance
    # only: results are identical for any value.
    scene_workers: int = 0
    
    # Attention model: unisal (eye-fixation model, validated default), u2net
    # (salient-object segmenter), spectral_residual or fine_grained (model-free)
    saliency_backend: str = "unisal"
    saliency_roi_percent: int = 15

    # Optional modulators that multiply the attention map. Off by default: on
    # held-out MIT1003 images they did not improve agreement with human gaze,
    # and weight_chroma biased measured chroma upward (+1.2 C*), i.e. it
    # partly measures itself. See docs/validation.md.
    weight_center: bool = False
    weight_contrast: bool = False
    weight_chroma: bool = False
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

    # Hue is undefined for near-neutral colours: pixels with C* below this
    # are excluded from the hue histogram and reported as achromatic_share.
    achromatic_chroma: float = 6.0
    
    # Gameplay Specific
    detect_hud: bool = False        # Auto-detect and mask static overlays (HUDs)

    # Manual HUD regions, as normalized (x0, y0, x1, y1) in 0..1 of the frame.
    # Automatic detection reliably catches HUD chrome and containered widgets,
    # but a bar that sweeps its entire track, or bare text with no container,
    # varies too much to be found by temporal statistics. When a game's HUD
    # layout is known, declaring it here is exact and reproducible.
    # Example: [(0.0, 0.88, 0.30, 1.0)] masks a bottom-left widget.
    hud_regions: Optional[List[tuple]] = None

    # Analyse at most this many segments, spread evenly across the title
    # (0 = all). Used by Preview only; such runs are not comparable.
    max_scenes: int = 0

@dataclass
class Profile:
    name: str
    description: str
    outputs: OutputConfig
    processing: ProcessingConfig
    # What the source is. Recorded in manifest.json and used as the group
    # label when neither corpus.csv nor the folder name says otherwise.
    content_type: str = "film"
    # False for quick looks whose settings differ from the research instrument.
    comparable: bool = True

# ==============================================================================
# OUTPUT LEVELS
#
# Outputs never change a measured value, so they can be chosen freely per run.
#   data      scenes.csv, palettes, manifest. Fastest; for large batches.
#   standard  + keyframes, palette strips, barcodes, colour script, hue charts.
#   full      + saliency overlays, methodology grids, narrative text report.
# ==============================================================================
def make_outputs(level: str = "full") -> OutputConfig:
    level = (level or "full").lower()
    if level == "data":
        return OutputConfig(
            save_aesthetic=False, save_data_vis=False, save_reports=False,
            export_frames=False, export_overlays=False,
            export_scene_palettes=False, export_barcode_saliency=False,
            export_barcode_dominant=False, export_methodology=False,
            export_csv=True, export_json=True, export_txt=False,
            export_color_script=False)
    if level == "standard":
        return OutputConfig(
            save_aesthetic=True, save_data_vis=True, save_reports=False,
            export_frames=True, export_overlays=False,
            export_scene_palettes=True, export_barcode_saliency=True,
            export_barcode_dominant=True, export_methodology=False,
            export_csv=True, export_json=True, export_txt=False,
            export_color_script=True)
    return OutputConfig(
        save_aesthetic=True, save_data_vis=True, save_reports=True,
        export_frames=True, export_overlays=True,
        export_scene_palettes=True, export_barcode_saliency=True,
        export_barcode_dominant=True, export_methodology=True,
        export_csv=True, export_json=True, export_txt=True,
        export_color_script=True)


OUTPUT_LEVELS = ("data", "standard", "full")


# ==============================================================================
# THE RESEARCH INSTRUMENT
#
# Every comparable preset measures with exactly these settings. Presets differ
# only in content handling (HUD masking) and in what they export, so a film,
# a game, a trailer and a set of stills analysed with their own presets can be
# pooled and compared directly.
# ==============================================================================
def standard_processing(**content) -> ProcessingConfig:
    return ProcessingConfig(
        max_resolution=720,
        use_gpu=True,
        resume_run=True,
        saliency_backend="unisal",
        saliency_roi_percent=25,
        weight_center=False,
        weight_contrast=False,
        weight_chroma=False,
        weight_motion=False,
        cut_sensitivity=30,
        min_scene_duration=2.0,
        frames_per_scene=3,
        palette_k=10,
        **content,
    )


# ==============================================================================
# PRESETS
# ==============================================================================
FILM_PROFILE = Profile(
    name="Film",
    description="Films and series. Standard instrument, all outputs.",
    outputs=make_outputs("full"),
    processing=standard_processing(detect_hud=False),
    content_type="film",
)

GAME_PROFILE = Profile(
    name="Game",
    description=("Gameplay capture. Standard instrument; static HUD is detected "
                 "and excluded from every measurement."),
    outputs=make_outputs("full"),
    processing=standard_processing(detect_hud=True),
    content_type="game",
)

TRAILER_PROFILE = Profile(
    name="Trailer",
    description=("Trailers and promotional cuts. Standard instrument; title "
                 "cards and black frames are flagged as low-signal."),
    outputs=make_outputs("full"),
    processing=standard_processing(detect_hud=False),
    content_type="trailer",
)

STILLS_PROFILE = Profile(
    name="Stills",
    description=("Image sets (key art, screenshots, posters). Each folder of "
                 "images is one title; each image is one row. No temporal metrics."),
    outputs=make_outputs("standard"),
    processing=standard_processing(detect_hud=False),
    content_type="stills",
)

PREVIEW_PROFILE = Profile(
    name="Preview",
    description=("Quick look: 360p, fast saliency, 12 segments spread across the "
                 "title. Not comparable with research runs."),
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
        detect_hud=False,
        max_scenes=12,
    ),
    content_type="preview",
    comparable=False,
)

CUSTOM_PROFILE = Profile(
    name="Custom",
    description="Every parameter set by hand. Comparable only with titles measured identically.",
    outputs=make_outputs("full"),
    processing=standard_processing(detect_hud=False),
    content_type="film",
)

# Backwards-compatible names used by scripts and older manifests.
CINEMATIC_PROFILE = FILM_PROFILE
GAMEPLAY_PROFILE = GAME_PROFILE
DEBUG_PROFILE = PREVIEW_PROFILE

# ==============================================================================
# COMPARABILITY
#
# Settings that change WHAT IS MEASURED. Two groups compared statistically must
# share every one of these, or a difference between them may come from the
# instrument rather than the material (e.g. a higher cut sensitivity mechanically
# raises the segment rate). Content-handling options such as detect_hud,
# hud_regions or resume_run are deliberately NOT listed: HUD masking only
# removes interface pixels, which films do not have.
# ==============================================================================
MEASUREMENT_KEYS = [
    "max_resolution", "saliency_backend", "saliency_roi_percent",
    "weight_center", "weight_contrast", "weight_chroma", "weight_motion",
    "cut_sensitivity", "min_scene_duration", "speed_multiplier",
    "frames_per_scene", "low_signal_L", "palette_k", "achromatic_chroma",
]


PROFILE_ALIASES = {"Cinematic": "Film", "Gameplay": "Game", "Debug": "Preview"}


class _ProfileTable(dict):
    """Preset table. Iterates over the current preset names only, but also
    accepts the older names (Cinematic, Gameplay, Debug)."""

    def _key(self, name):
        return PROFILE_ALIASES.get(name, name)

    def __getitem__(self, name):
        return dict.__getitem__(self, self._key(name))

    def __setitem__(self, name, value):
        dict.__setitem__(self, self._key(name), value)

    def __contains__(self, name):
        return dict.__contains__(self, self._key(name))

    def get(self, name, default=None):
        return dict.get(self, self._key(name), default)


PROFILES = _ProfileTable({
    "Film": FILM_PROFILE,
    "Game": GAME_PROFILE,
    "Trailer": TRAILER_PROFILE,
    "Stills": STILLS_PROFILE,
    "Preview": PREVIEW_PROFILE,
    "Custom": CUSTOM_PROFILE,
})

# Profiles whose measurement settings are the research instrument.
COMPARABLE_PROFILES = [n for n, p in PROFILES.items() if p.comparable and n != "Custom"]

# Names accepted on the command line (current presets first, then old names).
PROFILE_CHOICES = list(PROFILES) + list(PROFILE_ALIASES)
