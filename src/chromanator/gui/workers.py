"""Background threads for the desktop application.

Each worker runs one long task (analysis, batch, figures, downloads, a CLI
command) off the GUI thread and reports through Qt signals.
"""
import os
import sys

from PyQt6.QtCore import QThread, pyqtSignal

from chromanator.analysis.compare import generate_comparison
from chromanator.analysis.figures import generate_corpus_figures
from chromanator.core.config import PROFILES
from chromanator.core.engine import AnalysisEngine
from chromanator.core.utils import batch_items, output_name
from chromanator.extras.art import create_art_gallery
from chromanator.saliency import weights as _weights

class CorpusFiguresWorker(QThread):
    finished_signal = pyqtSignal(str)
    
    def __init__(self, analysis_dir, second_dir=None):
        super().__init__()
        self.analysis_dir = analysis_dir
        self.second_dir = second_dir
        
    def run(self):
        try:
            msg = generate_corpus_figures(self.analysis_dir, self.second_dir)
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

class CommandWorker(QThread):
    """
    Runs one of the research CLI tools as a subprocess and streams its output
    into the GUI log, so every command-line capability is reachable from the
    app. Isolating them in a subprocess also means a tool crash cannot take
    the GUI down with it.
    """
    line_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(int, str)

    def __init__(self, args, label):
        super().__init__()
        self.args = args
        self.label = label
        self.proc = None
        self.stop_requested = False

    def run(self):
        import subprocess
        try:
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            self.proc = subprocess.Popen(
                [sys.executable] + self.args,
                cwd=os.path.dirname(os.path.abspath(__file__)),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
                bufsize=1, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            for line in self.proc.stdout:
                if self.stop_requested:
                    self.proc.terminate()
                    break
                line = line.rstrip()
                if line:
                    self.line_signal.emit(line)
            code = self.proc.wait()
            self.finished_signal.emit(code, self.label)
        except Exception as e:
            self.line_signal.emit(f"ERROR: {e}")
            self.finished_signal.emit(-1, self.label)

    def stop(self):
        self.stop_requested = True
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass


class WatchWorker(QThread):
    """Runs the watch-folder loop until stopped."""
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, watch_dir, output_dir, profile_name):
        super().__init__()
        self.watch_dir = watch_dir
        self.output_dir = output_dir
        self.profile_name = profile_name
        self.stop_requested = False

    def run(self):
        try:
            from chromanator.pipeline.watch import watch

            def cb(pct, msg):
                self.progress_signal.emit(int(pct * 100), msg)

            summary = watch(self.watch_dir, self.output_dir, self.profile_name,
                            progress_callback=cb,
                            stop_flag=lambda: self.stop_requested,
                            status_callback=lambda m: self.progress_signal.emit(0, m))
            self.finished_signal.emit(summary)
        except Exception as e:
            import traceback
            self.error_signal.emit(f"{str(e)}\n{traceback.format_exc()}")


class SocialWorker(QThread):
    """Generates a social media card (was referenced but undefined — NameError)."""
    finished_signal = pyqtSignal(str)

    def __init__(self, output_dir, video_name, scene_index, mode):
        super().__init__()
        self.output_dir = output_dir
        self.video_name = video_name
        self.scene_index = scene_index
        self.mode = mode

    def run(self):
        try:
            from chromanator.extras.social_card import create_social_card
            path = create_social_card(self.output_dir, self.video_name,
                                      scene_index=self.scene_index, mode=self.mode)
            self.finished_signal.emit(f"Social card saved: {path}")
        except Exception as e:
            import traceback
            self.finished_signal.emit(f"Error: {e}\n{traceback.format_exc()}")


class WeightsDownloadWorker(QThread):
    """Downloads every missing attention-model weights file with live progress
    (UNISAL 15 MB, U2Net 176 MB)."""
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(bool, str)

    def run(self):
        try:
            def cb(frac, msg):
                self.progress_signal.emit(int(frac * 100), msg)
            done = []
            for name in _weights.MODELS:
                if not _weights.available(name):
                    done.append(str(_weights.download(name, progress_cb=cb)))
            self.finished_signal.emit(True, "Model weights installed: " + (", ".join(done) or "already present"))
        except Exception as e:
            self.finished_signal.emit(False, f"Download failed: {e}")


class YouTubeWorker(QThread):
    """Processes a whole queue of URLs (with optional clip ranges/playlists)."""
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, queue_lines, profile_name, output_dir,
                 cookies_from_browser=None):
        super().__init__()
        self.queue_lines = queue_lines
        self.profile_name = profile_name
        self.output_dir = output_dir
        self.cookies_from_browser = cookies_from_browser
        self.stop_requested = False

    def run(self):
        try:
            from chromanator.extras.youtube import process_youtube_queue

            def cb(pct, msg):
                self.progress_signal.emit(int(pct * 100), msg)

            summary = process_youtube_queue(
                self.queue_lines, self.output_dir, self.profile_name,
                progress_callback=cb, stop_flag=lambda: self.stop_requested,
                cookies_from_browser=self.cookies_from_browser)
            self.finished_signal.emit(summary)
        except Exception as e:
            import traceback
            self.error_signal.emit(f"{str(e)}\n{traceback.format_exc()}")

class BatchWorker(QThread):
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, input_dir, output_dir, profile_name, resume=True, outputs=None):
        super().__init__()
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.profile_name = profile_name
        self.resume = resume
        self.outputs = outputs
        self.stop_requested = False

    def run(self):
        try:
            # Videos, or image-set folders for the Stills preset
            files = batch_items(self.input_dir, PROFILES[self.profile_name].name)

            if self.resume:
                def _done(vp):
                    return os.path.exists(os.path.join(
                        self.output_dir, output_name(vp), "Data", "manifest.json"))
                skipped = [f for f in files if _done(f)]
                files = [f for f in files if not _done(f)]
                if skipped:
                    self.progress_signal.emit(
                        0, f"Resume: skipping {len(skipped)} already-completed video(s)")

            total_files = len(files)
            if total_files == 0:
                self.error_signal.emit(
                    "Nothing to process: all complete, or no matching files.")
                return

            engine = AnalysisEngine(self.profile_name, self.output_dir, outputs=self.outputs)
            success = 0
            failed = 0
            
            for idx, vid_path in enumerate(files):
                if self.stop_requested:
                    break
                
                vid_name = os.path.basename(vid_path)
                self.progress_signal.emit(0, f"Processing [{idx+1}/{total_files}]: {vid_name}")
                
                try:
                    def cb(pct, msg, _idx=idx, _name=vid_name):
                        # Blend per-file progress into the overall bar
                        overall = ((_idx + pct) / total_files) * 100
                        self.progress_signal.emit(int(overall),
                                                  f"[{_idx+1}/{total_files}] {_name}: {msg}")

                    result = engine.process_path(vid_path, progress_callback=cb)
                    if result.get("active") != result.get("requested"):
                        self.progress_signal.emit(
                            int(((idx + 1) / total_files) * 100),
                            f"WARNING: saliency fallback active — {result.get('message', '')}")
                    success += 1
                except Exception as e:
                    failed += 1
                    print(f"Failed {vid_name}: {e}")

                # Update overall progress
                overall_pct = int(((idx + 1) / total_files) * 100)
                self.progress_signal.emit(overall_pct, f"Completed {idx+1}/{total_files}")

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

class AnalysisWorker(QThread):
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)

    def __init__(self, profile_name, video_path, output_dir, custom_profile_obj=None,
                 outputs=None):
        super().__init__()
        self.profile_name = profile_name
        self.video_path = video_path
        self.output_dir = output_dir
        self.custom_profile_obj = custom_profile_obj
        self.outputs = outputs

    def run(self):
        try:
            if self.profile_name == "Custom" and self.custom_profile_obj:
                PROFILES["Custom"] = self.custom_profile_obj

            engine = AnalysisEngine(self.profile_name, self.output_dir, outputs=self.outputs)

            def cb(pct, msg):
                self.progress_signal.emit(int(pct * 100), msg)

            result = engine.process_path(self.video_path, progress_callback=cb)
            
            self.finished_signal.emit(result)
        except Exception as e:
            import traceback
            self.error_signal.emit(f"{str(e)}\n{traceback.format_exc()}")

# ==============================================================================
# MODERN MAIN WINDOW
# ==============================================================================
