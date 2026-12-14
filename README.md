<div align="center">

<img src="docs/images/logo.png" alt="Chromanator logo" width="120">

# Chromanator

**Measure colour where viewers look.**<br>
Attention-weighted colour analysis of film and video-game footage, for film, game and media studies.

[![tests](https://github.com/teberzin/Chromanator/actions/workflows/tests.yml/badge.svg)](https://github.com/teberzin/Chromanator/actions/workflows/tests.yml)
[![release](https://img.shields.io/github/v/release/teberzin/Chromanator?label=release)](https://github.com/teberzin/Chromanator/releases)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Install](#installation) · [Quick start](#quick-start) · [Validation](docs/validation.md) · [User guide](docs/user-guide.md) · [Methods](docs/methods.md) · [Cite](#citing)

</div>

---

Chromanator turns a corpus of films, games, trailers or stills into colour
measurements you can compare and publish. It weights every pixel by a
validated model of where people look, removes letterbox bars and game
interfaces before measuring, compares groups of titles with proper
statistics, and records everything needed to reproduce each number.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/validation_dark.png">
  <img alt="Bar charts: UNISAL predicts human gaze with AUC 0.894 against 0.816 for a centre prior, and its weighted colour lies ΔE00 4.6 from the colour people looked at, against 11.5 without weighting." src="docs/images/validation_light.png">
</picture>

<sub>Scored against human eye-tracking on all 1003 images of MIT1003. Full results and the experiments behind the defaults: [docs/validation.md](docs/validation.md).</sub>

## Why

Averaging every pixel of a frame equally gives the wrong answer when you
compare media:

- **The background dominates.** A grey floor covering half the screen counts
  more than the red character everyone is looking at.
- **Interfaces and mattes get measured as art direction.** HUDs, minimaps and
  letterbox bars all count. In pilot trailers, letterbox bars alone lowered
  mean lightness by 6 to 10 L\* points, and letterboxing is far more common in
  film than in gameplay capture, so it creates false film-vs-game differences.
- **Inference runs on the wrong unit.** Scenes from one title are not
  independent; treating them as separate observations overstates significance.

KALMUS (Chen, Faden & Ryan, 2021) and the Distant Viewing Toolkit (Arnold &
Tilton, 2020) describe colour and visual content well. To our knowledge, none
of them weights colour by attention, masks game interfaces, or makes
title-level group comparisons. Chromanator is built for researchers who need
to say *"games in this corpus are less saturated than films, where viewers
look"* and defend the number.

## How it works

```mermaid
flowchart TB
    subgraph T["Each title"]
        direction LR
        A["Footage"] --> B["Colour segments"] --> C["Remove letterbox<br/>and game HUD"] --> D["Attention map<br/>(UNISAL)"] --> E["Weighted colour<br/>L*, C*, hue, palette"]
    end
    subgraph C2["Across titles"]
        direction LR
        F["Title means<br/>(duration-weighted)"] --> G["Group statistics<br/>effect sizes, Holm"] --> H["Tables, figures,<br/>draft Results text"]
    end
    T --> C2
```

## Features

| Feature | What it does |
| :--- | :--- |
| **Validated attention weighting** | UNISAL, an eye-fixation model, predicts where people look (AUC 0.894 vs 0.816 for a centre prior) and recovers the colour they looked at 2.5 times more closely than unweighted averaging. A missing model is never replaced silently. |
| **Game-aware preprocessing** | Static HUD detection with an auditable mask image; automatic letterbox and pillarbox removal; near-black fades flagged and excluded. |
| **One instrument for every medium** | Film, Game, Trailer and Stills presets share identical measurement settings, and comparisons warn when titles were measured differently. |
| **Careful colour science** | CIELAB (D65); CIEDE2000 checked against Sharma et al. (2005); hue as the CIELAB angle, with greys reported as achromatic instead of counted as red. |
| **Statistics at the right level** | Duration-weighted title means, Welch or Mann-Whitney tests, Holm correction, Hedges' g with small-sample confidence intervals. |
| **Publication outputs** | APA, LaTeX and HTML tables, a drafted Results paragraph, a Methods paragraph, and print-ready figures (PNG, SVG, PDF). |
| **Provenance** | Every run writes a `manifest.json`: version, git commit, settings, the attention model actually used, library versions and the source's colour encoding (HDR is flagged). |

## Installation

Python 3.10 or newer.

```bash
pip install "chromanator[gui] @ git+https://github.com/teberzin/Chromanator.git@v1.0.0"
chromanator weights download        # attention models, once: UNISAL 15 MB, U2Net 176 MB
```

For a GPU build of PyTorch, install it first from
[pytorch.org](https://pytorch.org/get-started/locally/). `ffprobe` from
[FFmpeg](https://ffmpeg.org) is optional; with it, each run records the
source's colour encoding.

<details>
<summary>From a clone (for development)</summary>

```bash
git clone https://github.com/teberzin/Chromanator.git
cd Chromanator
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -e ".[gui,dev]"
chromanator weights download
pytest
```

</details>

## Quick start

**Desktop app.** Run `chromanator gui`. On Windows you can also double-click
`chromanator-gui.exe` in your environment's `Scripts` folder, or pin it to
the taskbar. The app does everything the command line does.

<img src="docs/images/app_research.png" alt="The Chromanator desktop app, Research tab: study, corpus, results and figure steps." width="100%">

**Command line.**

```bash
# one title
chromanator analyze film.mp4 -p Film -o outputs

# two corpora, then statistics and figures in one command
chromanator run -i corpus/films -o outputs/films -p Film
chromanator run -i corpus/games -o outputs/games -p Game --compare outputs/films
```

`outputs/games/Results/` then holds the comparison: results tables, a drafted
Results paragraph, an effect-size forest plot, per-title small multiples, hue
profiles, and a `reading_guide.md` that explains each figure. Run
`chromanator --help` for every command.

**Python.**

```python
from chromanator import AnalysisEngine
result = AnalysisEngine("Film", output_root="outputs").process_path("film.mp4")
```

## Documentation

| Document | Contents |
| :--- | :--- |
| [User guide](docs/user-guide.md) | Presets, the desktop app, every command, corpus and study management, outputs |
| [Methods](docs/methods.md) | What is measured and how, statistics, known limitations |
| [Validation](docs/validation.md) | Attention models against human eye-tracking, reproducible with `chromanator validate-saliency` |

Also: [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md) · [Contributing](CONTRIBUTING.md)

## Citing

If you use Chromanator in research, cite the software
([CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button gives
APA and BibTeX) and the methods it relies on
([docs/references.bib](docs/references.bib)). In particular, cite UNISAL
(Droste, Jiao & Noble, 2020) for the attention model.

## Use of AI

Chromanator was developed with substantial help from generative AI.
AI coding assistants, including Claude (Anthropic) through Claude Code, wrote
and revised large parts of the code, tests and documentation under the
author's direction. For version 1.0 this included restructuring the code into
an installable package, integrating the UNISAL attention model, the
eye-tracking validation and its experiments, the statistical aggregation,
the test suite, and most of the documentation.

The author defined the research problem and the measurement design, made the
methodological decisions (for example, changing the default attention model
after the validation results), and reviewed and tested the results. The
author is responsible for the software and its claims. Every number reported
in the documentation comes from code in this repository and can be
reproduced with it.

## Licence

MIT ([LICENSE](LICENSE)). Bundled third-party model code (UNISAL, U²Net) is
Apache-2.0; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## References

- Arnold, T., & Tilton, L. (2020). Distant Viewing Toolkit: A Python package for the analysis of visual culture. *Journal of Open Source Software*, 5(45), 1800.
- Chen, Y., Faden, E., & Ryan, N. (2021). KALMUS: tools for color analysis of films. *Journal of Open Source Software*, 6(61), 3156.
- Droste, R., Jiao, J., & Noble, J. A. (2020). Unified image and video saliency modeling. *ECCV 2020*, 419–435.
- Sharma, G., Wu, W., & Dalal, E. N. (2005). The CIEDE2000 color-difference formula. *Color Research & Application*, 30(1), 21–30.
