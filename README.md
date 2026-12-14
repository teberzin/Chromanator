<p align="center"><img src="docs/images/logo.png" alt="Chromanator logo" width="128"></p>

# Chromanator

[![tests](https://github.com/teberzin/Chromanator/actions/workflows/tests.yml/badge.svg)](https://github.com/teberzin/Chromanator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Attention-weighted colour analysis of film and video-game footage, for
film, game and media studies.**

Chromanator turns a corpus of videos or images into colour measurements you
can compare and publish: CIELAB lightness, chroma and hue, weighted palettes,
figure-ground contrast and colour pacing, aggregated to titles and compared
between groups with effect sizes and corrected tests. It weights every
measurement by a validated model of where viewers look, removes letterbox
bars and game interfaces before measuring, and records everything needed to
reproduce a number.

## Statement of need

Computational studies of colour in film and games usually average every
pixel of a frame equally. That approach has three problems when you compare
media:

- **Background dominates.** A grey floor covering half the screen counts more
  than the red character everyone looks at.
- **Interfaces and mattes contaminate.** HUDs, minimaps and letterbox bars
  are measured as if they were art direction. In pilot trailers, letterbox bars
  alone lowered mean lightness by 6 to 10 L\* points. Letterboxing is far more
  common in film than in gameplay capture, so it creates false differences
  between the two media.
- **Inference is done on the wrong unit.** Scenes from one title are not
  independent, so treating them as separate observations overstates
  significance.

Existing tools such as movie-barcode generators, KALMUS (Chen, Faden & Ryan, 2021) and the
Distant Viewing Toolkit (Arnold & Tilton, 2020) describe colour or visual
content well. To our knowledge, none of them weights colour by attention,
masks game interfaces, or makes comparable, title-level group comparisons. Chromanator is built for
researchers in film, game and media studies and the digital humanities who
need to say *"games in this corpus are less saturated than films where viewers
look"* and defend the number.

## What makes it different

| | |
| :--- | :--- |
| **Validated attention weighting** | Colour is weighted by UNISAL, an eye-fixation model. On 1003 images with human eye-tracking it predicts gaze far better than a centre prior (AUC 0.894 vs 0.816). It also recovers the colour people looked at 2.5 times more closely than unweighted averaging (ΔE00 4.6 vs 11.6). [Evidence →](docs/validation.md) |
| **Game-aware preprocessing** | Static HUD detection with an auditable mask image; automatic letterbox and pillarbox removal; near-black fades flagged and excluded |
| **One instrument for every medium** | Film, Game, Trailer and Stills presets share identical measurement settings. Comparisons warn when titles were measured differently |
| **Colour science done carefully** | CIELAB D65, CIEDE2000 checked against Sharma et al. (2005), hue as h_ab with greys excluded rather than counted as red |
| **Statistics at the right level** | Duration-weighted title means, Welch or Mann-Whitney tests, Holm correction, Hedges' g with small-sample CIs, and power notes |
| **Publication outputs** | APA/LaTeX/HTML tables, a drafted Results paragraph, a Methods paragraph and print-ready figures (PNG/SVG/PDF) |
| **Provenance** | Every run writes a `manifest.json` with version, git commit, settings, the attention model actually used, library versions and the source's colour encoding (HDR is flagged) |

## Installation

```bash
pip install "chromanator[gui]"
chromanator weights download        # UNISAL (15 MB) and U2Net (176 MB), once
```

Python 3.10+. For a GPU build of PyTorch, install it first from
[pytorch.org](https://pytorch.org/get-started/locally/). Without the model
weights, analyses still run on a model-free fallback, and every output says
so. `ffprobe` from [FFmpeg](https://ffmpeg.org) is optional; with it, each run
records the source's colour encoding.

From source:

```bash
git clone https://github.com/teberzin/Chromanator.git
cd Chromanator
pip install -e ".[gui,dev]"
pytest
```

## Quick start

```bash
# one title
chromanator analyze film.mp4 -p Film -o outputs

# two corpora, then statistics and figures in one command
chromanator run -i corpus/films -o outputs/films -p Film
chromanator run -i corpus/games -o outputs/games -p Game --compare outputs/films
```

`outputs/games/Results/` then contains the comparison: `results_table.html`,
`results_draft.md`, effect-size forest plot, per-title small multiples, hue
profiles and a `reading_guide.md` that explains each figure.

Prefer a window? Run `chromanator gui`. The desktop app does everything the
command line does.

From Python:

```python
from chromanator import AnalysisEngine
result = AnalysisEngine("Film", output_root="outputs").process_path("film.mp4")
```

## Documentation

- [User guide](docs/user-guide.md): presets, the desktop app, every command,
  corpus and study management, outputs
- [Methods](docs/methods.md): what is measured and how, statistics, known
  limitations
- [Validation](docs/validation.md): attention models against human
  eye-tracking, reproducible with `chromanator validate-saliency`
- [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md) ·
  [Contributing](CONTRIBUTING.md)

## Citing

If you use Chromanator in research, cite the software
([CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button gives
APA and BibTeX), and the methods it relies on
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
