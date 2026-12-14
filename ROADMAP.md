# Roadmap

Planned work, roughly in order. Suggestions and help are welcome: open an
issue describing the research question a feature would serve.

## Validation
- **Validation on game footage.** MIT1003 holds free-viewing of photographs.
  Score the attention models on gaze datasets recorded on games (spectators
  and players), e.g. ForGED (Fortnite), NPF-200 and GSET Somi, and report
  player vs spectator attention separately.
- **Temporal (video) mode for UNISAL**, which uses consecutive frames, and a
  comparison with the current per-frame mode.
- **Shot-boundary validation.** Precision and recall of segmentation against
  hand-annotated cuts in film and gameplay; an optional neural shot detector
  (e.g. TransNetV2) for film-editing claims.
- **Playthrough reliability.** Several captures per title and an intraclass
  correlation report: how much of a measure is the game, how much the player.

## Measures
- Colourfulness (Hasler & Süsstrunk, 2003), contrast and key (RMS contrast,
  L* percentiles), colour-harmony fit in LCh, basic colour-term distributions.
- Oklab and CAM16-UCS as robustness checks of the CIELAB results.
- Colour-vision-deficiency simulation for accessibility studies.

## Corpus and franchise research
- Franchise and installment fields in `corpus.csv`; brand-palette coverage,
  consistency, distinctiveness and drift across installments, built on
  `chromanator.core.motif`.
- Image-corpus support for logos (alpha handling, no-attention mode).
- Optional metadata import (e.g. IGDB) with source IDs and retrieval dates.

## Statistics and reproducibility
- Mixed-effects models (segments within titles within franchises) and
  longitudinal trends, beyond two-group comparisons.
- Parquet master tables; input-file SHA-256 in every manifest.
- A small public test clip with golden values, so any change in numbers is
  visible in CI.

## Interface
- Segment annotation (labels in the GUI, ELAN import) for mixed-methods work.
- An HTML corpus explorer exported from existing results.
