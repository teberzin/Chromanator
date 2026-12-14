# Validation of the attention model

Chromanator weights colour by where viewers are predicted to look. This page
reports how well that prediction holds against human eye-tracking data, and
why the 1.0 defaults are what they are. Every number here can be reproduced
with the commands at the end.

## 1. What is measured

**Data.** MIT1003 [Judd et al., 2009]: 1003 natural photographs, each
free-viewed for 3 s by 15 observers, with recorded fixation points and
fixation density maps. None of these images were used to train the default
model: UNISAL's weights fine-tuned on MIT1003 are deliberately not used.

**Maps compared.**

| Map | What it is |
| :--- | :--- |
| `unisal` | UNISAL eye-fixation model [Droste et al., 2020], the 1.0 default |
| `u2net` | U²Net salient-object segmentation [Qin et al., 2020], the default before 1.0 |
| `spectral_residual` | model-free frequency-domain saliency [Hou & Zhang, 2007] |
| `baseline_center_prior` | Gaussian centre prior, no image content (σ = 0.4 of the half-frame) |
| `baseline_uniform` | every pixel weighted equally, i.e. no attention weighting at all |
| `weightmap_Film` | the final weight map the Film preset actually applies |

**Two kinds of criteria.**

1. *Fixation prediction*, with the standard metrics [Bylinskii et al., 2019]:
   AUC-Judd (0.5 = chance), NSS (0 = chance), CC and SIM.
2. *Colour recovery*, the question Chromanator depends on. Weight the image's
   pixels by the map, and separately by the human fixation density. How far
   apart are the resulting colour statistics?
   - **ΔE00 mean colour**: CIEDE2000 between the two weighted mean colours.
   - **hue TVD**: total-variation distance between the two chromatic hue
     histograms (0 = identical, 1 = disjoint).
   - **chroma bias**: weighted mean C\* minus gaze-weighted mean C\*.

## 2. Results on all 1003 images

Means with bootstrap 95% confidence intervals over images
([full report](validation/mit1003/saliency_validation_report.txt),
[per-image data](validation/mit1003/saliency_validation_per_image.csv)).

**Fixation prediction** (higher is better; the human inter-observer ceiling
on MIT1003 is about AUC 0.92):

| Map | AUC-Judd | NSS | CC |
| :--- | ---: | ---: | ---: |
| **UNISAL (default)** | **0.894** [0.891, 0.898] | **2.41** [2.34, 2.47] | **0.665** [0.656, 0.675] |
| Centre prior | 0.816 [0.811, 0.821] | 1.28 [1.25, 1.31] | 0.412 [0.403, 0.421] |
| U²Net | 0.751 [0.743, 0.759] | 1.05 [1.00, 1.11] | 0.292 [0.280, 0.304] |
| Spectral residual | 0.672 [0.664, 0.680] | 0.58 [0.54, 0.62] | 0.150 [0.141, 0.159] |
| Uniform | 0.500 | 0.00 | — |

**Colour recovery** (lower is better):

| Map | ΔE00 mean colour | hue TVD | chroma bias (C\*) |
| :--- | ---: | ---: | ---: |
| **UNISAL (default)** | **4.60** [4.41, 4.80] | **0.149** [0.143, 0.155] | **−0.40** [−0.58, −0.21] |
| Centre prior | 8.71 [8.34, 9.11] | 0.255 [0.247, 0.264] | −1.22 [−1.56, −0.90] |
| Spectral residual | 9.70 [9.33, 10.09] | 0.306 [0.296, 0.317] | −1.16 [−1.53, −0.78] |
| U²Net | 10.45 [9.99, 10.95] | 0.305 [0.293, 0.316] | −0.58 [−0.99, −0.18] |
| Uniform | 11.55 [11.08, 12.01] | 0.326 [0.316, 0.337] | −1.99 [−2.44, −1.59] |

The Film preset's final weight map scores identically to UNISAL, because 1.0
applies no further modulators (section 3).

**Paired differences from the centre prior** (same images; a CI excluding 0
is a reliable difference):

| Map | CC | ΔE00 mean colour |
| :--- | ---: | ---: |
| UNISAL | +0.254 [+0.240, +0.268] | −4.11 [−4.42, −3.81] |
| U²Net | −0.119 [−0.134, −0.104] | +1.74 [+1.22, +2.30] |
| Spectral residual | −0.262 [−0.275, −0.249] | +0.99 [+0.58, +1.42] |

### Reading

- **UNISAL captures where people look beyond the centre bias.** It beats
  the content-free centre prior on every metric, by a wide margin, and comes
  close to the human inter-observer ceiling on AUC.
- **It measures the colours people looked at.** Its weighted mean colour lies
  ΔE00 4.6 from the gaze-weighted colour, against 11.5 for unweighted
  averaging, about 2.5 times closer. Its hue distribution is less than half
  as far from the gaze-weighted one.
- **U²Net, the default before 1.0, did not beat the centre prior.** It is a
  salient-object segmenter: it outlines the main object rather than
  predicting gaze. This result is why the default changed.

## 3. Defaults chosen on held-out data

Two further questions were tested on a held-out split. Parameters were fitted
on the even-numbered images (502) and evaluated on the odd-numbered ones (501)
([data](validation/fusion_experiment/),
[script](../scripts/attention_fusion_experiment.py)).

**Question 1: does post-processing help?** Each map was blurred and mixed
with a centre prior, with the blur width, mixing weight and prior width
fitted on the training half to maximise CC.

| Map (test half) | AUC-Judd | CC | ΔE00 mean colour | hue TVD |
| :--- | ---: | ---: | ---: | ---: |
| Centre prior (width fitted) | 0.821 | 0.428 | 7.92 | 0.244 |
| U²Net | 0.751 | 0.294 | 10.00 | 0.296 |
| U²Net + blur + centre (fitted) | 0.832 | 0.465 | 6.73 | 0.217 |
| Spectral residual + blur + centre (fitted) | 0.832 | 0.457 | 7.48 | 0.238 |
| **UNISAL** | 0.896 | 0.670 | **4.38** | **0.145** |
| UNISAL + blur + centre (fitted) | 0.900 | 0.680 | 4.64 | 0.152 |

Fitted post-processing lifts U²Net only slightly above the centre prior, and
it stays far behind UNISAL. For UNISAL, which already contains learned
centre priors, post-processing gains 0.01 in CC and makes colour recovery
slightly worse. **Decision:** use UNISAL unprocessed.

**Question 2: do the multiplicative modulators help?** Before 1.0 the weight
map was multiplied by centre, local-contrast and chroma factors.

| Map (test half) | CC | ΔE00 mean colour | chroma bias (C\*) |
| :--- | ---: | ---: | ---: |
| U²Net × centre × contrast × chroma (2.3 default) | 0.400 | 9.23 | +0.64 |
| **UNISAL** | 0.670 | 4.38 | **−0.35** |
| UNISAL × contrast | 0.671 | 4.37 | −0.33 |
| UNISAL × chroma | 0.667 | 4.40 | +0.80 |
| UNISAL × centre × contrast × chroma | 0.691 | 4.33 | +0.88 |

The modulators change fixation and mean-colour scores by less than the
differences between images. The chroma modulator, however, shifts measured
chroma upward by about 1.2 C\* units. Chroma is one of the quantities
Chromanator measures, so weighting by it is circular. **Decision:** all
modulators are off in every comparable preset. They remain available in the
Custom preset for methods experiments.

## 4. Limitations

- MIT1003 is free viewing of photographs. Film and game footage, and playing
  rather than watching, can direct gaze differently. Validation on gaze
  recorded on game footage, separately for players and spectators, is the
  first item on the [roadmap](../ROADMAP.md).
- UNISAL runs per frame, in its image mode.
- Colour recovery is measured against gaze-weighted colour over 3 s of free
  viewing; other viewing tasks may weight colour differently.
- When a finding must not depend on the attention model,
  `chromanator robustness` recomputes the metrics under UNISAL, U²Net, the
  centre prior and uniform weighting and reports their agreement.

## 5. Reproduce

```bash
pip install -e .
chromanator weights download
chromanator validate-saliency --download -d data/mit1003      # ~245 MB, once
chromanator validate-saliency -d data/mit1003 -o docs/validation/mit1003
python scripts/attention_fusion_experiment.py -d data/mit1003 -o docs/validation/fusion_experiment
```

Results were produced with Chromanator 1.0.0 on Windows 11 with an NVIDIA GPU,
using the versions in [requirements/tested.txt](../requirements/tested.txt).

## References

- Bylinskii, Z., Judd, T., Oliva, A., Torralba, A., & Durand, F. (2019). What do different evaluation metrics tell us about saliency models? *IEEE TPAMI*, 41(3), 740–757.
- Droste, R., Jiao, J., & Noble, J. A. (2020). Unified image and video saliency modeling. *ECCV 2020*, 419–435.
- Hou, X., & Zhang, L. (2007). Saliency detection: A spectral residual approach. *CVPR 2007*.
- Judd, T., Ehinger, K., Durand, F., & Torralba, A. (2009). Learning to predict where humans look. *ICCV 2009*.
- Qin, X., Zhang, Z., Huang, C., Dehghan, M., Zaiane, O. R., & Jagersand, M. (2020). U²-Net: Going deeper with nested U-structure for salient object detection. *Pattern Recognition*, 106, 107404.
