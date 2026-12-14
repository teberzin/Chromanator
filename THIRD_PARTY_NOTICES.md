# Third-party notices

Chromanator is MIT-licensed (see `LICENSE`). It includes the following
third-party code, each under its own licence.

## UNISAL

- Location: `src/chromanator/saliency/unisal/`
- Source: https://github.com/rdroste/unisal
- Licence: Apache License 2.0 (`src/chromanator/saliency/unisal/LICENSE`)
- Reference: Droste, R., Jiao, J., & Noble, J. A. (2020). Unified image and
  video saliency modeling. *ECCV 2020*.
- Modifications are stated at the top of each file and in
  `src/chromanator/saliency/unisal/NOTICE`. Weights are not redistributed;
  they are downloaded from the original repository.

## U²Net

- Location: `src/chromanator/saliency/u2net_arch.py`
- Source: https://github.com/xuebinqin/U-2-Net
- Licence: Apache License 2.0
- Reference: Qin, X., Zhang, Z., Huang, C., Dehghan, M., Zaiane, O. R., &
  Jagersand, M. (2020). U²-Net: Going deeper with nested U-structure for
  salient object detection. *Pattern Recognition*, 106, 107404.
- Weights are not redistributed; they are downloaded on request.

## Data not included

MIT1003 (Judd et al., 2009), used by `chromanator validate-saliency`, is not
redistributed. It is downloaded from its authors' site on request.
