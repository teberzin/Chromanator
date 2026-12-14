# Vendored from UNISAL (https://github.com/rdroste/unisal), Apache License 2.0,
# Authors: Richard Droste, Jianbo Jiao, J. Alison Noble (ECCV 2020). See LICENSE, NOTICE.
# Modified for Chromanator: only the helpers used by model.py are kept.

import copy
import json
from inspect import getfullargspec

import torch.nn.functional as F


def get_kwargs_names(func):
    args = getfullargspec(func).args
    try:
        args.remove('self')
    except ValueError:
        pass
    return args

def get_kwargs_dict(obj):
    return {key: obj.__dict__[key]
            for key in get_kwargs_names(obj.__init__)}

class KwConfigClass:

    def asdict(self):
        return get_kwargs_dict(self)

    @classmethod
    def init_from_cfg_dir(cls, directory, **kwargs):
        with open(directory / f"{cls.__name__}.json", 'r') as f:
            config = json.load(f)
        if 'new_instance' in config:
            config['new_instance'] = False
        config.update(kwargs)
        return cls(**config)

    def save_cfg(self, directory):
        with open(directory / f"{self.__class__.__name__}.json", 'w') as f:
            json.dump(self.asdict(), f)

def log_softmax(x):
    x_size = x.size()
    x = x.view(x.size(0), -1)
    x = F.log_softmax(x, dim=1)
    return x.view(x_size)
