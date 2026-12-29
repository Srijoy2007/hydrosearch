"""The YOLOX network and its training loss, copied from the official code. Not written by us.

From https://github.com/Megvii-BaseDetection/YOLOX, version 0.3.0
(419778480ab6ec0590e5d3831b3afb3b46ab2aa3). Apache License 2.0, see LICENSE.

Our changes: imports point to this folder, printing replaces loguru, a newer autocast call, and one
slow torch.cuda.empty_cache() per photo is gone.
"""
