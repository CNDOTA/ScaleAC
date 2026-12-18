import json
import os
import time
from typing import Dict

from omegaconf import OmegaConf


class WandbTrainerLogger(object):
    """Local file logger (name kept so callers need no change).

    wandb is deliberately not used: its helper service is a fragile dependency
    -- with many runs starting at once it races on temp directories and takes
    the training process down with it. Everything we analyse comes from
    metrics.jsonl, one json object per logging step.
    """

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        dict_cfg = OmegaConf.to_container(cfg, throw_on_missing=True)

        run_dir = os.path.join(
            "results",
            str(cfg.group_name),
            str(cfg.exp_name),
            f"seed{cfg.seed}",
        )
        os.makedirs(run_dir, exist_ok=True)
        self._jsonl_path = os.path.join(run_dir, "metrics.jsonl")

        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(dict_cfg, f, indent=2, default=str)

        # Wall clock is not derivable after the fact: metrics.jsonl carries only
        # `step`, so a run's cost could previously be recovered only from file
        # mtimes, which do not survive an rsync without -a. Record it directly.
        self._t0 = time.time()

        self.reset()

    def update_metric(self, **kwargs) -> None:
        for k, v in kwargs.items():
            if isinstance(v, float) or isinstance(v, int):
                self.average_meter_dict.update(k, v)
            else:
                self.media_dict[k] = v

    def log_metric(self, step: int) -> Dict:
        log_data = {}
        log_data.update(self.average_meter_dict.averages())
        log_data.update(self.media_dict)

        scalars = {
            k: v for k, v in log_data.items() if isinstance(v, (int, float))
        }
        scalars["step"] = step
        scalars["wall_time"] = time.time() - self._t0
        with open(self._jsonl_path, "a") as f:
            f.write(json.dumps(scalars) + "\n")

    def reset(self) -> None:
        self.average_meter_dict = AverageMeterDict()
        self.media_dict = {}


class AverageMeterDict(object):
    """
    Manages a collection of AverageMeter instances,
    allowing for grouped tracking and averaging of multiple metrics.
    """

    def __init__(self, meters=None):
        self.meters = meters if meters else {}

    def __getitem__(self, key):
        if key not in self.meters:
            meter = AverageMeter()
            meter.update(0)
            return meter
        return self.meters[key]

    def update(self, name, value, n=1) -> None:
        if name not in self.meters:
            self.meters[name] = AverageMeter()
        self.meters[name].update(value, n)

    def reset(self) -> None:
        for meter in self.meters.values():
            meter.reset()

    def values(self, format_string="{}"):
        return {
            format_string.format(name): meter.val for name, meter in self.meters.items()
        }

    def averages(self, format_string="{}"):
        return {
            format_string.format(name): meter.avg for name, meter in self.meters.items()
        }


class AverageMeter(object):
    """
    Tracks and calculates the average and current values of a series of numbers.
    """

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        # TODO: description for using n
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __format__(self, format):
        return "{self.val:{format}} ({self.avg:{format}})".format(
            self=self, format=format
        )
