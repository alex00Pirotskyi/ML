"""One identity per training job, UI history and firmware revision."""

from dataclasses import dataclass

from . import (
    BINARY_RUNS,
    BINARY_SCHEMA,
    LITE_FEATURES,
    LITE_OBJECTIVE,
    LITE_RUNS,
    LITE_SCHEMA,
    MODEL_FEATURES,
    MODEL_SCHEMA,
    ROOT,
    RUNS,
    TIMED_OBJECTIVE,
    TIMED_RUNS,
    TIMED_SCHEMA,
)


@dataclass(frozen=True)
class Version:
    label: str
    view: str
    mode: str
    schema: str
    runs: str
    objective: str
    revision: str
    features: str = MODEL_FEATURES

    @property
    def binary(self):
        return self.mode not in ("", "v11", "v111", "v12")

    @property
    def timed(self):
        return self.mode in ("timed", "lite", "zero", "v11", "v111", "v12")

    @property
    def lite(self):
        return self.mode in ("lite", "zero", "v11", "v111", "v12")

    @property
    def prefix(self):
        return self.mode + "-" if self.mode else ""

    @property
    def reference(self):
        return ROOT / (f"{self.mode}_reference" if self.mode else "reference")


V95 = Version("V9.5", "v9", "", MODEL_SCHEMA, RUNS, "orientation-v9.5", "REGRESSION_REVISION 5")
V10 = Version(
    "V10", "v10", "binary", BINARY_SCHEMA, BINARY_RUNS, "binary-orientation-v10", "BINARY_REVISION 1"
)
V101 = Version("V10.1", "v10.1", "timed", TIMED_SCHEMA, TIMED_RUNS, TIMED_OBJECTIVE, "BINARY_REVISION 2")
V102 = Version(
    "V10.2", "v10.2", "lite", LITE_SCHEMA, LITE_RUNS, LITE_OBJECTIVE, "BINARY_REVISION 3", LITE_FEATURES
)
V11 = Version(
    "V11", "v11", "v11", "local-psd-regression-v11", "regression_runs_v11",
    "quiet-hold-v11", "REGRESSION_REVISION 1", LITE_FEATURES,
)
V111 = Version(
    "V11.1", "v11.1", "v111", "local-psd-regression-v111", "regression_runs_v111",
    "four-zones-v111", "REGRESSION_REVISION 2", LITE_FEATURES,
)
V12 = Version(
    "V12", "v12", "v12", "local-psd-regression-v12", "regression_runs_v12",
    "steady-holds-v12", "REGRESSION_REVISION 1", LITE_FEATURES,
)
ALL = (V95, V10, V101, V102, V11, V111, V12)
EXPERIMENTAL = Version(
    "Experimental", "experimental", "zero", "local-psd-v10.2-zero-v1", "experimental_runs_v102",
    "zero-v1", "BINARY_REVISION 3", LITE_FEATURES,
)
BY_MODE = {v.mode: v for v in (*ALL, EXPERIMENTAL)}
BY_VIEW = {v.view: v for v in BY_MODE.values()}


def resolve(binary, timed, lite=False, *, graded=False, stable=False):
    if stable:
        if graded or binary or not timed or not lite:
            raise ValueError("V12 requires PSD regression")
        return V12
    if graded:
        if binary or not timed or not lite:
            raise ValueError("Four zones require V11 PSD regression")
        return V111
    if not binary and timed and lite:
        return V11
    if (timed and not binary) or (lite and not timed):
        raise ValueError("Whole-hold selection requires a binary classifier")
    if lite:
        return V102
    if timed:
        return V101
    return V10 if binary else V95
