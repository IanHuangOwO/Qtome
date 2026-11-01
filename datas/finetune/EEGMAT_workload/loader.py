"""EEGMAT_workload (rest vs mental arithmetic) loader -- see
gen_metadata.py for the format/label notes and docs/agents/adding-a-dataset.md
for the general contract."""
from typing import Dict, List, Optional, Tuple

import numpy as np

from IO.loader import BaseSubjectLoader


class Loader(BaseSubjectLoader):
    def __init__(self, config: Dict, subject_id: int, desired_channel_indices: List[int]):
        super().__init__(config, subject_id, desired_channel_indices)
        entry = self._require_subject(subject_id)
        self.file_paths = [self._resolve(f) for f in entry['files']]
        self.labels = entry['labels']        # rest, task: one label per recording

    def _load_data(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self.standard_window is None:
            print(f"  [Warning] Subject {self.subject_id}: No standard_window defined, cannot segment data.")
            return None, None

        import mne

        if not self._existing(self.file_paths):
            return None, None

        keep, ys = [], []
        for path, label in zip(self.file_paths, self.labels):
            raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
            self._resample_if_needed(raw)
            data = raw.get_data(picks=self.channel_indices)  # [C, T]
            data, sf = self._filter_run(data)                 # whole recording, before cutting
            trial_len = int(self.standard_window * sf)
            n = min(data.shape[-1], int(60 * sf)) // trial_len   # first 60 s, Compass's 15 windows per recording
            keep += [data[:, i * trial_len:(i + 1) * trial_len] for i in range(n)]
            ys += [label] * n
        if not keep:
            return None, None
        return np.stack(keep), np.asarray(ys, dtype=np.int64)
