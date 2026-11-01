"""
EEGMAT_workload -- the same PhysioNet recordings as EEGMAT (Zyma et al. 2019), labelled as EEG-FM-Compass
defines "EEGMAT": rest (_1, resting baseline) versus mental arithmetic (_2), a within-subject state label.
EEGMAT's own label is the subject's counting quality (a trait) on the task recordings only.
Per subject the first 60 s of each recording -> 15 + 15 windows of 4 s (36 subjects x 30 = 1,080 trials, Compass's count).
Raw files: https://physionet.org/files/eegmat/1.0.0/ (Subject00_1.edf ... Subject35_2.edf, subject-info.csv) into raw/.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from IO.metadata import write_files_metadata

ROOT = os.path.dirname(__file__)

DATASET_INFO = {
    "source_url": "https://physionet.org/content/eegmat/1.0.0/",
    "file_format": "EDF",
    "description": (
        "36 subjects, 19ch EEG (10-20 system), resting baseline (_1) and "
        "mental-arithmetic task (_2) recordings, serial-subtraction task "
        "used to classify workload/performance quality."
    ),
    "task_type": "mental_workload",
    "reference": "Zyma I, Tukaev S, Seleznov I, Kiyono K, Popov A, Chernykh M, "
                 "Shpenkov O (2019). Electroencephalograms during Mental "
                 "Arithmetic Task Performance. Data 4(1):14. "
                 "doi:10.3390/data4010014",
    "notes": "Label 0 = rest (_1), 1 = mental arithmetic (_2); first 60 s of each recording, 4 s windows. Channels A2-A1 and ECG dropped.",
}

CHANNELS = {
    str(i + 1): {"label": label} for i, label in enumerate([
        "Fp1", "Fp2", "F3", "F4", "F7", "F8", "T3", "T4", "C3", "C4",
        "T5", "T6", "P3", "P4", "O1", "O2", "Fz", "Cz", "Pz",
    ])
}

TARGETS = {
    "count": 2,
    "type": "mental_workload",
    "0": {"label": "rest (baseline recording)"},
    "1": {"label": "mental arithmetic"},
}


def build_data_structure(raw_dir):
    structure = {}
    for n in range(36):
        files = [f"raw/Subject{n:02d}_{k}.edf" for k in (1, 2)]
        if all(os.path.exists(os.path.join(ROOT, f)) for f in files):
            structure[str(n)] = {"files": files, "labels": [0, 1]}
    return structure


def main():
    raw_dir = os.path.join(ROOT, "raw")
    structure = build_data_structure(raw_dir)

    write_files_metadata(
        ROOT, "EEGMAT_workload", DATASET_INFO,
        acquisition={'sample_frequency': 500, 'window_size_seconds': 4.0, 'num_subjects': None},
        targets=TARGETS,
        channels=CHANNELS,
        structure=structure,
        channel_header={'system': "10-20 International System"},
        after_channels={'event_onset_sample_note': "First 60 s of each EDF chopped into fixed non-overlapping windows, no cue/trigger -- no real onset to mark."},
        newline=False)


if __name__ == "__main__":
    main()
