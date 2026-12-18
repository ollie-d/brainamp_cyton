# Comparing Simultaneous Scalp EEG Recordings from the OpenBCI Cyton and Brain Products BrainAmp
Repository containing data and analysis code for my Sensors 2026 paper:

```
@article{damico2026brainamp_cyton,
  title={Comparing Simultaneous Scalp {EEG} Recordings from the {OpenBCI} Cyton and Brain Products {BrainAmp}},
  author={{D’Amico}, Alessandro and {de Sa}, Virginia R},
  journal={Sensors},
  volume={26},
  number={4},
  pages={1153},
  year={2026},
  publisher={MDPI}
}
```

## Repository Organization
All analyses for the paper were conducted using Jupyter Notebooks (.ipynb) files included in the main directory. They are expected to be run in order:
1. 1-wrangle_and_preprocess_raw_data
2. 2-epoch_data
3. 3a-within_subject_aggregation
4. 3b-within_subject_tables
5. 4b-analyze_noise
6. 5a-plot_figures

The pipeline is not optimized, not fully automated, and not easily transposable into formats expected by popular EEG processing libraries like EEGLAB or MNE. All EEG processing is done with NumPy/SciPy code and not a purpose-built EEG library. This was a design decision that I would not recommend following. If you're interested in getting data into MNE, you'll only really need notebook 1 if you want the raw data and notebook 2 if you want the epoched data.

All data were recorded from a Brain Products BrainAmp and OpenBCI Cyton simultaneously. Each paradigm was programmed using the Godot game engine (repository currently private). The LabStreamingLayer (LSL) protocol was used to send EEG and photosensor data as well as event markers. Synchronization of the LSL streams was done using LabRecorder. 

## Licensing
This repository contains three different licenses.
1. All code is covered under the MIT License
2. All data is covered under the Creative Commons Attribution 4.0 license
3. The rejected manuscript for my pilot study is under an All Rights Reserved copyright. The file is included for your own reference if you intend to inspect those files for whatever reason. 
