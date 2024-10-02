import matplotlib.pyplot as plt
import numpy as np
import ezbci as ez
import ezbci2 as ez2
from scipy import signal
import pandas as pd
import copy
import pickle
from scipy import stats
from meegkit.detrend import detrend as meeg_detrend #https://nbara.github.io/python-meegkit/auto_examples/example_detrend.html

def extract_condition(ERP, event):
    # Extract only the data containing the event as an exact match
    ret_ERP = copy.deepcopy(ERP)
    
    # have specific check to not match non-target when we match target
    if 'non' not in event:
        indices = np.where(np.char.find(ERP['events'], event) != -1)[0]
        non_indices = np.where(np.char.find(ERP['events'], 'non') == -1)[0]
        valid_indices = np.intersect1d(indices, non_indices)
    else:
        valid_indices = np.where((np.char.find(ERP['events'], event) != -1))[0]
    
    ret_ERP['erp_data'] = ret_ERP['erp_data'][valid_indices, :, :]
    ret_ERP['aligned'] = ret_ERP['aligned'][valid_indices]
    ret_ERP['events'] = np.array(ret_ERP['events'])[valid_indices]
    
    return ret_ERP

def drop_unaligned(ERP):
    # Only keep indices which are aligned across Cyton + BrainAmp
    ret_ERP = copy.deepcopy(ERP)
    
    valid_indices = np.where(ERP['aligned'])[0]
    
    ret_ERP['erp_data'] = ret_ERP['erp_data'][valid_indices, :, :]
    ret_ERP['aligned'] = ret_ERP['aligned'][valid_indices]
    ret_ERP['events'] = np.array(ret_ERP['events'])[valid_indices]
    
    return ret_ERP

def svt(ERP, window_s, window_e, threshold=100):
    # in-place
    good_indices = []
    bad_erps = []
    s = np.where(ERP['bin_times'] == window_s)[0][0]
    e = np.where(ERP['bin_times'] == window_e)[0][0]
    for i in range(ERP['bin_data'].shape[0]):
        if np.max(np.abs(ERP['bin_data'][i, s:e, 0:14])) < threshold:
            good_indices.append(i)
        else:
            bad_erps.append(ERP['bin_data'][i, :, :])
    
    # Store drop rate (really this is keep rate)
    drop_rate = (ERP['bin_data'].shape[0] - len(good_indices)) / ERP['bin_data'].shape[0]
    ERP['bin_data'] = ERP['bin_data'][good_indices, :, :]
    ERP['events'] = np.array(ERP['events'])[good_indices]
    ERP['drop_rate'] = drop_rate
    return drop_rate, bad_erps


# Detrend each epoch
def detrend_epoch(ERP):
    num_epochs, num_timepoints, num_channels = ERP['bin_data'].shape
    
    for epoch_ix in range(num_epochs):
        for chan_ix in range(num_channels):
            ERP['bin_data'][epoch_ix, :, chan_ix] = signal.detrend(ERP['bin_data'][epoch_ix, :, chan_ix])

            
def detrend_epoch_with_baseline(ERP, bl_s, bl_e):
    num_epochs, num_timepoints, num_channels = ERP['bin_data'].shape
    times = ERP['bin_times']
    detrend_weights = np.zeros(num_timepoints)
    bl_s_ix = np.where(times == bl_s)[0][0]
    bl_e_ix = np.where(times == bl_e)[0][0]
    detrend_weights[bl_s_ix:bl_e_ix] = 1
    
    for epoch_ix in range(num_epochs):
        for chan_ix in range(num_channels):
            detrended_data, _, _ = meeg_detrend(ERP['bin_data'][epoch_ix, :, chan_ix], 1, detrend_weights)
            ERP['bin_data'][epoch_ix, :, chan_ix] = detrended_data


def abline(slope, intercept):
    #https://stackoverflow.com/questions/7941226/how-to-add-line-based-on-slope-and-intercept
    """Plot a line from slope and intercept"""
    axes = plt.gca()
    x_vals = np.array(axes.get_xlim())
    y_vals = intercept + slope * x_vals
    plt.plot(x_vals, y_vals, 'k--')


def drop_incorrect_trials(EEG, remove_double_responses=True):
    data = {'events': EEG['event_data'], 'event_time': EEG['event_time']}

    df = pd.DataFrame(data)
    
    if remove_double_responses:
        #-- Detect double response trials
        # This pattern finds two consecutive 'R_' events
        pattern = r'R_\w+, R_\w+'

        # Create a column with concatenated events to detect the pattern
        df['concat'] = df['events'] + ', ' + df['events'].shift(-1)

        # Detect repeating R_ events using regex
        df['repeating_R'] = df['concat'].str.contains(pattern)

        # Replace NaNs in repeated_R column with False
        df['repeating_R'] = df['repeating_R'].fillna(False)

        # Drop these rows
        df = df[~df['repeating_R']]

    #-- Detect incorrect trials
    pattern = r'R_incorrect\w+'
    df['incorrect'] = df['events'].str.contains(pattern)

    # Set all rows related to stim markers to incorrect alongside the responses
    incorrect_resp_ixs = np.where(df['incorrect'].values)[0]
    incorrect_stim_ixs = incorrect_resp_ixs - 1
    incorrect_stim_ixs = incorrect_stim_ixs[incorrect_stim_ixs >= 0]
    df.loc[incorrect_stim_ixs, 'incorrect'] = True

    # Drop all stim and resp rows with incorrect trials
    df = df[~df['incorrect']]

    # Overwrite EEG data and return
    EEG['event_data'] = df['events'].values
    EEG['event_time'] = df['event_time'].values

    return EEG
    
def epoch_with_average_photosensor_delay(EEG_, epoch_s, epoch_e, event, channel, drop_incor_resp=True, verbose=True):
    # This uses the average approach -- per-epoch approach defined in ezbci2
    photo_chan_ix = EEG_['channels'][channel]
    EEG = copy.deepcopy(EEG_)
    ERP = ez2.epoch(EEG, epoch_s, epoch_e, event)
    times = ERP['bin_times']
    
    mean_photo = np.mean(ERP['bin_data'][:, :, photo_chan_ix], 0)
    mean_onset_ix = np.min(np.where(mean_photo != 0.0)[0])
    mean_onset_time = int(times[mean_onset_ix])
    
    if verbose:
        print(f'   average onset delay for "{event}" is: {mean_onset_time} ms')
    
    EEG['event_time'] += mean_onset_time
    
    if drop_incor_resp:
        EEG = drop_incorrect_trials(EEG)
        
    ERP = ez2.epoch(EEG, epoch_s, epoch_e, event)
    EEG = None
    return ERP

def write_pickle(data, filename):
    with open(filename, 'wb') as file:
        pickle.dump(data, file)


def epoch_bl_svt(EEG, epoch_s, epoch_e, bl_s, bl_e, window_s, window_e, event, remove_incor_trials, use_photosensor=True):
    if use_photosensor:
        ERP = epoch_with_average_photosensor_delay(EEG, epoch_s, epoch_e, event, 'Photo_BV', remove_incor_trials)
    else:
        ERP  = ez2.epoch(EEG, epoch_s, epoch_e, event)
    ERP = ez2.bl_correct(ERP, bl_s, bl_e, ignore=['Photo_Cyton_Raw', 'Photo_BV'])
    drop_rate,  bad_trials  = svt(ERP,  window_s, window_e, threshold=100)
    ERP['drop_rate'] = drop_rate
    return ERP

def compute_point_by_point_std(erp_data, _times, bl_s, bl_e, win_s, win_e):
    ret = {}
    
    baseline_ixs = np.where((_times >= bl_s) & (_times <= bl_e))[0]
    window_ixs = np.where((_times >= win_s) & (_times <= win_e))[0]
    
    # We compute our standard deviations PER TIME POINT
    # sds should be of size len(baseline_ix OR window_ix)
    bl_sds = []
    win_sds = []
    for bl_ix in baseline_ixs:
        bl_sds.append(np.std(erp_data[:, bl_ix], ddof=1))  
    for win_ix in window_ixs:
        win_sds.append(np.std(erp_data[:, win_ix], ddof=1))
    
    assert(len(bl_sds)  == len(baseline_ixs))
    assert(len(win_sds) == len(window_ixs))
    
    # Return the mean across the point-by-point stds
    ret['baseline_sd'] = np.mean(bl_sds)
    ret['window_sd'] = np.mean(win_sds)
    return ret