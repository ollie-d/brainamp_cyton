import ezbci as ez
import numpy as np
import matplotlib.pyplot as plt
import getpass
from scipy.signal import hilbert
from numba import jit, njit
import collections
import re
from scipy.signal import butter, sosfiltfilt, sosfreqz  # for filtering
import scipy.signal as signal
import copy

def photosensor_onsets(photo, off_win=[0, 1000], threshold=3, impulse=[0, 0, 0, 0, 0, 1]):
    '''Return photosensor flash onsets
    
    This function will take a photoresistor 1D array of timeseries data
    and return the onsets of a bright flash on the screen.
    This is written to work with a single perfect white (255, 255, 255) flash against an
    otherwise perfect black (0, 0, 0) background.
    Unlike previous attempts, this function first takes the natural log of the
    photosensor channel in order to have a more reliable mean and variance.
    We will use 3 variances over the mean to initially filter the signal.
    After binarizing the signal, we apply a convolution-like operation where we check for
    the impulse response's locations. 
    This is done by treating this as a pattern matching task in order to utilize the speed
    of numpy.where rather than running various nested loops.
    
    Parameters
    ----------
        photo : 1D array-like
            Timeseries photosensor channel to calculate onsets
        off_win : tuple-like (optional)
            Indices where the screen is black. Used to compute statistics. Default [0, 1000]
        threshold : float (optional)
            Number of variances above the mean required to trigger the log-onset detection
        impulse : array-like (optional)
            Impulse array which is used to pattern match onsets
            
    Returns
    -------
        onsets : numpy.array
            Array of indices where photosensor is activated
            
    TODO
    ----
        Re-write pattern grabbing using striding
        https://stackoverflow.com/questions/43413582/selecting-multiple-slices-from-a-numpy-array-at-once
    
    Notes
    -----
        Created : 
            [03May2021] Alessandro "Ollie" D'Amico (ollie-d)
        Last Modified :
            [03May2021] Alessandro "Ollie" D'Amico (ollie-d)
    '''
    
    # Let's first create an empty array to contain our log-onsets
    log_onsets = np.zeros_like(photo)
    
    # We will now calculate the log and compute our statistics
    photo_log = np.log(photo)
    zero_mean = np.mean(photo_log[off_win[0]:off_win[1]])
    zero_var  = np.var(photo_log[off_win[0]:off_win[1]])

    # Now we can set our log_onsets to 1 when our threshold is surpassed
    log_onsets[np.where(photo_log >= (zero_mean + (threshold * zero_var)))] = 1

    # In order to efficiently locate our onsets, let's create a string impulse
    impulse_str = str(np.array(impulse))

    # We will now find the location of all of the ones and grab these indices plus len(impulse)-1 
    ones = np.where(log_onsets == 1)[0]
    starts = ones - len(impulse) + 1

    # Finally, we can search for our patterns iteratively and return the onsets
    patterns = []
    for i in range(len(ones)):
        patterns.append(str(log_onsets[starts[i]:ones[i] + 1].astype(int)))
    patterns = np.array(patterns)

    return ones[np.where(patterns == impulse_str)]

@njit
def lsl_onsets(eeg_time, event_time):
    output = [] # faster to append to list than pre-allocated np.zeros_like
    for i in range(len(event_time)):
        output.append(np.argmin(np.abs(eeg_time-event_time[i])))
    return np.array(output)
    
def get_lsl_offsets(EEG, photo_chan, thresh=150):
    '''
        Return delays of all LSL markers
        Returned array should be length of markers otherwise thresh should be adjusted
        or something has gone terribly wrong/delay is heinous
        
        All non-zero elements have a valid offset time
        Currently offset is absolute, it does not indicate the direction of the offset.
        For all recorded cases, LSL onset preceeds the photosensor onset
    '''
    
    # If we have photosensor state 0 markers (6666), use 1st for 'off_win'
    temp_ = np.where(np.array(EEG['event_data']).flatten() == ['6666'])[0]
    win_0 = 0
    win_1 = 500
    if len(temp_) > 0: # Essentially checks if '6666' exists
        event_ix = temp_[0]
        event_time = EEG['event_time'][event_ix]
        win_0 = np.argmin(np.abs(EEG['eeg_time'] - event_time ))
        win_1 = win_0 + win_1 # [0, 500] is default
    
    # Create critical variables
    photos = photosensor_onsets(EEG['eeg_data'][:, photo_chan], off_win = [win_0, win_1])
    lsls = lsl_onsets(EEG['eeg_time'], EEG['event_time'])
    
    diff = np.subtract.outer(photos, lsls) # compute matrix of element-wise vector differences
    abs_diff = np.abs(diff)                # take absolute value
    
    # Set anything greater than the threshold to the 0
    abs_diff[np.where(abs_diff > thresh)] = 0
    
    # Negate remaining values
    abs_diff = -1*abs_diff
    
    # Collapse rows by computing the sum and negate once again
    delays = -1*sum(abs_diff, 0)
    
    return delays, photos, lsls
    
def epoch_photo(EEG, epoch_s, epoch_e, event, photo_chan, lsl_thresh=150):
    '''
        Epoch using photosensor
        Operates on all channels (this can be changed later)
    '''
    
    # Compute LSL offsets and get lsl and photo sensor onset indices
    delays, photos, lsls = get_lsl_offsets(EEG, photo_chan, lsl_thresh)
    
    # Find locations of event in marker-index space
    mrks = list(np.array(EEG['event_data']).ravel()) # flatten list
    events_ix = [i for i, item in enumerate(mrks) if re.search(event, item)]
    
    # Use the marker-index space indices and lsls to get onset in EEG-index space
    onsets_ix = lsls[events_ix]
    
    # Correct starts_ix using delays (all of these values should be non-zero)
    if all(delays[events_ix] > 0):
        onsets_ix += delays[events_ix]
    else:
        raise(Exception('All delays of photosensor-locked LSL markers must be non-zero. Check your inputs.'))
        
    
        
    # Translate epoch start/end into index space
    dt = 1000 / EEG['fs']
    s_ix = np.round(epoch_s / dt).astype(int)
    e_ix = np.round(epoch_e   / dt).astype(int)
    
    # Epoch should be epochs x samples x channels
    erp = np.zeros((len(onsets_ix), e_ix-s_ix, EEG['eeg_data'].shape[1]))
    for i in range(len(onsets_ix)):
        t0 = onsets_ix[i]
        erp[i, :, :] = EEG['eeg_data'][s_ix+t0:t0+e_ix, :]
        
    # Generate times and an ERP dict to return
    ERP = {'bin_data': erp,
           'bin_times': np.arange(epoch_s, epoch_e, (1000 / EEG['fs'])),
           'events': np.array(mrks)[events_ix],
           'fs': EEG['fs'],
           'channels': EEG['channels'],
           'onset_times': np.array(EEG['event_time'])[events_ix]}
    
    return ERP
   
def epoch_delayed(EEG, epoch_s, epoch_e, event, photo_chan, lsl_thresh=150):
    # Offset is currently always assume to be positive. 
    # We will epoch from epoch_s+offset to epoch_e+offset
    # Offsets are in indices
    
    # Compute LSL offsets and get lsl and photo sensor onset indices
    delays, _, lsls = get_lsl_offsets(EEG, photo_chan, lsl_thresh)
    
    offset = int(np.round(np.mean(delays[np.where(delays > 0)])))
    
    # Find locations of event in marker-index space
    mrks = list(np.array(EEG['event_data']).ravel()) # flatten list
    events_ix = [i for i, item in enumerate(mrks) if re.search(event, item)]

    # Use the marker-index space indices and lsls to get onset in EEG-index space
    onsets_ix = lsls[events_ix]
    
    # Correct starts_ix using delays (non-zero requirement not needed for feedback)
    onsets_ix += offset

    # Translate epoch start/end into index space
    dt = 1000 / EEG['fs']
    s_ix = np.round(epoch_s / dt).astype(int)
    e_ix = np.round(epoch_e   / dt).astype(int)
    
    # Epoch should be epochs x samples x channels
    erp = np.zeros((len(onsets_ix), e_ix-s_ix, EEG['eeg_data'].shape[1]))
    for i in range(len(onsets_ix)):
        t0 = onsets_ix[i]
        erp[i, :, :] = EEG['eeg_data'][s_ix+t0:t0+e_ix, :]
        
    # Generate times and an ERP dict to return
    ERP = {'bin_data': erp,
           'bin_times': np.arange(epoch_s, epoch_e, (1000 / EEG['fs'])),
           'events': np.array(mrks)[events_ix],
           'fs': EEG['fs'],
           'channels': EEG['channels']}
    
    return ERP

def epoch(EEG, epoch_s, epoch_e, event):
    ''' Normal epoch
        Don't use photosensor or LSL delay, just epoch to marker onsets
    '''
    
    # Get marker onsets
    lsls = lsl_onsets(EEG['eeg_time'], EEG['event_time'])
    
    # Find locations of event in marker-index space
    mrks = list(np.array(EEG['event_data']).ravel()) # flatten list
    events_ix = [i for i, item in enumerate(mrks) if re.search(event, item)]

    # Use the marker-index space indices and lsls to get onset in EEG-index space
    onsets_ix = lsls[events_ix]
    
    # Translate epoch start/end into index space
    dt = 1000 / EEG['fs']
    s_ix = np.round(epoch_s / dt).astype(int)
    e_ix = np.round(epoch_e   / dt).astype(int)
    
    # Epoch should be epochs x samples x channels
    erp = np.zeros((len(onsets_ix), e_ix-s_ix, EEG['eeg_data'].shape[1]))
    onset_times = []
    for i in range(len(onsets_ix)):
        t0 = onsets_ix[i]
        onset_times.append(t0)
        erp[i, :, :] = EEG['eeg_data'][s_ix+t0:t0+e_ix, :]
        
    # Generate times and an ERP dict to return
    ERP = {'bin_data': erp,
           'bin_times': np.arange(epoch_s, epoch_e, (1000 / EEG['fs'])),
           'onset_times': onset_times,
           'events': np.array(mrks)[events_ix],
           'fs': EEG['fs'],
           'channels': EEG['channels'],
           'onset_times': lsls}
    
    return ERP

def bl_correct(ERP, bl_s, bl_e, ignore=None):
    ignored_indices = []
    if ignore != None:
        if type(ignore) != list:
            ignore = list(ignore)
        for channel in ignore:
            channel_ix = ERP['channels'][channel]
            ignored_indices.append(channel_ix)
        indices_to_use = [x for x in range(ERP['bin_data'].shape[-1]) if x not in ignored_indices]
    else:
        indices_to_use = [x for x in range(ERP['bin_data'].shape[-1])]
        
    # baseline correct non-ignored channel indices
    blc = copy.deepcopy(ERP['bin_data'])
    times = ERP['bin_times']
    num_epochs, num_timepoints, num_channels = ERP['bin_data'].shape
    baseline_ix = np.where((times >= bl_s) & (times <= bl_e))[0]

    # TODO: Make this efficient when you have more time
    for ch in indices_to_use:
        for ep in range(num_epochs):
            blc[ep, :, ch] -= np.mean(blc[ep, baseline_ix, ch])
            assert(np.isclose(np.mean(blc[ep, baseline_ix, ch]), 0.0))
    
    ERP_ = copy.deepcopy(ERP)
    ERP_['bin_data'] = copy.deepcopy(blc)
    
    return ERP_

def erp2_to_erp1(ERP):
    # Transpose ERP format from EzBCI2 to format from EzBCI1
    ERP_ = copy.deepcopy(ERP)
    ERP_['bin_data'] = ERP_['bin_data'].transpose(2, 1, 0)
    return ERP_
