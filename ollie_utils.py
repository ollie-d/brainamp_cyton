import matplotlib.pyplot as plt
import numpy as np
import ezbci as ez
import ezbci2 as ez2
from sklearn.cross_decomposition import CCA
from scipy import signal, fft, stats
import pandas as pd
import os
import copy
import pickle
from meegkit.detrend import detrend as meeg_detrend #https://nbara.github.io/python-meegkit/auto_examples/example_detrend.html
from PIL import Image
from matplotlib.ticker import FormatStrFormatter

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

def svt(ERP, window_s, window_e, channels=np.arange(16), threshold=100):
    # in-place
    cy_channels = [0, 1,  2,  3,  4,  5,  6,  7]
    bv_channels = [8, 9, 10, 11, 12, 13, 14, 15]
    good_indices = []
    bad_erps = []
    bad_cy_channels = []
    bad_bv_channels = []
    s = np.where(ERP['bin_times'] == window_s)[0][0]
    e = np.where(ERP['bin_times'] == window_e)[0][0]
    for i in range(ERP['bin_data'].shape[0]):
        if np.max(np.abs(ERP['bin_data'][i, s:e, channels])) < threshold:
            good_indices.append(i)
        else:
            # Create a 1-hot encoding vector per trial to indicate bad channels
            # Note: using ints as I'll be using subtraction later
            bad_erps.append(ERP['bin_data'][i, :, :])
            bad_cy_chs_this_trial = []
            bad_bv_chs_this_trial = []
            for ch in channels:
                if np.max(np.abs(ERP['bin_data'][i, s:e, ch])) >= threshold:
                    if ch in cy_channels:
                        bad_cy_chs_this_trial.append(1)
                    elif ch in bv_channels:
                        bad_bv_chs_this_trial.append(1)
                else:
                    if ch in cy_channels:
                        bad_cy_chs_this_trial.append(0)
                    elif ch in bv_channels:
                        bad_bv_chs_this_trial.append(0)
            
            assert((len(bad_cy_chs_this_trial)+len(bad_bv_chs_this_trial)) > 0)
            bad_cy_channels.append(bad_cy_chs_this_trial)
            bad_bv_channels.append(bad_bv_chs_this_trial)
    
    # Store drop rate (really this is keep rate)
    drop_rate = (ERP['bin_data'].shape[0] - len(good_indices)) / ERP['bin_data'].shape[0]
    ERP['bin_data'] = ERP['bin_data'][good_indices, :, :]
    ERP['events'] = np.array(ERP['events'])[good_indices]
    ERP['drop_rate'] = drop_rate
    return drop_rate, bad_erps, bad_cy_channels, bad_bv_channels


# Detrend each epoch
def detrend_epoch(_ERP, return_slopes=False):
    # Always returns a copy
    ERP = copy.deepcopy(_ERP)
    
    num_epochs, num_timepoints, num_channels = ERP['bin_data'].shape
    times = ERP['bin_times']
    
    slope_epoch_array = []
    for epoch_ix in range(num_epochs):
        chan_array = []
        for chan_ix in range(num_channels):
            _data = ERP['bin_data'][epoch_ix, :, chan_ix]
            _slope, _, _, _, _ = stats.linregress(times, _data)
            ERP['bin_data'][epoch_ix, :, chan_ix] = signal.detrend(_data)
            chan_array.append(_slope)
        
        if return_slopes:
            assert(len(chan_array) == num_channels)
        slope_epoch_array.append(chan_array)
    
    if return_slopes:
        assert(len(slope_epoch_array) == num_epochs)

    if return_slopes:
        return ERP, np.array(slope_epoch_array)
    return ERP

            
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
        df['concat'] = df['events'] + ', ' + df['events'].shift(-1)
        df['repeating_R'] = df['concat'].str.contains(pattern)

        # Edit the last entry in the two NaNified columns
        # Note: the concat value is just blank rather than NaN now -- might not be desirable, but fine for my uses
        df.loc[df.index.stop-1, ['concat', 'repeating_R']] = ['', False]

        # Drop any double response rows
        df = df[df['repeating_R'] != True]

    #-- Detect incorrect trials
    # Note: this won't drop trials in ERN since that uses the R_valid_incorrect pattern!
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
    
def epoch_with_average_photosensor_delay(EEG_, epoch_s, epoch_e, event, channel, drop_incor_resp=True, verbose=False):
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


def read_pickle(filename):
    ret_data = None
    with open(filename, 'rb') as data: 
        ret_data = pickle.load(data)
    return ret_data


def epoch_bl_svt(EEG, epoch_s, epoch_e, bl_s, bl_e, window_s, window_e, event, remove_incor_trials, use_photosensor=True, svt_thresh=100):
    if use_photosensor:
        ERP = epoch_with_average_photosensor_delay(EEG, epoch_s, epoch_e, event, 'Photo_BV', remove_incor_trials)
    else:
        ERP  = ez2.epoch(EEG, epoch_s, epoch_e, event)
    ERP = ez2.bl_correct(ERP, bl_s, bl_e, ignore=['Photo_Cyton_Raw', 'Photo_BV'])
    drop_rate,  bad_trials, bad_cy, bad_bv  = svt(ERP,  window_s, window_e, threshold=svt_thresh)
    ERP['drop_rate'] = drop_rate
    return ERP, bad_trials, bad_cy, bad_bv

def compute_point_by_point_std(erp_data, _times, bl_s, bl_e, win_s, win_e, return_mean=True):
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
    if return_mean:
        ret['baseline_sd'] = np.mean(bl_sds)
        ret['window_sd'] = np.mean(win_sds)
    else:
        ret['baseline_sd'] = bl_sds
        ret['window_sd'] = win_sds
    return ret

def crop_erp_image_for_poster(filename):
    img = Image.open(filename)
    box = (630, 15, 4755, 1965)
    cropped_img = img.crop(box)
    cropped_img.save(filename) # overwrite

def even_odd_split(array, axis):
    even_ixs = [x for x in range(0,array.shape[axis],2)]
    odd_ixs  = [x for x in range(1,array.shape[axis],2)]
    
    return array.take(indices=even_ixs, axis=axis), array.take(indices=odd_ixs, axis=axis)

def plot_labeled_hline(
    y_value, 
    label_x_pos, 
    color, 
    linestyle, 
    upper_text='', 
    lower_text='', 
    font_size=12, 
    y_spacer=0.05,
    x_min=0.02, 
    x_max=0.98, 
):
    plt.axhline(y=y_value, xmin=x_min, xmax=x_max, color=color, linestyle=linestyle)
    
    # Upper label
    plt.text(x=label_x_pos, y=y_value+y_spacer, s=upper_text, color=color, ha='center', va='bottom', fontsize=font_size)
    
    # Lower label
    plt.text(x=label_x_pos, y=y_value-y_spacer, s=lower_text, color=color, ha='center', va='top', fontsize=font_size)
    

def ba_plot_analysis(method_A, method_B, times, _window_s, _window_e, color='black', figure_h=7, upper_limit=None, lower_limit=None, cutoff=0.0, use_ratio=False):
    # Let's do a B&A plot analysis
    # We need (according to Giavarina)
    # Method A Data (units) | Method B Data (units) | mean(A+B)/2 (units) | A-B (units) | (A - B) / Mean (%)
    win_ixs = np.where((times >= _window_s) & (times <= _window_e))[0]
    A = np.mean(method_A[:, win_ixs], 1)
    B = np.mean(method_B[:, win_ixs], 1)
    assert(A.shape == B.shape)

    mean = (A+B)/2
    diff = A - B
    if cutoff <= 0.0:
        diff_no_extrema = diff
    else:
        extreme_cutoff = int(round(len(diff)*cutoff))
        diff_no_extrema = np.sort(diff)[extreme_cutoff:-extreme_cutoff]
    
    ratio = diff / mean

    if lower_limit is None:
        lower_limit = np.percentile(diff_no_extrema, 2.5)
    med_of_diff = np.percentile(diff, 50)
    if upper_limit is None:
        upper_limit = np.percentile(diff_no_extrema, 97.5)

    x = mean
    y = diff
    if use_ratio:
        y = ratio

    # Compute the amount of data within the 95% interval and outside of it
    y_within_ixs = np.where((y > lower_limit) & (y < upper_limit))[0]
    y_outside_ixs = np.array([i for i in range(len(y)) if i not in y_within_ixs])
    assert(y_outside_ixs.shape[0] + y_within_ixs.shape[0] == y.shape[0])

    data_color = color

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(figure_h, figure_h), dpi=300)
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')

    # Plot the actual data
    # B3 is 70% opacity
    plt.scatter(x[y_within_ixs], y[y_within_ixs], c='#FFFFFF00', edgecolors=f'{data_color}', marker='o')
    plt.scatter(x[y_outside_ixs], y[y_outside_ixs], c="gray", marker='x')

    #plt.plot(x[y_within_ixs], y[y_within_ixs], 'bo', alpha=0.3)
    #plt.plot(x[y_outside_ixs], y[y_outside_ixs], 'rx', alpha=0.5)
    #plt.plot(x, y, 'ko', alpha=0.3)

    # Plot the major hlines with labels 
    '''
    plt.hlines(
        [med_of_diff, lower_limit, upper_limit, 0],
        xmin=min(x),
        xmax=max(x),
        colors=['k', 'r', 'r', 'k'],
        linestyles=['solid', 'dashed', 'dashed', 'dotted']
    );
    '''

    plot_labeled_hline(med_of_diff, .85*max(x), '#000000', '--', upper_text='Median', lower_text=f'{med_of_diff:.2f}')
    #plot_labeled_hline(0, .85*max(x), color='#00000099', linestyle='dotted')
    plot_labeled_hline(upper_limit, .85*max(x), '#000000', '--', upper_text='97.5$^{th}$%', lower_text=f'{upper_limit:.2f}')
    plot_labeled_hline(lower_limit, .85*max(x), '#000000', '--', upper_text='2.5$^{th}$%', lower_text=f'{lower_limit:.2f}')


    plt.xlabel(r'Average of BrainAmp and Cyton ($\mu$V)');
    plt.ylabel(r'BrainAmp $-$ Cyton ($\mu$V)');
    
    num_points_total = len(y)
    num_points_within_95 = len(y_within_ixs)
    percent_within_95_CI = 100*(num_points_within_95/num_points_total)
    print(f"Percentage of points within limits: {percent_within_95_CI:0.2f}%")
    print(f"Bias (closer to 0 is better): {med_of_diff:0.2f} uV")
    #print(f"Shapiro-Wilk statistic (closer to 1 means more normal): {shapiro_stat:0.2f}")



    # Compute various normalcy tests
    shapiro_stat = stats.shapiro(diff).pvalue
    ks_stat = stats.kstest(diff, stats.norm.cdf).pvalue
    dagostino_stat = stats.normaltest(diff).pvalue
    if shapiro_stat < 0.05 and ks_stat < 0.05 and dagostino_stat < 0.05:
        print(f"Data are not normal:\n  - Shapiro-Wilkinson (p < {shapiro_stat})\n  - D'Agostino-Pearson (p < {dagostino_stat})\n  - Kolmogorov-Smirnov (p < {ks_stat})")
    
    ret = {
        'shapiro_pvalue': shapiro_stat,
        'ks_pvalue': ks_stat,
        'dagostino_pvalue': dagostino_stat,
        'percent_within_95_CI': percent_within_95_CI,
        'counts': f'total={num_points_total},within95={num_points_within_95}'
    }
    return ret, lower_limit, upper_limit

def initialize_nice_plot(times, y_min, y_max, fig_w, fig_h):
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(fig_w, fig_h), dpi=300)
    plt.ylim([y_min, y_max])
    ax.spines['left'].set_position('zero')
    ax.spines['bottom'].set_position('zero')
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
    ax.set_facecolor('white')

    plt.tick_params(axis='both', which='major', labelsize=12, width=1, length=8, direction='inout')
    plt.gca().xaxis.set_major_formatter(FormatStrFormatter('%1f'))
    plt.gca().yaxis.set_major_formatter(FormatStrFormatter('%1f'))

    # Plot 0 data just to initialize the line
    plt.plot(times, np.zeros_like(times), c='#FFFFFF00', linestyle=None)

    # Create the y-label at the final tick mark
    y_label = r'$\mu$V'
    x_label = r'ms'

    # Get current x and y tick labels
    x_ticks = plt.xticks()[0]
    y_ticks = plt.yticks()[0]

    x_ticks = [f"{x:.0f}" for x in np.nditer(x_ticks)]
    y_ticks = [f"{x:.0f}" for x in np.nditer(y_ticks)]

    # Modify the final tick labels
    x_ticks[-2] = f'{x_ticks[-2]} {x_label}'
    y_ticks[-2] = f'{y_ticks[-2]} {y_label}'

    # Set modified tick labels
    plt.xticks(ticks=plt.xticks()[0][1:-1], labels=x_ticks[1:-1])
    plt.yticks(ticks=plt.yticks()[0][1:-1], labels=y_ticks[1:-1])

    ax2 = ax.secondary_xaxis("bottom")
    ax2.tick_params(axis='both', which='major', labelsize=12, width=1, length=8, direction='inout')
    ax2.set_xticks(ticks=ax.get_xticks(), labels=x_ticks[1:-1])

    #x_ticks = ['' for x in np.nditer(x_ticks)]
    plt.xticks(ticks=plt.xticks()[0], labels=['' for x in range(len(plt.xticks()[0]))])

    # Save x and y lim for diff plot
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    
    return fig, ax

def epoch_single_channel(EEG_stream, marker_stream, channel, event, epoch_len_sec):
    sampling_rate = float(EEG_stream['info']['nominal_srate'][0])
    dt_sec = 1.0/sampling_rate
    event_ix = np.where(marker_stream['time_series'] == str(event))[0][0]
    
    # This is the time of the event
    event_time = marker_stream['time_stamps'][event_ix]
    
    # Find all time-points within a dt_sec from the event time
    potential_ixs = np.isclose(EEG_stream['time_stamps'], event_time, atol=dt_sec)
    
    # Index all of the true values (should be between 1-3) and pick the first one
    eeg_onset_ix = np.where(potential_ixs)[0][0]
    
    # Extract data from this onset to epoch_len_sec
    num_samples = int(round(epoch_len_sec / dt_sec))
    return EEG_stream['time_series'][eeg_onset_ix:eeg_onset_ix+num_samples, int(channel)]

def sin_wave(frequency, timepoints, amplitude=1, phase=0):
    # Note: timepoints should be in seconds
    return amplitude * np.sin((2*np.pi * frequency * timepoints) + phase)

def cos_wave(frequency, timepoints, amplitude=1, phase=0):
    # Note: timepoints should be in seconds
    return amplitude * np.cos((2*np.pi * frequency * timepoints) + phase)

def morlet_stdev(frequency, num_cycles=6):
    return num_cycles / (2*np.pi*frequency)

def gaussian_window(timepoints, stdev, amplitude=1):
    return amplitude * np.exp(-np.power(timepoints, 2) / (2*np.power(stdev, 2)))

def morlet_wavelet(frequency, timepoints, num_cycles=6, amplitude=1, phase=0):
    _wave = cos_wave(frequency, timepoints, amplitude, phase)
    _stdev = morlet_stdev(frequency, num_cycles)
    _window = gaussian_window(timepoints, _stdev, amplitude)
    return  _wave * _window

def complex_morlet_wavelet(times, freq, sigma):
    return np.exp(2*1j*np.pi*freq*times) * np.exp(-times**2/(2*sigma**2))

def fwhm_morlet_wavelet(times, freq, h):
    # h is in sec
    return np.exp(2*1j*np.pi*freq*times) * np.exp(-4*np.log(2)*times**2/h**2)

def create_zero_centered_time(num_samples, fs):
    boundary = (num_samples / fs) / 2
    return np.linspace(-boundary, boundary, num_samples)

def compute_psd(data_signal, sampling_rate, segment_len_sec=4, max_freq=65, use_welch=False):
    # Works on 1D data, could be modified to work on 2D, but my analysis is 1D
    nperseg = int(np.round(sampling_rate * segment_len_sec))

    # Make sure nperseg doesn't exceed maximum signal length
    nperseg = min(len(data_signal), nperseg)
    
    if use_welch:
        f, pxx = signal.welch(data_signal, sampling_rate, nperseg=nperseg, noverlap=0)
    else:
        pxx = fft.rfft(data_signal)
        f = fft.rfftfreq(len(data_signal), 1/sampling_rate)
    
    ixs = np.where(f <= max_freq)[0]
    frequency_bins = f[ixs]
    spectral_power = pxx[ixs]
    
    return spectral_power, frequency_bins 

def rmse(recorded_signal, ideal_signal):
    # Note: units are preserved so this is still in uV
    return np.sqrt(np.mean((recorded_signal - ideal_signal) ** 2))

def mae(recorded_signal, ideal_signal):
    # Mean absolute error -- better I believe, to capture oscillatory activity centered at 0
    return np.mean(np.abs(recorded_signal - ideal_signal))

def maape(recorded_signal, ideal_signal):
    assert(recorded_signal.shape == ideal_signal.shape)
    assert(len(recorded_signal.shape) == 1)
    
    n_obs = recorded_signal.shape[0]
    thetas = []
    for obs in range(n_obs):
        numerator = np.abs(ideal_signal[obs] - recorded_signal[obs])
        denominator = np.abs(ideal_signal[obs])
        theta = np.arctan(numerator / denominator)
        thetas.append(theta)

    return np.sum(thetas) / n_obs

def textbox(xmin, xmax, ymin, ymax, text_y, text):
    plt.vlines([xmin], ymin=ymin, ymax=ymax, color='black', linestyle=(0, (1, 1)), linewidth=1)
    plt.vlines([xmax], ymin=ymin, ymax=ymax, color='black', linestyle=(0, (1, 1)), linewidth=1)
    plt.hlines([ymax], xmin=xmin, xmax=xmax, color='black', linestyle=(0, (1, 1)), linewidth=1)
    plt.text((xmin+xmax)/2, text_y, text, horizontalalignment='center', verticalalignment='center')

def load_erps(in_dir, task, trial_type, to_detrend=False, sid=None):
    # Note: if sid is None, loads all sids it can fine. Else should be an array of sids to prioritize
    # Locate all valid files
    search_pattern = f'_{task}_{trial_type}'
    if to_detrend == False:
        files = [filename for filename in os.listdir(in_dir) if (search_pattern in filename) and ('detrended' not in filename)]
    elif to_detrend:
        files = [filename for filename in os.listdir(in_dir) if (f'{search_pattern}_detrended' in filename)]

    if (len(files) == 0):
        print(f'Search Pattern: {search_pattern}')
        assert(len(files) > 0)
    # Load in each of the erps per subject into two unique lists per-condition
    # Note: we will keep track of which trial is contributed by which subject below
    erps = []
    sids = []
    for file in files:
        _sid = file[0:5]
        if (sid is None)  or (_sid in sid):
            sids.append(_sid)
            with open(f'{in_dir}{file}', 'rb') as erp: 
                erps.append(pickle.load(erp))

    # Store how many trials of each condition we have per subject
    num_trials = {}
    for i, sid in enumerate(sids):
        num_trials[sid] = erps[i]['bin_data'].shape[0]

    # Create a map that allows us to check which trial belonged to which subject
    # since we will be working with the appended data from here on
    indices = {}
    adder = 0
    for sid in sids:
        indices[sid] = np.arange(adder, num_trials[sid]+adder)
        adder += num_trials[sid]

    return erps, sids, indices

def load_erps_by_subject(in_dir, task, trial_type, to_detrend=False):
    # Locate all valid files
    search_pattern = f'_{task}_{trial_type}'
    if not to_detrend:
        files = [f for f in os.listdir(in_dir) 
                if search_pattern in f and 'detrended' not in f]
    else:
        files = [f for f in os.listdir(in_dir) 
                if f'{search_pattern}_detrended' in f]
    
    assert len(files) > 0, f"No files found for {task}/{trial_type}"
    
    # Dict to hold ERP data by subject
    erp_by_sid = {}
    
    for file in files:
        sid = file[:5]  # Extract SID from filename
        filepath = f'{in_dir}{file}'
        
        with open(filepath, 'rb') as f:
            erp_data = pickle.load(f)
        
        erp_by_sid[sid] = erp_data
    
    sids = sorted(erp_by_sid.keys())

    return erp_by_sid

class Epochs:
    def __init__(self, sid, task, times, bin1_cy, bin2_cy, bin1_bv, bin2_bv, fs, bin1_events, bin2_events, channels, task_variables, bin1_onset_times, bin2_onset_times, detrended):
        self.sid = sid
        self.task = task
        self.times = times
        self.fs = fs
        self.task_variables = task_variables
        self.channels = channels
        self.detrended = detrended
        self.dims = '(n_trials × n_times × n_channels)' # just so I can always remember easily with a quick print
        
        # EEG Data
        self.bin1_cy = bin1_cy
        self.bin2_cy = bin2_cy
        self.bin1_bv = bin1_bv
        self.bin2_bv = bin2_bv

        assert(bin1_cy.shape == bin1_bv.shape)
        assert(bin2_cy.shape == bin2_bv.shape)
        assert(bin1_cy.shape[1] == bin2_bv.shape[1])
        assert(bin1_bv.shape[-1] == bin2_cy.shape[-1])
        
        self.n_bin1_trials, self.n_times, self.n_channels = bin1_cy.shape
        self.n_bin2_trials, _, _ = bin2_cy.shape

        # Event data
        self.bin1_events = bin1_events
        self.bin2_events = bin2_events
        self.bin1_onset_times = bin1_onset_times
        self.bin2_onset_times = bin2_onset_times
        
        # Process task variables
        self._assign_task_variables()

        # Set the df values to None until initialized later
        self.bin1_df = None
        self.bin2_df = None


    #TODO: Clean some of these up, there are some redundancies for sure
    def _assign_task_variables(self):
        self.bl_s = self.task_variables['bl_s']
        self.bl_e = self.task_variables['bl_e']
        self.epoch_s = self.task_variables['epoch_s']
        self.epoch_e = self.task_variables['epoch_e']
        self.win_s = self.task_variables['win_s']
        self.win_e = self.task_variables['win_e']
        self.bin1 = self.task_variables['bin1']
        self.bin2 = self.task_variables['bin2']
        self.bin1_file_suffix = self.task_variables['bin1_file_suffix']
        self.bin_2_file_suffix = self.task_variables['bin2_file_suffix']
        self.bin1_label = self.task_variables['bin1_label']
        self.bin2_label = self.task_variables['bin2_label']
        self.y_min = self.task_variables['y_min']
        self.y_max = self.task_variables['y_max']
        self.text_label_x = self.task_variables['text_label_x']
        self.text_label_y = self.task_variables['text_label_y']

        assert(self.win_s >= self.epoch_s)
        assert(self.win_e <= self.epoch_e)
        assert(self.win_s < self.win_e)
    
    def keys(self):
        v = vars(self)
        print(f'ERP Object members: {v.keys()}')

    def quick_plot_trial(self, trial_ix, channel_name):
        ch_ix = self.channels[channel_name]

        _, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4), sharex=False)
        ax1.plot(self.times, self.bin1_cy[trial_ix, :, ch_ix], label=f'{self.bin1_label}')
        ax1.plot(self.times, self.bin2_cy[trial_ix, :, ch_ix], label=f'{self.bin2_label}')
        ax1.set_title('Cyton')
        ax2.plot(self.times, self.bin1_bv[trial_ix, :, ch_ix], label=f'{self.bin1_label}')
        ax2.plot(self.times, self.bin2_bv[trial_ix, :, ch_ix], label=f'{self.bin2_label}')
        ax2.set_title('BrainAmp')
        plt.suptitle(f'SID: {self.sid}, {self.task} at {channel_name}. Trial #{trial_ix}. Detrended: {self.detrended}')
        plt.legend()
        plt.ylabel('Amplitude (µV)')
        plt.xlabel('Times (ms)')
        plt.tight_layout()
    
    def quick_plot_avg(self, channel_name):
        ch_ix = self.channels[channel_name]

        _, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4), sharex=False)
        ax1.plot(self.times, np.mean(self.bin1_cy[:, :, ch_ix], axis=0), label=f'{self.bin1_label}')
        ax1.plot(self.times, np.mean(self.bin2_cy[:, :, ch_ix], axis=0), label=f'{self.bin2_label}')
        ax1.set_title('Cyton')
        ax2.plot(self.times, np.mean(self.bin1_bv[:, :, ch_ix], axis=0), label=f'{self.bin1_label}')
        ax2.plot(self.times, np.mean(self.bin2_bv[:, :, ch_ix], axis=0), label=f'{self.bin2_label}')
        ax2.set_title('BrainAmp')
        plt.suptitle(f'SID: {self.sid}, {self.task} at {channel_name}. Subject Average. Detrended: {self.detrended}')
        plt.legend()
        plt.ylabel('Amplitude (µV)')
        plt.xlabel('Times (ms)')
        plt.tight_layout()

    
    def subepoch_channel(self, epoch_s, epoch_e, channel_name):
        assert(epoch_s < epoch_e)
        assert(epoch_s >= self.times[0])
        assert(epoch_e <= self.times[-1])
        assert(channel_name in list(self.channels.keys()))

        _channel_ix = self.channels[channel_name]
        _time_ixs = np.where((self.times >= epoch_s) & (self.times < epoch_e))[0]
        
        _bin1_bv = self.bin1_bv[:, _time_ixs, _channel_ix]
        _bin2_bv = self.bin2_bv[:, _time_ixs, _channel_ix]
        _bin1_cy = self.bin1_cy[:, _time_ixs, _channel_ix]
        _bin2_cy = self.bin2_cy[:, _time_ixs, _channel_ix]

        return {'bin1_bv': _bin1_bv, 'bin2_bv': _bin2_bv, 'bin1_cy': _bin1_cy, 'bin2_cy': _bin2_cy}

    def windowed_means_channel(self, _epoch_s, _epoch_e, channel_name, return_std=True):
        # Returns windowed means of timepoints (n_obs, 1)
        subepoch_dict = self.subepoch_channel(_epoch_s, _epoch_e, channel_name)
        
        _bin1_bv = np.mean(subepoch_dict['bin1_bv'], axis=1)
        _bin2_bv = np.mean(subepoch_dict['bin2_bv'], axis=1)
        _bin1_cy = np.mean(subepoch_dict['bin1_cy'], axis=1)
        _bin2_cy = np.mean(subepoch_dict['bin2_cy'], axis=1)

        wm_dict = {'bin1_bv': _bin1_bv, 'bin2_bv': _bin2_bv, 'bin1_cy': _bin1_cy, 'bin2_cy': _bin2_cy}

        if return_std:
            std_bin1_bv = np.std(subepoch_dict['bin1_bv'], axis=1, ddof=1)
            std_bin2_bv = np.std(subepoch_dict['bin2_bv'], axis=1, ddof=1)
            std_bin1_cy = np.std(subepoch_dict['bin1_cy'], axis=1, ddof=1)
            std_bin2_cy = np.std(subepoch_dict['bin2_cy'], axis=1, ddof=1)

            std_dict = {'bin1_bv': std_bin1_bv, 'bin2_bv': std_bin2_bv, 'bin1_cy': std_bin1_cy, 'bin2_cy': std_bin2_cy}
            
            return wm_dict, std_dict
        
        return wm_dict
        
    def initialize_dfs(self):
        # Make sure they have not been initialized before
        assert((self.bin1_df is None) and (self.bin2_df is None))
        
        bin1_dfs = []
        bin2_dfs = []
        
        for ch in list(self.channels.keys()):
            # Get windowed means
            wm_dict, std_dict = self.windowed_means_channel(self.win_s, self.win_e, ch)
            ch_ix = self.channels[ch]

            # Also compute MAAPE and MAE within trial
            bin1_maapes = []
            bin1_maes = []
            for trial_ix in range(self.bin1_bv.shape[0]):
                trial_bv = self.bin1_bv[trial_ix, :, ch_ix]
                trial_cy = self.bin1_cy[trial_ix, :, ch_ix]
                bin1_maapes.append(maape(trial_bv, trial_cy))
                bin1_maes.append(mae(trial_bv, trial_cy))

            bin2_maapes = []
            bin2_maes = []
            for trial_ix in range(self.bin2_bv.shape[0]):
                trial_bv = self.bin2_bv[trial_ix, :, ch_ix]
                trial_cy = self.bin2_cy[trial_ix, :, ch_ix]
                bin2_maapes.append(maape(trial_bv, trial_cy))
                bin2_maes.append(mae(trial_bv, trial_cy))
            
            bin1_data = {
                'wm_bv': wm_dict['bin1_bv'],
                'wm_cy': wm_dict['bin1_cy'],
                'std_bv': std_dict['bin1_bv'],
                'std_cy': std_dict['bin1_cy'],
                'maape': bin1_maapes,
                'mae': bin1_maes,
            }
            
            bin2_data = {
                'wm_bv': wm_dict['bin2_bv'],
                'wm_cy': wm_dict['bin2_cy'],
                'std_bv': std_dict['bin2_bv'],
                'std_cy': std_dict['bin2_cy'],
                'maape': bin2_maapes,
                'mae': bin2_maes,
            }
            
            # Create the DataFrame
            bin1_df = pd.DataFrame(bin1_data)
            bin2_df = pd.DataFrame(bin2_data)

            bin1_n_trials = len(bin1_df)
            bin2_n_trials = len(bin2_df)
            
            bin1_df.insert(loc=0, column='sid', value=self.sid)
            bin1_df.insert(loc=1, column='ch', value=ch)
            bin1_df.insert(loc=1, column='bin', value=1)
            bin1_df.insert(loc=2, column='trial', value=np.arange(bin1_n_trials))
            
            bin2_df.insert(loc=0, column='sid', value=self.sid)
            bin2_df.insert(loc=1, column='ch', value=ch)
            bin2_df.insert(loc=1, column='bin', value=2)
            bin2_df.insert(loc=2, column='trial', value=np.arange(bin2_n_trials))

        
            bin1_dfs.append(bin1_df)
            bin2_dfs.append(bin2_df)
        
        self.bin1_df = pd.concat(bin1_dfs, ignore_index=True)
        self.bin2_df = pd.concat(bin2_dfs, ignore_index=True)

        # Now that we have the base_dfs, let's add the correlation stats
        bin1_corr_df = self.create_corr_df(1)
        bin2_corr_df = self.create_corr_df(2)

        self.bin1_df = pd.merge(self.bin1_df, bin1_corr_df, on=['sid', 'bin', 'trial', 'ch'], how='right')
        self.bin2_df = pd.merge(self.bin2_df, bin2_corr_df, on=['sid', 'bin', 'trial', 'ch'], how='right')

        # And now the CCA stats
        bin1_cca_df = self.create_cca_df(1, n_trials_for_avg=3)
        bin2_cca_df = self.create_cca_df(2, n_trials_for_avg=3)

        self.bin1_df = pd.concat([self.bin1_df, bin1_cca_df], ignore_index=True)
        self.bin2_df = pd.concat([self.bin2_df, bin2_cca_df], ignore_index=True)

        # Add a detrending column
        self.bin1_df.insert(loc=1, column='detrended', value=self.detrended)
        self.bin2_df.insert(loc=1, column='detrended', value=self.detrended)

        # And a task column
        self.bin1_df.insert(loc=1, column='task', value=self.task)
        self.bin2_df.insert(loc=1, column='task', value=self.task)
    
    def create_corr_df(self, bin_ix):
        assert((bin_ix >= 1) and (bin_ix <= 2))
        data_bv = self.bin1_bv
        data_cy = self.bin1_cy
        
        if bin_ix == 2:
            data_bv = self.bin2_bv
            data_cy = self.bin2_cy
        
        assert(data_bv.shape == data_cy.shape)
        n_trials = data_bv.shape[0]
        
        ch_names = list(self.channels.keys())

        bin_corr_dfs = []
        
        for ch_ix, ch in enumerate(ch_names):
            bin_data = {'pearson_r2': [], 'pearson_p': []}
            for trial_ix in range(n_trials):
                r, p = stats.pearsonr(data_bv[trial_ix, :, ch_ix], data_cy[trial_ix, :, ch_ix], alternative='greater')
                bin_data['pearson_r2'].append(r**2)
                bin_data['pearson_p'].append(p)
        
            bin_corr_df = pd.DataFrame(bin_data)
            bin_corr_df.insert(loc=0, column='sid', value=self.sid)
            bin_corr_df.insert(loc=1, column='ch', value=ch)
            bin_corr_df.insert(loc=1, column='bin', value=bin_ix)
            bin_corr_df.insert(loc=2, column='trial', value=np.arange(n_trials))
        
            bin_corr_dfs.append(bin_corr_df)
        
        return pd.concat(bin_corr_dfs, ignore_index=True)

    def create_cca_df(self, bin_ix, n_trials_for_avg=10, n_folds=5):
        assert((bin_ix >= 1) and (bin_ix <= 2))
        data_bv = self.bin1_bv
        data_cy = self.bin1_cy
        
        if bin_ix == 2:
            data_bv = self.bin2_bv
            data_cy = self.bin2_cy
        

        _time_ixs = np.where((self.times >= self.win_s) & (self.times < self.win_e))[0]

        assert(data_bv.shape == data_cy.shape)
        n_trials = data_bv.shape[0]

        within_trial_stats = {'pearson_r2': [], 'pearson_p': [], 'wm_cy': [], 'wm_bv': [], 'std_bv': [], 'std_cy': [], 'maape': [], 'mae': []}
        for trial_ix in range(n_trials):
            within_fold_stats = {'pearson_r2': [], 'pearson_p': [], 'wm_cy': [], 'wm_bv': [], 'std_bv': [], 'std_cy': [], 'maape': [], 'mae': []}
            for fold in range(n_folds):
                random_indices = np.array([i for i in range(n_trials) if i != trial_ix])
                assert(not(trial_ix in random_indices))
                np.random.shuffle(random_indices)
                avg_bv = np.mean(data_bv[random_indices[:n_trials_for_avg], :, :], axis=0)
                avg_cy = np.mean(data_cy[random_indices[:n_trials_for_avg], :, :], axis=0)
                
                cca = CCA(n_components=1, max_iter=2000)
                cca = cca.fit(avg_bv, avg_cy)
                
                bv_cc, cy_cc = cca.transform(data_bv[trial_ix, :, :], data_cy[trial_ix, :, :])
                assert(len(cy_cc) == data_cy.shape[1])
                assert(cy_cc.shape == bv_cc.shape)

                bv_cc = bv_cc.flatten()
                cy_cc = cy_cc.flatten()

                r, p = stats.pearsonr(bv_cc, cy_cc, alternative='greater')
                within_fold_stats['wm_cy'].append(np.mean(cy_cc[_time_ixs]))
                within_fold_stats['wm_bv'].append(np.mean(bv_cc[_time_ixs]))
                within_fold_stats['std_cy'].append(np.std(cy_cc[_time_ixs], ddof=1))
                within_fold_stats['std_bv'].append(np.std(bv_cc[_time_ixs], ddof=1))
                within_fold_stats['pearson_r2'].append(r**2)
                within_fold_stats['pearson_p'].append(p)
                within_fold_stats['maape'].append(maape(cy_cc, bv_cc))
                within_fold_stats['mae'].append(mae(cy_cc, bv_cc))

            within_trial_stats['wm_cy'].append(np.mean(within_fold_stats['wm_cy']))
            within_trial_stats['wm_bv'].append(np.mean(within_fold_stats['wm_bv']))
            within_trial_stats['std_cy'].append(np.mean(within_fold_stats['std_cy']))
            within_trial_stats['std_bv'].append(np.mean(within_fold_stats['std_bv']))
            within_trial_stats['pearson_r2'].append(np.mean(within_fold_stats['pearson_r2']))
            within_trial_stats['pearson_p'].append(np.mean(within_fold_stats['pearson_p']))
            within_trial_stats['maape'].append(np.mean(within_fold_stats['maape']))
            within_trial_stats['mae'].append(np.mean(within_fold_stats['mae']))

        bin_cca_df = pd.DataFrame(within_trial_stats)
        bin_cca_df.insert(loc=0, column='sid', value=self.sid)
        bin_cca_df.insert(loc=1, column='ch', value='CCA')
        bin_cca_df.insert(loc=1, column='bin', value=bin_ix)
        bin_cca_df.insert(loc=2, column='trial', value=np.arange(n_trials))

        return bin_cca_df





def load_and_create_epochs(_erp_dir, _task, to_detrend, _task_variables, sid):
    bin1_file_suffix = _task_variables['bin1_file_suffix']
    bin2_file_suffix = _task_variables['bin2_file_suffix']
    
    
    # Single-subject mode
    _in_dir = f'{_erp_dir}{_task}/'
    bin1_dict, _, _ = load_erps(_in_dir, _task, bin1_file_suffix, to_detrend, sid=sid)
    bin2_dict, _, _ = load_erps(_in_dir, _task, bin2_file_suffix, to_detrend, sid=sid)
    
    bin1_dict = bin1_dict[0]
    bin2_dict = bin2_dict[0]
    
    cy_ch_ixs = np.arange(0, 8)
    bv_ch_ixs = np.arange(8, 16)
    
    _times = bin1_dict['bin_times']
    _fs = bin1_dict['fs']

    # Note: Manually setting channel names since they're fixed. 
    _channel_names = ['Fp1', 'Fz', 'FCz', 'Cz', 'CPz', 'Pz', 'O1', 'TP10']
    _channels = {ch_name: i for i, ch_name in enumerate(_channel_names)}
    
    _bin1_cy = bin1_dict['bin_data'][:, :, cy_ch_ixs]
    _bin1_bv = bin1_dict['bin_data'][:, :, bv_ch_ixs]
    _bin2_cy = bin2_dict['bin_data'][:, :, cy_ch_ixs]
    _bin2_bv = bin2_dict['bin_data'][:, :, bv_ch_ixs]
    
    _bin1_events = bin1_dict['events']
    _bin2_events = bin2_dict['events']
    _bin1_onset_times = bin1_dict['onset_times']
    _bin2_onset_times = bin2_dict['onset_times']

    return Epochs(sid, _task, _times, _bin1_cy, _bin2_cy, _bin1_bv, _bin2_bv, _fs, _bin1_events, _bin2_events, _channels, _task_variables, _bin1_onset_times, _bin2_onset_times, to_detrend)

def find_first_crossing(times, waveform, threshold, is_positive=True):
    # Expect 1D data
    if is_positive:
        cross = np.where(waveform >= threshold)[0]
    else:
        cross = np.where(waveform <= threshold)[0]
    
    if len(cross) == 0:
        return times[-1]  # end of window
    
    first_cross = cross[0]
    if first_cross == 0:
        return times[0]
    
    # Interpolate
    t1, y1 = times[first_cross-1], waveform[first_cross-1]
    t2, y2 = times[first_cross], waveform[first_cross]
    frac = (threshold - y1) / (y2 - y1)
    return t1 + frac * (t2 - t1)

def fractional_area_latency(times, waveform, frac=0.5, boundary=0.0, is_positive=True):
    # Expect 1D data
    win_mask = slice(0, len(times))
    
    if is_positive:
        area = np.trapz(np.maximum(waveform - boundary, 0), times)
        cum_area = np.cumsum(np.maximum(waveform - boundary, 0) * np.diff(np.concatenate([[0], np.diff(times)])))
    else:
        area = np.trapz(np.minimum(waveform - boundary, 0), times)
        cum_area = np.cumsum(np.minimum(waveform - boundary, 0) * np.diff(np.concatenate([[0], np.diff(times)])))
    
    target_area = frac * np.abs(area)
    cross_idx = np.where(np.abs(cum_area) >= target_area)[0][0]
    
    return find_first_crossing(times[:cross_idx+1], waveform[:cross_idx+1], waveform[cross_idx], is_positive)

def get_component_latency(times, data, window_start, window_end, criterion=0.5, boundary=0.0, is_positive=True):
    # Expects 1D data (averaged over trials)
    win_mask = (times >= window_start) & (times <= window_end)
    win_times = times[win_mask]
    latency = fractional_area_latency(win_times, data, criterion, boundary, is_positive)
    
    return latency

def align_epochs_to_photosensor(ERP, offset_drop_threshold=10, photo_ch_ix=17, verbose=False):
    # One forgets the nuisances of data alignment only ever briefly.
    
    # Find the onset_ix (perfect alignment would be 0)
    n_trials, n_times, n_chs = ERP['bin_data'].shape
    _times = ERP['bin_times']
    fs = ERP['fs']
    dt_ms = np.round(1000. / fs).astype(int)

    trial_data = []
    bin_times_data = []
    bin_times_mins = []
    bin_times_maxs = []
    n_dropped_trials = 0
    
    for trial_ix in range(n_trials):
        times = copy.deepcopy(_times)
        photo = ERP['bin_data'][trial_ix, :, photo_ch_ix]
        
        if len(np.where(photo==1)[0]) == 0:
            # Drop trial if photosensor onset is not found
            n_dropped_trials += 1
            if verbose:
                print(f'      Trial {trial_ix} dropped due to no photosensor onset detected.')
            continue
        
        onset_ix = np.where(photo==1)[0][0] # get first 1 as onset
        onset_time = times[onset_ix]
        data = copy.deepcopy(ERP['bin_data'][trial_ix, :, :])
        
        if onset_time == 0:
            trial_data.append(data)
            bin_times_data.append(times)
            bin_times_mins.append(times[0])
            bin_times_maxs.append(times[-1])
            continue
        
        # Note that this requires some fudge time that will be corrected 
        # after all trials have been processed.
        # If a second alignment between recordings is to be conducted after,
        # make sure the fudge time is sufficiently large.
        onset_time_sample_offset = np.round(onset_time / dt_ms).astype(int)

        if abs(onset_time_sample_offset) >= offset_drop_threshold:
            if verbose:
                print(f'        Trial {trial_ix} dropped due to onset time exceeding threshold ({onset_time_sample_offset})')
            continue
        
        if onset_time_sample_offset > 0:
            # Remove time from the front, and data from the back
            data = data[onset_time_sample_offset:, :]
            times = times[0:-onset_time_sample_offset:]
        elif onset_time_sample_offset < 0:
            # Remove data from the front, and time from the back
            onset_time_sample_offset = abs(onset_time_sample_offset) # sneaky sneaky
            data = data[0:-onset_time_sample_offset, :]
            times = times[onset_time_sample_offset:]

        # Re-compute to guarantee the alignment worked properly
        photo = data[:, photo_ch_ix]
        onset_ix = np.where(photo==1)[0][0] # get first 1 as onset
        onset_time = times[onset_ix]

        if times[onset_ix] != 0:
            print(f'Onset time is {times[onset_ix]} (not zero)')
            assert(False)

        trial_data.append(data)
        bin_times_data.append(times)
        bin_times_mins.append(times[0])
        bin_times_maxs.append(times[-1])

    # Let's compute our temporal bounds
    time_s = None
    time_e = None
    bin_times_mins = np.array(bin_times_mins)
    bin_times_maxs = np.array(bin_times_maxs)
    
    if np.all(bin_times_mins < 0):
        time_s = max(bin_times_mins)
    elif np.all(bin_times_mins > 0):
        time_s = min(bin_times_mins)
    else:
        assert(False)

    if np.all(bin_times_maxs < 0):
        time_e = max(bin_times_maxs)
    elif np.all(bin_times_maxs > 0):
        time_e = min(bin_times_maxs)
    else:
        assert(False)
    
    assert((time_s is not None) and (time_e is not None))
    if verbose:
        print(f'        Final temporal bounds: {time_s}:{time_e}')

    # Now let's trim each trial
    final_times = [] # we'll save and check as a final safety
    final_trials = []
    for times, data in zip(bin_times_data, trial_data):
        epoch_s_ix = np.where(times == time_s)[0][0]
        epoch_e_ix = np.where(times == time_e)[0][0]
        final_times.append(times[epoch_s_ix:epoch_e_ix])
        final_trials.append(data[epoch_s_ix:epoch_e_ix, :])

    final_times = np.array(final_times)
    final_trials = np.concatenate([final_trials])

    # Final checks before returning
    assert(np.all(final_times[:, 0] == final_times[0, 0]))
    assert(np.all(final_times[:, -1] == final_times[0, -1]))

    _ERP = copy.deepcopy(ERP)
    _ERP['bin_data'] = final_trials
    _ERP['bin_times'] = final_times[0, :]
     
    return _ERP

def get_lag(x, y):
    assert(len(x.shape) == 1)
    assert(len(y.shape) == 1)

    correlation = signal.correlate(x, y, mode='full')
    lags = signal.correlation_lags(x.size, y.size, mode='full')
    lag = lags[np.argmax(correlation)]

    return lag

def align_amplifiers(ERP, check_photo, lag_skip_threshold=10, photo_ch_ix=17, verbose=False):
    # Has hard-coded BV/CY indices because this isn't really a problem that would need to be recycled elsewhere
    all_trial_times = []
    all_trial_bvs = []
    all_trial_cys = []
    time_mins = []
    time_maxs = []

    n_trials, _, _ = ERP['bin_data'].shape
    
    for trial_ix in range(n_trials):
        times = copy.deepcopy(ERP['bin_times'])
        cy_all = ERP['bin_data'][trial_ix, :, 0:8]
        bv_all = ERP['bin_data'][trial_ix, :, 8:]
        cy = np.mean(cy_all, axis=-1)
        bv = np.mean(bv_all, axis=-1)
        
        photo = ERP['bin_data'][trial_ix, :, photo_ch_ix]
        if check_photo:
            if len(np.where(photo==1)[0]) == 0:
                print("Can't find photo? Plotting.")
                print(np.where(photo==1)[0])
                plt.plot(times, photo)
                assert(False)
            onset_ix = np.where(photo==1)[0][0]
            onset_time = times[onset_ix]
            assert(onset_time == 0)

        # Compute lag across each channel and use the mode lag to correct
        lags = []
        for ch_ix in range(8):
            _cy = cy_all[:, ch_ix]
            _bv = bv_all[:, ch_ix]
            lag = get_lag(_bv, _cy)
            lags.append(lag)
        lag, _ = stats.mode(lags)

        # Compare this lag to the lag computed by the mean
        mean_lag = get_lag(bv, cy)

        # I'm just going to use the mean lag
        lag = mean_lag

        # If they do not agree, let's find out what's going on
        if False:
            if lag != mean_lag:
                print(f'Anomalous lags at trial {trial_ix}')
                for ch_ix in range(8):
                    _cy = cy_all[:, ch_ix]
                    _bv = bv_all[:, ch_ix]
                    ch_lag = get_lag(_bv, _cy)
                    print(f'ch_ix: {ch_ix} lag is: {ch_lag}. Mean lag is: {mean_lag}')
                assert(False)
        
        if abs(lag) >= lag_skip_threshold:
            if verbose:
                print(f'        Trial {trial_ix} dropped due to lag exceeding threshold (lag was {lag}).')
            continue
        
        if lag > 0:
            times = times[lag:]
            bv = bv[lag:]
            bv_all = bv_all[lag:]
            photo = photo[lag:]
            cy = cy[0:-lag]
            cy_all = cy_all[0:-lag]
        elif lag < 0:
            lag = abs(lag) # sneaky
            times = times[0:-lag]
            bv = bv[0:-lag]
            bv_all = bv_all[0:-lag]
            photo = photo[0:-lag]
            cy = cy[lag:]
            cy_all = cy_all[lag:]
    
        # Confirm cross correlation and onset times are still at 0
        assert(get_lag(bv, cy) == 0)
        if check_photo:
            if len(np.where(photo==1)[0]) == 0:
                print("Can't find photo? Plotting.")
                print(np.where(photo==1)[0])
                plt.plot(times, photo)
                assert(False)
            onset_ix = np.where(photo==1)[0][0]
            onset_time = times[onset_ix]
            assert(onset_time == 0)
    
        all_trial_times.append(times)
        all_trial_bvs.append(bv_all)
        all_trial_cys.append(cy_all)
        time_mins.append(times[0])
        time_maxs.append(times[-1])
    
    # Let's compute our temporal bounds
    time_s = None
    time_e = None
    time_mins = np.array(time_mins)
    time_maxs = np.array(time_maxs)
    
    if np.all(time_mins < 0):
        time_s = max(time_mins)
    elif np.all(time_mins > 0):
        time_s = min(time_mins)
    else:
        assert(False)
    
    if np.all(time_maxs < 0):
        time_e = max(time_maxs)
    elif np.all(time_maxs > 0):
        time_e = min(time_maxs)
    else:
        assert(False)
    
    assert((time_s is not None) and (time_e is not None))
    if verbose:
        print(f'        Final temporal bounds: {time_s}:{time_e}')
    
    # Similarly to photo_align, we need to align and trim in a final pass
    final_times = []
    final_trials = []
    
    for times, bv, cy in zip(all_trial_times, all_trial_bvs, all_trial_cys):
        assert((time_s in times) and (time_e in times))
        epoch_s_ix = np.where(times == time_s)[0][0]
        epoch_e_ix = np.where(times == time_e)[0][0]
        final_times.append(times[epoch_s_ix:epoch_e_ix])
        _cy = cy[epoch_s_ix:epoch_e_ix, :]
        _bv = bv[epoch_s_ix:epoch_e_ix, :]
        final_trials.append(np.hstack([_cy, _bv]))
    
    final_times = np.array(final_times)
    final_trials = np.array(final_trials)

    # Let's once again confirm we're still aligned
    # We'll do this with every individual channel to make sure on average
    # more than 50% of our trials are considered perfectly aligned.
    # NOTE: skipping because this seems like a tricky rabbit hole
    if False:
        for trial_ix in range(n_trials):
            lags = []
            for ch_ix in range(8):
                cy = final_trials[trial_ix, :, ch_ix]
                bv = final_trials[trial_ix, :, ch_ix]
                lag = get_lag(bv, cy)
                lags.append(lag)
            
            if np.mean(lags) >= 0.5:
                print(f'Average channel lag is: {np.mean(lags)} Trial{trial_ix}.')
                assert(False)
    
    assert(np.all(final_times[:, 0] == final_times[0, 0]))
    assert(np.all(final_times[:, -1] == final_times[0, -1]))
    
    _ERP = copy.deepcopy(ERP)
    _ERP['bin_data'] = final_trials
    _ERP['bin_times'] = final_times[0, :]
     
    return _ERP

