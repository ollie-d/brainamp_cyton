% This script will go through all of the epoched ERPCORE data for a given
% task and save it out in 3D. I'll then load it up in Python and filter it
% and process it for my needs.

%% Initialization
clear all;
eeglab;

% Get the parent DIR
file_desired = '_shifted_ds_reref_ucbip_hpfilt_ica_corr_cbip_elist_bins_epoch_interp_ar';
task = 'N400';
PARENT_DIR = ['C:/ERP_CORE_DATA/' task '/'];
OUTPUT_DIR = 'C:/Users/H8801/EEG_data/ERPCORE_Processed_Epochs/';

% --- We want to keep only directories that are numbered (these are our sid
% folders)
items = dir(PARENT_DIR);
numericFolders = {};

% Loop through each item and check if it's a folder and if the name is numerical
for i = 1:length(items)
    if items(i).isdir
        folderName = items(i).name;
        % Skip the '.' and '..' directories
        if ~strcmp(folderName, '.') && ~strcmp(folderName, '..')
            % Use regexp to check if the folder name contains only digits
            if ~isempty(regexp(folderName, '^\d+$', 'once'))
                % If it's a numerical folder, add it to the list
                numericFolders{end+1} = folderName;
            end
        end
    end
end

% Display the list of numerical folders
disp('Folders with numerical names:');
disp(numericFolders);

%% Actual data extraction
for sid = 1:40
    active_dir = [PARENT_DIR numericFolders{sid} '/'];
    
    set_to_open = dir(fullfile(active_dir, ['*' file_desired '*.set']));
    set_to_open = set_to_open.name;
    
    % Open correct EEG set
    EEG = pop_loadset(set_to_open, active_dir);

    % Extract the labels of each epoch
    events_ = {EEG.event.binlabel};
    events = {};
    good_counter = 1;
    % Drop empty ones (probably related to stims)
    for j = 1:size(events_, 2)
        event = events_{j};
        if ~strcmp(event, '""')
            events{good_counter} = event(1:2);
            good_counter = good_counter + 1;
        end
    end
    
    % Save the Epoched data
    epoched_data = EEG.data;
    save([OUTPUT_DIR task '/' num2str(sid) '_cleaned_epoch.mat'], "epoched_data", "events")
end

% After the last subject, export the channels and time points
chans = {EEG.chanlocs.labels};
times = EEG.times;
save([OUTPUT_DIR '___chanlocs.mat'], "chans")
save([OUTPUT_DIR task '_times.mat'], "times")





