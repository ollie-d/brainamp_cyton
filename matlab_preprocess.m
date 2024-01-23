EEG = pop_loadbv('C:\Users\H8801\bioamp_cyton\data\', '008_red_01Dec_ern.vhdr');
EEG.data = double(EEG.data); % not exactly sure why this isn't double already
EEG = pop_resample(EEG, 250);
EEG = pop_select( EEG, 'channel',{'1','2','3','4','5','6','7','8','41'}); % red chans
writematrix(EEG.data, 'test_reref_9chan.csv'); % pick better name ofc