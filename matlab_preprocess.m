eeglab;
all_files = dir('C:/Users/H8801/bioamp_cyton/data/raw_bv');
out_dir = 'C:/Users/H8801/bioamp_cyton/data/processed/phase0/matlab/';

% Iterate through all files and do stuff on all of the vhdrs
for i = 1:length(all_files)
    % Skip non-vhdrs
    file_name = all_files(i).name;
    if ~contains(file_name, '.vhdr'); continue; end

    EEG = pop_loadbv('C:/Users/H8801/bioamp_cyton/data/raw_bv/', file_name);
    EEG.data = double(EEG.data); % not exactly sure why this isn't double already
    EEG = pop_resample(EEG, 250);
    
    % Select all possible non-junk channels
    EEG = pop_chanedit(EEG, 'lookup','C:\\eeglab2022.1\\plugins\\dipfit\\standard_BEM\\elec\\standard_1005.elc','changefield',{1,'labels','Fp1_red'},'changefield',{2,'labels','Fz_red'},'changefield',{3,'labels','Cz_red'},'changefield',{4,'labels','CPz_red'},'changefield',{5,'labels','Pz_red'},'changefield',{6,'labels','O1_red'},'changefield',{7,'labels','O2_red'},'changefield',{8,'labels','T6_red'},'changefield',{9,'labels','T5_blue'},'changefield',{10,'labels','Fp1_blue'},'changefield',{11,'labels','Fz_blue'},'changefield',{12,'labels','Cz_blue'},'changefield',{13,'labels','CPz_blue'},'changefield',{14,'labels','Pz_blue'},'changefield',{15,'labels','O1_blue'},'changefield',{16,'labels','O2_blue'},'changefield',{17,'labels','T6_blue'},'changefield',{18,'labels','T5_yellow'},'changefield',{19,'labels','FP1_yellow'},'changefield',{19,'labels','Fp1_yellow'},'changefield',{20,'labels','Fz_yellow'},'changefield',{21,'labels','Cz_yellow'},'changefield',{22,'labels','CPz_yellow'},'changefield',{23,'labels','Pz_yellow'},'changefield',{24,'labels','O1_yellow'},'changefield',{25,'labels','O2_yellow'},'changefield',{26,'labels','T6_yellow'},'changefield',{41,'labels','Photo_red'},'changefield',{42,'labels','Photo_blue'},'changefield',{43,'labels','Photo_yellow'},'setref',{'','T5_red'});
    EEG = pop_select(EEG, 'channel',{'Fp1_red','Fz_red','Cz_red','CPz_red','Pz_red','O1_red','O2_red','T6_red','T5_blue','Fp1_blue','Fz_blue','Cz_blue','CPz_blue','Pz_blue','O1_blue','O2_blue','T6_blue','T5_yellow','Fp1_yellow','Fz_yellow','Cz_yellow','CPz_yellow','Pz_yellow','O1_yellow','O2_yellow','T6_yellow','Photo_red','Photo_blue','Photo_yellow'});
    
    % Determine the task
    task = 'UNKNOWN';
    if contains(file_name, 'ern'); task = 'ern';
    elseif contains(file_name, 'p3'); task = 'p3';
    elseif contains(file_name, 'n4'); task = 'n4'; 
    end

    % Perform re-referencing (to T5) and exporting for each subject
    % Note: all of my labels call this T5 but really it was T6 and the
    % channel labeled T6 is T6. I plan on fixing this in the future, but
    % wanted to mention it in case anybody analyzes the data.
    red_end_ix = 1;
    if contains(file_name, '_red')
        % Only keep first 8 channels + photosensor1 ; does not need re-referencing
        red_EEG = pop_select(EEG, 'channel', {'Fp1_red','Fz_red','Cz_red','CPz_red','Pz_red','O1_red','O2_red','T6_red','Photo_red'});
        red_end_ix = strfind(file_name, '_red') + 3;
        out_name = [file_name(1:red_end_ix) '_' task '.csv'];
        writematrix(red_EEG.data, [out_dir out_name])
    end
    
    blue_end_ix = 1;
    if contains(file_name, '_blue')
        % Keep chans + photosensor, re-ref to T5 while ignoring photosensor
        blue_EEG = pop_select(EEG, 'channel',{'T5_blue','Fp1_blue','Fz_blue','Cz_blue','CPz_blue','Pz_blue','O1_blue','O2_blue','T6_blue', 'Photo_blue'});
        blue_EEG = pop_reref(blue_EEG, 1,'exclude',10);
        blue_end_ix = strfind(file_name, '_blue') + 4;
        out_name = [file_name(red_end_ix+2:blue_end_ix) '_' task '.csv'];
        writematrix(blue_EEG.data, [out_dir out_name])
    end
    
    yellow_end_ix = 1;
    if contains(file_name, '_yellow')
        % Keep chans + photosensor, re-ref to T5 while ignoring photosensor
        yellow_EEG = pop_select(EEG, 'channel',{'T5_yellow','Fp1_yellow','Fz_yellow','Cz_yellow','CPz_yellow','Pz_yellow','O1_yellow','O2_yellow','T6_yellow','Photo_yellow'});
        yellow_EEG = pop_reref(yellow_EEG, 1,'exclude',10);
        yellow_end_ix = strfind(file_name, '_yellow') + 6;
        out_name = [file_name(blue_end_ix+2:yellow_end_ix) '_' task '.csv'];
        writematrix(yellow_EEG.data, [out_dir out_name])
    end

    %EEG = pop_select( EEG, 'channel',{'1','2','3','4','5','6','7','8','9','10','11','12','13','14','15','16','17','18','19','20','21','22','23','24','25','26','41','42','43'});
    
    % Write it out with similar name
    %out_name = strrep(file_name, '.vhdr', '.csv');
    %writematrix(EEG.data, [out_dir out_name])
end
     


