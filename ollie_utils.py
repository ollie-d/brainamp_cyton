import copy
import numpy as np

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