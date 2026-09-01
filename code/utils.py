import h5py
import numpy as np
from statsmodels import  robust

def reunit(signal,offset,digitisation,range_s):
    """
    Rescale the signal to the pA unit. Signal is calculated by
    tr_sig = (signal+offset)*range_s/digitisation
    The offset, digitisation, range_s can be got from /UniqueGlobalKey/channel_id/ entry of the fast5 file.
    Input Args:
        signal: the array contain the digitalised signal.
        offset: offset information read from fast5 file.
        digitisation: channel used for digitalised the signal.
        range_s: range_s entry from fast5 file.
    """
    signal=(signal+offset)*float(range_s)/float(digitisation)
    return np.asarray(signal,dtype=np.float32)

def covert_bases2num(event_bases, data_type):
    """
    ctc need 0 >> none
    the whole vocab is {"A"：1, "C":2, "G":3, "T":4 ，“m6A”: 5}
    """
    if data_type == 'mod':
        vocab = {"A":5, "C":2,"G":3, "T":4}
        event_bases = [vocab[event_base] for event_base in event_bases]

    elif data_type == 'norm':
        vocab = {"A":1, "C":2,"G":3, "T":4}
        event_bases = [vocab[event_base] for event_base in event_bases]
    return event_bases




def get_events(fast5_path, basecall_group, basecall_subgroup, reverse=False):

    try:
        fast5_data = h5py.File(fast5_path, 'r')
    except IOError:
        raise IOError('Error open fast5 file')

    #     get raw current signal
    try:
        raw_data = list(fast5_data['/Raw/Reads/'].values())[0]
        raw_data = raw_data['Signal'][()]

    except Exception as e:
        raise RuntimeError(
            'Raw data is not stored in Raw/Reads/Read_[read#] so ' +
            'new segments cannot be identified.')

    try:
        global_attrs = fast5_data['/UniqueGlobalKey/channel_id/'].attrs
        offset = float(global_attrs['offset'])
        digitisation = float(global_attrs['digitisation'])
        range = float(global_attrs['range'])
        sampling_rate = global_attrs['sampling_rate'].astype('int_')
        channel_info = [offset, digitisation, range, sampling_rate]
    except:
        raise RuntimeError(
            'Failed to extract channle information.'
        )
    # Read corrected data
    try:

        corr_data = fast5_data['/Analyses/' + basecall_group + '/' + basecall_subgroup + '/Events']
        corr_attrs = dict(list(corr_data.attrs.items()))
        corr_data = corr_data[()]

    except Exception as e:

        raise RuntimeError(('Corrected data not found.'))

    # Reading extra information
    corr_start_rel_to_raw = corr_attrs['read_start_rel_to_raw']  #
    if len(raw_data) > 99999999:
        raise ValueError(fast5_fn + ": max signal length exceed 99999999")
    if any(len(vals) <= 1 for vals in (corr_data, raw_data)):
        raise NotImplementedError(('One or no segments or signal present in read.'))
    event_starts = corr_data['start'] + corr_start_rel_to_raw
    event_lengths = corr_data['length']
    event_bases = corr_data['base']
    event_bases = [base.decode() for base in event_bases]
    """
    len raw >> event_starts ?????
    ???  delete
    question? prof.guo
    """
    raw_data = raw_data[:event_starts[-1]+event_lengths[-1]+corr_start_rel_to_raw]
    fast5_data.close()

    return raw_data, event_bases, event_starts, event_lengths

def extract_info(fast5_file):

    try:
        fast5_data = h5py.File(fast5_file, 'r')
    except IOError:
        raise IOError('Error open fast5 file')

    try:
        global_attrs = fast5_data['/UniqueGlobalKey/channel_id/'].attrs
        offset = float(global_attrs['offset'])
        digitisation = float(global_attrs['digitisation'])
        range = float(global_attrs['range'])
        sampling_rate = global_attrs['sampling_rate'].astype('int_')
        # channel_info = [offset, digitisation, range, sampling_rate]
    except:
        raise RuntimeError(
            'Failed to extract channle information.'
        )

    return offset, digitisation, range, sampling_rate

def normlize_sig(raw_data, scaling="median_mad"):

    if scaling == "min_max":
        full_length_signal_min = min(raw_data)
        full_length_signal_max = max(raw_data)
        norm_data = [(x - full_length_signal_min) / (full_length_signal_max - full_length_signal_min) for x in
                           raw_data]  # min_max scaling
    elif scaling == "zscore":
        full_length_mean = np.mean(raw_data)
        full_length_std = np.std(raw_data)
        norm_data = [(x - full_length_mean) / full_length_std for x in raw_data]  # z-score scaling
    elif scaling == "median_mad":
        full_length_signal_uniq = np.unique(raw_data)
        norm_data = [(x - np.median(full_length_signal_uniq)) / robust.mad(full_length_signal_uniq) for x in
                           raw_data]
    else:
        print("The norm type must be min_max, zscore or median_mad, please use these type")
    return norm_data