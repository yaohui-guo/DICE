"""HDF5 dataset loader for RNA basecalling training."""

import numpy as np
import h5py
from torch.utils.data import Dataset


class RNADataset(Dataset):
    def __init__(self, dataset_dir, read_limit=None, is_validate=False, use_fp32=False):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.read_limit = read_limit
        self.use_fp32 = use_fp32
        
        # Critical optimization: Open HDF5 file once during initialization
        # Keeps the file handle open for reuse in __getitem__
        # swmr=True enables safe read-only access across multiple processes
        self.h5_file = h5py.File(dataset_dir, 'r', swmr=True)
        
        # Determine total number of reads
        self.total_reads = len(self.h5_file['events'])
        if read_limit:
            self.total_reads = min(self.total_reads, read_limit)
        
        # Cache conversion decisions to avoid repeated dtype checks per sample.
        self.events_dtype = self.h5_file['events'].dtype
        self.labels_dtype = self.h5_file['labels'].dtype
        
        # Pre-determine target data types to avoid repeated checks in __getitem__
        self.target_dtype = np.float32 if use_fp32 else np.float16
        self.need_event_cast = self.events_dtype != self.target_dtype
        
        # Check if label conversion to int32 is needed
        self.need_label_cast = self.labels_dtype != np.int32
        self.labels_len_dtype = self.h5_file['labels_len'].dtype
        self.need_len_cast = self.labels_len_dtype != np.int32

    def __getitem__(self, idx):
        # Directly use the pre-opened file handle for data access
        raw_data = self.h5_file['events'][idx]
        seqs = self.h5_file['labels'][idx]
        seqs_len = self.h5_file['labels_len'][idx]

        # Only perform type conversion when necessary to reduce CPU usage
        if self.need_event_cast:
            raw_data = raw_data.astype(self.target_dtype)
        
        if self.need_label_cast:
            seqs = seqs.astype(np.int32)
        
        if self.need_len_cast:
            seqs_len = seqs_len.astype(np.int32)

        return (
            raw_data,
            seqs,
            seqs_len
        )

    def __len__(self):
        return self.total_reads
    
    def close(self):
        # Explicitly close the file handle when no longer needed
        if hasattr(self, 'h5_file') and self.h5_file:
            self.h5_file.close()

    def __del__(self):
        # Ensure file handle is closed during garbage collection
        self.close()
