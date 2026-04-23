import os
import pandas as pd
import numpy as np
from colbesp.usc.data import Aggregator
from colbesp.usc.data_preparation import SequenceExtractor

num_workers =  max(1, os.cpu_count() // 2)  # Use 50% of available cores
# num_workers = os.cpu_count()

process_df = True
process_np = True
# ths = [16,32,64,128]
ths = [64]

if __name__ == '__main__':
    
    if process_df :
        Aggregator().process_data(n_processes=num_workers)
    
    if process_np :
        for sequence_len, target_len in zip(ths,ths):
            print('='*36 + f"| {sequence_len=}, {target_len=} |" + '='*36)
            SequenceExtractor(seq_len=sequence_len, pred_len=target_len, step = 2, offense_only= True).run_workflow(n_processes=num_workers)