import pandas as pd
import numpy as np



def compute_progress_metrics(adf:pd.DataFrame, pos_df:pd.DataFrame):
    """
    Compute the progress of each action in adf based on start and end positions in position_df
    """

    action_col = 'action_id' if 'action_id' in pos_df.columns else 'action'
    prog_df = pos_df[[action_col,'target']].rename(columns = {'target':'x_start'}).merge(pos_df[['target']].rename(columns = {'target':'x_end'}), left_index = True, right_index= True)
    prog_df = prog_df.groupby(action_col).agg({'x_start':'first', 'x_end':'last'})
    prog_df['progress'] = prog_df['x_end'] - prog_df['x_start']
    return adf.merge(prog_df[['progress','x_start']], left_index=True, right_index=True)