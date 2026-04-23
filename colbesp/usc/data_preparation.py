import pandas as pd
import numpy as np
import os
from pathlib import Path
from multiprocessing import Pool, Manager, cpu_count
from tqdm import tqdm
import datetime
from colbesp.constants import USC

PREPROC_PATH = Path(USC['preproc_path'])
FREQUENCY = datetime.timedelta(milliseconds=100)
TEAM_FEATURES = ['action_id','act_progression','offense']
PLAYER_FEATURES = ['x','y','v','goal_angle']
CHUNK_SIZE = 32
N_PLAYERS = 15


class SequenceExtractor():
    
    def __init__(self, 
                 seq_len : int, 
                 pred_len : int,
                 step: int = 1,
                 offense_only : bool = False):
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.tot_len = seq_len + pred_len
        self.step = step
        self.frequency = FREQUENCY
        self.seq_duration = seq_len * FREQUENCY
        self.pred_duration = pred_len * FREQUENCY
        self.tot_duration = (seq_len + pred_len) * FREQUENCY
        self.offense_only = offense_only
        self.load_data()
        
    # Accessible methods
        
    def load_data(self):
        print('Loading data ...', end = "\r")
        df = pd.read_csv(PREPROC_PATH / "all_games_positions.csv", index_col=0)
        df['frame'] = pd.to_datetime(df['frame'], format='%Y-%m-%d %H:%M:%S.%f')
        if self.offense_only:
            df = df[df['offense']]
        df = df[df[PLAYER_FEATURES].isna().any(axis = 1) == False]
        self.df = df
        self.frdf = df[['frame','action_id']].drop_duplicates().set_index('frame')
        self.actions = self.frdf['action_id'].unique().tolist()
        print(f"Data successfully loaded with {self.frdf.shape[0]} frames within {len(self.actions)} actions.")
        
    def run_workflow(self, n_processes=None):
        self._find_start_frames()
        self._extract_sequences(n_processes=n_processes)
        self._save_sequences()

    # Hidden methods
    
    def _find_action_start_frames(self, action):
        adf = self.frdf[self.frdf['action_id'] == action].copy()
        if adf.index.max() - adf.index.min() < self.tot_duration :
            return []
        start_frames = []
        date_range = pd.date_range(start = adf.index.min(), 
                                   end = adf.index.max() - self.tot_duration,
                                   freq = f"{self.step*100}ms")
        for fr in date_range:
            if adf[fr:fr + self.tot_duration - self.frequency].shape[0] == self.tot_len :
                start_frames.append({'action_id': action, 'start_frame':fr})
        return start_frames
        
    def _find_start_frames(self):
        sfs = []
        for i, action in enumerate(self.actions):
            print(f"Processing action {i+1} out of {len(self.actions)} ...", end = '\r')
            sfs += self._find_action_start_frames(action)
        self.start_frames = pd.DataFrame(sfs)
        print(f"Processing of {len(self.actions)} actions completed, {self.start_frames.shape[0]} start frames found.")
    
    def _extract_sequence(self, start_frame):
        X_sf = []
        Y_sf = []
        
        frame_mask_X = (self.df['frame'].values >= start_frame) & (self.df['frame'].values < start_frame + self.seq_duration)
        frame_mask_Y = (self.df['frame'].values >= start_frame + self.seq_duration) & (self.df['frame'].values < start_frame + self.tot_duration)
        sfdf_X = self.df.loc[frame_mask_X].copy()
        sfdf_Y = self.df.loc[frame_mask_Y].copy()
        
        X_expected_shape = (self.seq_len,len(TEAM_FEATURES) + N_PLAYERS * len(PLAYER_FEATURES)) 
        Y_expected_shape = (self.pred_len,len(TEAM_FEATURES) + N_PLAYERS * len(PLAYER_FEATURES))
        
        for j in range(1, 16):
            pl_mask_X = sfdf_X['player'] == j
            pl_mask_Y = sfdf_Y['player'] == j
            tmp_feat = TEAM_FEATURES + PLAYER_FEATURES if j == 1 else PLAYER_FEATURES
            X_sf.append(sfdf_X.loc[pl_mask_X, tmp_feat].values)
            Y_sf.append(sfdf_Y.loc[pl_mask_Y, tmp_feat].values)
            
        X_sf = np.concatenate(X_sf, axis = 1)
        Y_sf = np.concatenate(Y_sf, axis = 1)
        if X_sf.shape == X_expected_shape and Y_sf.shape == Y_expected_shape :
            return X_sf, Y_sf, {start_frame:True}
        else :
            return None, None, {start_frame:False}

    def _extract_sequences(self, n_processes:int = None):
        
        n_sfs = self.start_frames.shape[0]
        if n_processes is None:
            n_processes = min(cpu_count(), n_sfs)
            
        self.start_frames.set_index('start_frame', inplace= True)
        
        # Process in parallel with progress bar
        with Pool(processes=n_processes) as pool:
            results = list(tqdm(
                pool.imap(self._extract_sequence, self.start_frames.index ,chunksize=CHUNK_SIZE), 
                total=n_sfs,
                desc="Extracting sequences",
                bar_format="{desc}: {n_fmt}/{total_fmt} {percentage:3.0f}% |{bar}| [{elapsed}<{remaining}]"
            ))

        Xs, Ys, successes = zip(*results)        
        X = np.array([seq for seq in Xs if seq is not None], dtype=np.float32)
        Y = np.array([seq for seq in Ys if seq is not None], dtype=np.float32)

        # Restating targets so X sequences ends at 0.
        eos_target = np.repeat(np.expand_dims(X[:,-1,1], axis = 1), X.shape[1], 1)
        X[:,:,1] = X[:,:,1] - eos_target
        Y[:,:,1] = Y[:,:,1] - eos_target

        success_map = {list(d.keys())[0]: d[list(d.keys())[0]] for d in successes}
        self.start_frames['extracted'] = self.start_frames.index.map(success_map)
        print(f"Successfully retrieved {X.shape[0]} sequences out of {self.start_frames.shape[0]}")
        self.X = X
        self.Y = Y
    
    def _save_sequences(self):
        save_path = PREPROC_PATH / 'sequences' 
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        if not hasattr(self, 'X') or not hasattr(self, 'Y'):
            self._extract_sequences()
        np.save(save_path / f"seq{self.seq_len}_pred{self.pred_len}_X", self.X)
        np.save(save_path / f"seq{self.seq_len}_pred{self.pred_len}_Y", self.Y)
        print(f"Sequences saved in folder {save_path}.")
