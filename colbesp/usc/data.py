import pandas as pd
import numpy as np
import os
from functools import partial
import time
from typing import Dict, Any
from pathlib import Path
from multiprocessing import Pool, cpu_count, Manager
from tqdm import tqdm

from colbesp.constants import USC, opponents_stadium_dict
from colbesp.usc.preprocessing import Game

RAW_DATA_PATH =  Path(USC['data_path'])
PREPROC_PATH =  Path(USC['preproc_path'])

class Aggregator:

    def __init__(self, min_action_duration:int = 1):
        print(os.getcwd(), RAW_DATA_PATH)
        self.game_ids = pd.read_csv(RAW_DATA_PATH /'games_data.csv').dropna()['game_id'].tolist()
        self.output_dir = PREPROC_PATH
        self.games = {} 
        self.data = {}
        self.min_duration = min_action_duration
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
    # Accessible methods
    
    def load_data(self):
        positions_filepath = PREPROC_PATH / "all_games_positions.csv"
        actions_filepath = PREPROC_PATH / "all_games_actions.csv"
        compositions_filepath = PREPROC_PATH / "all_games_compositions.csv"
        cards_filepath = PREPROC_PATH / "all_games_cards.csv"
        
        if os.path.exists(positions_filepath) and os.path.exists(compositions_filepath) and os.path.exists(actions_filepath) and os.path.exists(cards_filepath):
            # Positions
            self.data['positions'] = pd.read_csv(positions_filepath, index_col=0)
            self.data['positions']['frame'] = pd.to_datetime(self.data['positions']['frame'], format='%Y-%m-%d %H:%M:%S.%f')
            # Actions
            self.data['actions'] = pd.read_csv(actions_filepath, index_col=0)
            self.data['actions']['th_start'] = pd.to_datetime(self.data['actions']['th_start'], format='%Y-%m-%d %H:%M:%S.%f')
            self.data['actions']['th_end'] = pd.to_datetime(self.data['actions']['th_end'], format='%Y-%m-%d %H:%M:%S.%f')
            self.data['actions']['actual_start'] = pd.to_datetime(self.data['actions']['actual_start'], format='%Y-%m-%d %H:%M:%S.%f')
            self.data['actions']['actual_end'] = pd.to_datetime(self.data['actions']['actual_end'], format='%Y-%m-%d %H:%M:%S.%f')
            self.data['actions']['th_duration'] = self.data['actions']['th_end'] - self.data['actions']['th_start']
            self.data['actions']['actual_duration'] = self.data['actions']['actual_end'] - self.data['actions']['actual_start']
            # Compositions
            self.data['compositions'] = pd.read_csv(compositions_filepath, index_col=0)
            self.data['compositions'].index = pd.to_datetime(self.data['compositions'].index, format='%Y-%m-%d %H:%M:%S.%f')
            # Cards
            self.data['cards'] = pd.read_csv(cards_filepath, index_col=0)
            self.data['cards']['in'] = pd.to_datetime(self.data['cards']['in'], format='%Y-%m-%d %H:%M:%S.%f')
            self.data['cards']['out'] = pd.to_datetime(self.data['cards']['out'], format='%Y-%m-%d %H:%M:%S.%f')
        else :
            self.process_data()
            
    def process_data(self, n_processes:int = None):
        self._create_game_instances()
        self._concatenate_dataframes(n_processes=n_processes)
        self._save_dataframes()
        
            
    # Hidden methods
    
    def _create_game_instances(self):

        print(f"Loading {len(self.game_ids)} games...")
        for game_id in self.game_ids:
            self.games[game_id] = Game(game_id, min_action_duration= self.min_duration)
        print(f"Loaded {len(self.games)} games successfully")
    
    def _process_game(self, game_id: str) -> Dict:
        try:
            game = Game(game_id, min_action_duration= self.min_duration)
            index = self.game_ids.index(game_id)
            method = getattr(game, 'preprocess')
            result = method()
            
            for df in result.values():
                df['game_id']  = game_id
            result['positions']['action_id'] = result['positions']['action'] + index * 1000
            result['actions'].index = result['actions'].index + index * 1000
            result['cards'].reset_index(inplace=True)   
            
            return {
                'game_id': game_id,
                'data': result,
                'success': True
            }
        except Exception as e:
            print(f"Error processing game {game_id}: {str(e)}")
            return {
                'game_id': game_id,
                'data': None,
                'success': False,
                'error': str(e)
            }
    
    def _parallel_process(self, n_processes: int = None) -> Dict[str, Any]:
        if n_processes is None:
            n_processes = min(cpu_count(), len(self.game_ids))
        
        print(f"Processing {len(self.game_ids)} games using {n_processes} processes.")
        start_time = time.time()
        
        # Create a partial function with fixed arguments
        process_func = partial(self._process_game)
        
        # Use a manager to handle sharing data between processes
        with Manager() as manager:
            # Process games in parallel with progress bar
            results = []
            with Pool(processes=n_processes) as pool:
                # Create an iterator with the pool.imap method (returns results as they complete)
                imap_it = pool.imap(process_func, self.game_ids)
                
                # Wrap the iterator with tqdm for progress tracking
                for result in tqdm(imap_it, total=len(self.game_ids), desc="Processing games"):
                    results.append(result)
        
        # Organize results
        processed_data = {}
        for result in results:
            if result['success']:
                processed_data[result['game_id']] = result['data']
            else:
                print(f"Failed to process game {result['game_id']}: {result.get('error', 'Unknown error')}")
        
        elapsed_time = time.time() - start_time
        print(f"Parallel processing completed in {elapsed_time:.2f} seconds")
        print(f"Successfully processed {len(processed_data)} out of {len(self.game_ids)} games")
        
        return processed_data
    
    def _concatenate_dataframes(self, n_processes:int = None) -> pd.DataFrame:

        processed_data = self._parallel_process(n_processes=n_processes)
        positions_df = [result['positions'] for result in processed_data.values()]
        self.data['positions'] = pd.concat(positions_df)
        actions_df = [result['actions'] for result in processed_data.values()]
        self.data['actions'] = pd.concat(actions_df)
        compositions_df = [result['compositions'] for result in processed_data.values()]
        self.data['compositions'] = pd.concat(compositions_df)
        cards_df = [result['cards'] for result in processed_data.values() if result['cards'].shape[0] > 0]
        self.data['cards'] = pd.concat(cards_df)

    def _save_dataframes(self):
        for k,v in self.data.items():
            v.to_csv(PREPROC_PATH / f"all_games_{k}.csv")
