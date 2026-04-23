import pandas as pd 
import numpy as np
import re
from pathlib import Path
import os
import warnings  
import datetime
from scipy.ndimage import gaussian_filter

from colbesp.coordinates import process_field, process_player_xy
from colbesp.constants import USC, opponents_stadium_dict
from colbesp.usc.feature_engineering import feature_engineering_pipeline
from colbesp.usc.scraping import scrap_player_number

#warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)
pd.set_option('future.no_silent_downcasting', True)


DATA_PATH = Path(USC['data_path'])
PREPROC_PATH = Path(USC['preproc_path'])
TEAM_ID = USC['team_poss_id']
PL_MAPPING = USC['players_matching']

MAX_VELOCITY_THRESHOLD = 12
X_TOLERANCE = 10
Y_TOLERANCE = 1
X_MIN, X_MAX = 0, 100
Y_MIN, Y_MAX = 0, 70
GAUSSIAN_SIGMA = 2
GAUSSIAN_RADIUS = 1
N_PLAYERS = 15
CARDS = ['Carton Jaune', 'Carton Rouge']
BALL_HANDLER_ACTIONS = {'Récupération': 'keep',
    'Contact': 'keep',
    'Lanceur (2)': 'give',
    'Lanceur  (2)':'give',
    'Passe': 'give',
    'Duel': 'keep',
    'Points': 'keep',
    'Botteur': 'give',
    'C P F': 'give',
    'Duel Gagné': 'keep',
    'Duel gagné': 'keep',
    'Perte de Balle': 'give',
    'Perte de balle': 'give',
    'Jeu au pied': 'give',
    'Touches gagnée': 'keep',
    'Touche gagnée': 'keep',
    'Franchissement': 'keep',
    'Touche récup': 'keep'}

CUSTOM_REPLACE_DICT = {
    'é':'e',
    'Wael':'Wahel',
    'Eduardo':'Edoardo',
    'Robert':'Rob',
    '-': ' ',
    'Alexande':'Alexandre',
    'CULINAT Nathan' : 'CULINAT Natan',
    "NU'U Ray" : "NUU Raymond"
}

# Utils functions 

def handle_times(gdf):
    gdf['h1_start'] = gdf['h1_start'].astype(str)
    gdf['h2_start'] = gdf['h2_start'].astype(str)
    gdf['h1_start'] = gdf.apply(lambda row: row['date']+ " " + row['h1_start'] if '.' in row['h1_start'] else row['date']+ " " + row['h1_start'] + '.000000',axis = 1)
    gdf['h2_start'] = gdf.apply(lambda row: row['date']+ " " + row['h2_start'] if '.' in row['h2_start'] else row['date']+ " " + row['h2_start'] + '.000000',axis = 1)
    gdf['h1_start'] = pd.to_datetime(gdf['h1_start'], format='%d/%m/%Y %H:%M:%S.%f')
    gdf['h2_start'] = pd.to_datetime(gdf['h2_start'], format='%d/%m/%Y %H:%M:%S.%f')
    gdf['date'] = pd.to_datetime(gdf['date'], dayfirst = True)

    return gdf

def rest_pl_name(pl_name):
    
    if pl_name == "":
        return ""
    
    for k,v in CUSTOM_REPLACE_DICT.items():
        pl_name = pl_name.replace(k,v)
    family_name_limit = 0
    for name_part in pl_name.split(" "):
        if name_part == name_part.upper():
            family_name_limit += 1
        else :
            break
    return " ".join(pl_name.upper().split(" ")[family_name_limit :]) + " " + " ".join(pl_name.split(" ")[:family_name_limit])


# Game class

class Game :
    
    # Initialization functions
    
    def __init__(self, id:str, min_action_duration:int = 1):
        self.id = id
        self.min_duration = datetime.timedelta(milliseconds= min_action_duration * 100)
        self._find_infos()
        
    def _find_infos(self):
        gdf = pd.read_csv(DATA_PATH /'games_data.csv').set_index('game_id')
        gdf = handle_times(gdf)
        self.home = gdf.loc[self.id,'loc'] == 'home'
        self.h1_direction = gdf.loc[self.id,'h1_offense_direction']
        self.opponent = gdf.loc[self.id,'opponent']
        self.url = gdf.loc[self.id,'url']
        self.h1_start = gdf.loc[self.id,'h1_start']
        self.h2_start = gdf.loc[self.id,'h2_start']
        self.h1_offense_direction = gdf.loc[self.id,'h1_offense_direction']
        self.date = gdf.loc[self.id,'date']
        self.stadium_dict = USC['stadium_dict'] if self.home else opponents_stadium_dict[self.opponent]

    # Accessible methods
        
    def fetch_raw_data(self):
        position_cols = ['Timestamp', 'Latitude', 'Longitude']
        players = {}
        for i, file in enumerate(os.listdir(DATA_PATH / self.id / 'positions')):
            filepath = DATA_PATH / self.id / 'positions' / file
            char_start = file.find('for') + 4
            char_end = re.search(r"\d",file[char_start:]).start() + char_start -1 
            pl_name = file[char_start:char_end].replace('ZZ','').upper()
            pl_pos = pd.read_csv(filepath, skiprows=8)[position_cols]
            pl_pos['Timestamp'] = pd.to_datetime(pl_pos['Timestamp'], format='%d/%m/%Y %H:%M:%S.%f')
            pl_pos.set_index('Timestamp', inplace=True)
            pl_pos = pl_pos.resample('100ms').mean()
            players[pl_name] = pl_pos 
            self.frequency = pl_pos.index.diff()[1] # Setting first timedelta as frequency, index 0 is NaT
        self.players = list(players.keys())
        self.raw_data = {'pl_positions':players}
        self._load_events()
        actions_path = DATA_PATH / 'video' / self.id / self._find_possession_filename()
        self.raw_data['actions'] = pd.read_excel(actions_path).reset_index().drop(columns = 'index').dropna(axis = 1, how = 'all')
        
    def fetch_processed_data(self):
        positions = PREPROC_PATH / f"{self.id}.csv"
        if os.path.exists(positions) :
            self.positions_df = pd.read_csv(positions, index_col=0)
            self.players = self.positions_df['player_id'].unique().tolist()      
        else :
            self.preprocess()     
                
    def preprocess(self, save:bool = True):
        if not hasattr(self,'raw_data'):
            self.fetch_raw_data()
        self._convert_latlon_data()
        self._apply_gaussian_filter()
        self._concatenate_players()
        self._process_actions_df()
        self._match_timesteps()
        self._inverse_second_half_xy()
        self._process_ball_handling()
        self._process_changes_df()
        self._create_compositions_df()
        self._delete_frames_with_cards()
        self._feature_engineering()
        self._delete_aberrant_values()
        self._action_summary()
        
        if save :
            self.positions_df.to_csv(PREPROC_PATH / f"{self.id}.csv")
            
        return {'positions' : self.positions_df, 
                'actions' : self.actions_df, 
                'compositions' : self.compositions_df, 
                'cards' : self.cards_df}

    # Hidden methods

    def _load_events(self):
        edf = pd.read_excel(DATA_PATH / 'events' / f"{self.id}.xlsx").rename(columns = {'Mi-temps':'half','Joueur':'player','Action':'action','Chrono':'chrono'})
        edf['player'] = edf['player'].astype(str)
        edf['player'] = edf['player'].apply(rest_pl_name)
        edf = edf[edf['chrono'].isna() == False]
        edf['chrono'] = edf['chrono'].astype(str)
        edf['chrono'] = edf['chrono'].apply(lambda x: x if '.' in x else x + '.000000')
        edf['chrono'] = pd.to_timedelta(edf['chrono'])
        chrono_corr = pd.Series([self.h2_start - datetime.timedelta(minutes = 40) if h == 2 else self.h1_start for h in edf['half']], index = edf.index)
        edf['chrono'] = edf['chrono'] + chrono_corr
        self.raw_data['events'] = edf    

    def _find_possession_filename(self):
        for f in os.listdir(DATA_PATH / 'video' / self.id):
            if f[-9:-5] == 'poss' :
                return f
        
    def _convert_latlon_data(self):  
        _, origin, min_translation, angle = process_field(self.stadium_dict)
        self.data = {}
        for pl, pdf in self.raw_data['pl_positions'].items():
            pl_df = pdf.copy()
            tr_proc = process_player_xy(gps_df = pl_df, 
                                        field_dict=self.stadium_dict, 
                                        origin=origin, 
                                        translation=min_translation, 
                                        angle = angle)
            pl_df['x'] = tr_proc[:,1]
            pl_df['y'] = tr_proc[:,0]
            self.data[pl] = pl_df.drop(columns=['Latitude','Longitude'])    

    def _apply_gaussian_filter(self):
        for pl, pdf in self.data.items():
            # Step 1 : compute velocity norm to exclude aberrant values
            pdf['v'] = np.sqrt(pdf['x'].diff()**2 *10 + pdf['y'].diff()**2 *10)  # Frequency is 10Hz so .diff() function returns velocity in 1/10 m/s
            pdf['valid'] = pdf['v'] < MAX_VELOCITY_THRESHOLD 
            
            # Step 2 : iterate over valid frames sequences to apply Gaussian filter
            start_seq_fr = pdf[pdf['valid']].index[0]
            last_fr = pdf.index[-1]
            pdf['rest_x'] = np.nan
            pdf['rest_y'] = np.nan
            while start_seq_fr < last_fr :
                try : # Case non-valid point can be founf after the sequence start
                    end_seq_fr = pdf[start_seq_fr:][pdf[start_seq_fr:]['valid'] == False].index[0]
                except IndexError : 
                    end_seq_fr = last_fr + self.frequency
                pdf.loc[start_seq_fr: end_seq_fr - self.frequency,'rest_x'] = gaussian_filter(pdf[start_seq_fr: end_seq_fr - self.frequency]['x'], radius = GAUSSIAN_RADIUS, sigma = GAUSSIAN_SIGMA)
                pdf.loc[start_seq_fr: end_seq_fr - self.frequency,'rest_y'] = gaussian_filter(pdf[start_seq_fr: end_seq_fr - self.frequency]['y'], radius = GAUSSIAN_RADIUS, sigma = GAUSSIAN_SIGMA)
                if end_seq_fr >= last_fr : # Case the last point of the sequence is in the valid range
                    break 
                try : # Case there are still valid points after the end of current sequence
                    start_seq_fr = pdf[end_seq_fr:][pdf[end_seq_fr:]['valid']].index[0]
                except IndexError : # Case there are no valid points after the end of current sequence
                    start_seq_fr = last_fr
            
            # Step 3 : Interpolate missing points and keep only desired columns
            pdf['interpolated'] = pdf['rest_x'].isna()
            pdf['rest_x'] = pdf['rest_x'].interpolate()
            pdf['rest_y'] = pdf['rest_y'].interpolate()
            pdf['player'] = pl
            self.data[pl] = pdf[['rest_x', 'rest_y', 'player', 'interpolated']].rename(columns = {'rest_x':'x', 'rest_y':'y'})     
            
    def _concatenate_players(self):
        # Store interpolation_df indicating which position was obtained via interpolation
        self.interpolation_df = pd.concat([pdf['interpolated'].rename(pl) for pl,pdf in self.data.items()], axis = 1)
        self.positions_df = pd.concat([pdf[['player','x','y']] for pdf in self.data.values()]).sort_index()
        del self.data

    def _process_actions_df(self):
        adf = self.raw_data['actions'].copy()
        adf['Début'] = adf['Début'].astype(str)
        adf['Fin'] = adf['Fin'].astype(str)   
        adf['Début'] = adf['Début'].apply(lambda x: x if '.' in x else x + '.000000')
        adf['Fin'] = adf['Fin'].apply(lambda x: x if '.' in x else x + '.000000')
        adf['start'] = pd.to_timedelta(adf['Début'])
        adf['end'] = pd.to_timedelta(adf['Fin'])
        chrono_corr = pd.Series([self.h2_start if h == 2 else self.h1_start for h in adf['Mi-temps']])
        adf['start'] = adf['start'] + chrono_corr
        adf['end'] = adf['end'] + chrono_corr
        adf['duration'] = adf['end'] - adf['start']
        adf = adf[adf['duration'] >= self.min_duration]
        adf['offense'] = adf['Equipe'] == TEAM_ID
        adf.reset_index(inplace=True)
        adf['index'] = adf['index'] +1 # For convenience
        adf.rename(columns = {'Mi-temps':'half', 'Origine':'origin',"Fin d'action":'termination','index':'action'}, inplace=True)
        self.actions_df = adf[['action','half','offense','start','end','duration','origin','termination']].set_index('action')        
    
    def _match_timesteps(self):
        ts = pd.Series(np.nan,self.positions_df.index.drop_duplicates(), name = 'action')
        self.frequency = ts.index.diff().min()
        for action, row in self.actions_df.iterrows():
            ts[row['start']:row['end']] = action
        self.positions_df = self.positions_df.merge(ts, left_index=True,right_index=True)
        self.positions_df = self.positions_df[self.positions_df['action'].isna() == False] 
        self.positions_df = self.positions_df.merge(self.actions_df[['half','offense']], left_on = 'action', right_index = True)           
        self.positions_df['action'] = self.positions_df['action'].astype(int)
    
    def _inverse_second_half_xy(self):
        half_to_reverse = 2 - int(self.h1_direction == 'right')
        self.positions_df['to_reverse'] = [ h == half_to_reverse for h in self.positions_df['half']]
        # Inverting x coordinate for the flagged half and y coordinate for the unflagged half
        self.positions_df['x'] = [X_MAX - x if to_reverse else x for x,to_reverse in zip(self.positions_df['x'], self.positions_df['to_reverse'])]
        self.positions_df['y'] = [y if to_reverse else Y_MAX - y for y,to_reverse in zip(self.positions_df['y'], self.positions_df['to_reverse'])]
        self.positions_df.drop(columns=['to_reverse'], inplace = True)

    def _process_ball_handling(self):
        # Step 1 : process event_df to find ball handling events
        bhdf = self.raw_data['events'].copy().set_index('chrono')
        bhdf.index = bhdf.index.floor('100ms')
        bhdf = bhdf[bhdf['action'].isin(BALL_HANDLER_ACTIONS)]

        # Step 2 : loop over offensive actions to find ball handler 
        ball = {}    
        for a, row in self.actions_df.query("offense").iterrows() :
            # print(f"Action n° {a}")
            a_start, a_end = row['start'], row['end']
            tbdf = self._action_ball_handling(action = a, bhdf = bhdf, a_start = a_start, a_end = a_end)
            if tbdf is not None :
                ball[a] = tbdf
            
        # Step 3 : merge with position df
        bdf = pd.concat([df for df in ball.values()])
        self.positions_df = self.positions_df.merge(bdf, left_index = True, right_index = True, how = 'left')
  
    def _process_changes_df(self): 
        chdf = self.raw_data['events'].copy()           
        chdf = chdf[chdf['Critère 2'] == 'Changement'] \
            .rename(columns = {'Critère 1':'in_out'}) \
            [['chrono','half','player','in_out']].reset_index(drop=True)
        chdf['in_out'] = chdf['in_out'].map({'Sortie':'out','Entrée':'in'})
        self.changes_df = chdf
    
    def _create_compositions_df(self):
        # Step 1 : scrap initial compo
        pl_dict = scrap_player_number(self.url + '/compositions')
        pl_dict = {k:PL_MAPPING[v] for k,v in pl_dict.items() if k <16}   

        # Step 2 : build composition dataframe from initial compo and changes 
        compos = {self.actions_df['start'].iloc[0] : pl_dict} # First index is one for actions (for convenience)
        tmp_dict = pl_dict.copy()
        for i, ts in enumerate(self.changes_df['chrono'].unique()):
            inversed_pl_dict = {v:k for k,v in tmp_dict.items()}
            for chg_nb, pl_out in enumerate(self.changes_df[(self.changes_df['chrono'] == ts) & (self.changes_df['in_out'] == 'out')]['player']):
                pl_in = self.changes_df[(self.changes_df['chrono'] == ts) & (self.changes_df['in_out'] == 'in')].iloc[chg_nb]['player']
                ch_pos = inversed_pl_dict[pl_out]
                tmp_dict[ch_pos] = pl_in
            compos[ts] = tmp_dict.copy()
        
        # Step 3 : store compositions_df          
        self.compositions_df = pd.DataFrame(compos).T        

        # Step 4 : assign compo_id to action based on timestamps
        compo_dict = {k : {vv:vk for vk,vv in v.items()} for k,v in enumerate(compos.values())}
        compo_ids = {}
        for a_id, action_start in zip(self.actions_df.index, self.actions_df['start']):
            c_id = 0
            for change_time in self.changes_df['chrono'].unique():
                if action_start < change_time :
                    break
                else :
                    c_id += 1
            compo_ids[a_id] = c_id    
        # Step 5 : add positions to positions_df and keep only players with positions for any timestamps
        self.positions_df['compo'] = self.positions_df['action'].map(compo_ids)
        self.positions_df['position'] = self.positions_df.apply(lambda row : compo_dict.get(row['compo'],{}).get(row['player'],np.nan), axis = 1)
        self.positions_df.drop(columns = ['compo'], inplace=True)
        self.positions_df.dropna(subset=['position'],inplace=True)
        self.positions_df['position'] = self.positions_df['position'].astype(int)    

    def _delete_frames_with_cards(self):
        # Step 1 : identify cards
        cdf = self.raw_data['events'].copy()
        cdf = cdf[cdf['Critère 3'].isin(CARDS)].reset_index(drop=True)
        cdf = cdf.rename(columns = {'Critère 1':'in_out','Critère 3':'card'}) \
            [['chrono','half','player','card','in_out']]
        # Step 2 : process cards if any
        if not cdf.shape[0] == 0:
            cdf['in_out'] = cdf['in_out'].map({'Sortie':'out','Entrée':'in'})
            
            # Step 3 : identify sequences with numerical inferiority
            last_frame = self.positions_df.index[-1]
            cdf = cdf[cdf['in_out']=='out'].set_index(['player','card'])[['chrono']].rename(columns = {'chrono':'out'}) \
                .merge(cdf[cdf['in_out']=='in'].set_index(['player','card'])[['chrono']].rename(columns = {'chrono':'in'}), 
                    right_index = True, left_index = True, how = 'left')
            cdf['in'] = cdf['in'].fillna(last_frame).infer_objects(copy=False)
            
            # Step 4 : remove sequences with numerical inferiority
            for inferiority_start, inferiority_end in zip(cdf['out'], cdf['in']):
                self.positions_df = pd.concat([self.positions_df[:inferiority_start], 
                                               self.positions_df[inferiority_end:]])
        
        # Step 5 : store cards_df          
        self.cards_df = cdf.copy()
        
    def _feature_engineering(self):
        self.positions_df = self.positions_df.reset_index() \
            .rename(columns = {"Timestamp":"frame","player":"player_id","position":'player'})   
        self.positions_df = feature_engineering_pipeline(self.positions_df) 
 
    def _delete_aberrant_values(self):
        tmp_df = self.positions_df.copy()
        tmp_df['w_out_x'] = [x < X_MIN -X_TOLERANCE or x > X_MAX + X_TOLERANCE for x in tmp_df['x']]
        tmp_df['w_out_y'] = [y < Y_MIN -Y_TOLERANCE or y > Y_MAX + Y_TOLERANCE for y in tmp_df['y']]
        tmp_df['w_out_v'] = [v > MAX_VELOCITY_THRESHOLD for v in tmp_df['v']]
        tmp_df['w_out'] = [x or y or v  for x,y,v in zip(tmp_df['w_out_x'], tmp_df['w_out_y'], tmp_df['w_out_v'])]
        frdf = tmp_df[['action','frame','w_out']].groupby('frame').agg({'action':'count','w_out':'sum'})
        frdf['issue'] = [n != N_PLAYERS or w != 0 for n,w in zip(frdf['action'],frdf['w_out'])]
        
        self.positions_df = self.positions_df.merge(frdf['issue'], left_on = 'frame', right_index = True)
        self.positions_df = self.positions_df[self.positions_df['issue']==False]
        self.positions_df.drop(columns = 'issue', inplace=True)

    def _action_summary(self):
        adf = self.positions_df[['action','frame','target']].rename(columns = {'target':'x_start', 'frame':'actual_start'}) \
            .merge(self.positions_df[['frame','target']].rename(columns = {'target':'x_end','frame':'actual_end'}), 
                   left_index = True, right_index= True)
        adf = adf.groupby('action').agg({'x_start':'first', 'x_end':'last','actual_start':'first','actual_end':'last'})
        adf['progress'] = adf['x_end'] - adf['x_start']
        adf['actual_duration'] = adf['actual_end'] - adf['actual_start']
        self.actions_df.rename(columns = {'start':'th_start', 'end':'th_end', 'duration' : 'th_duration'}, inplace = True)
        self.actions_df = self.actions_df.merge(adf[['progress','x_start','actual_start','actual_end','actual_duration']], left_index=True, right_index=True, how = 'left')        

    # Utils 

    def _action_ball_handling(self, action:int, bhdf:pd.DataFrame, a_start, a_end):
        # Adding a tolerance as sometimes the event starting a possession is recorded before the possession start is recorded
        tolerance = 30 * self.frequency
        abhdf = bhdf[(bhdf['Equipe'] == TEAM_ID) & (bhdf['player'].isna() == False) & (bhdf['player'].isin(['NAN ','NAN','nan']) == False)] \
            .loc[a_start - tolerance : a_end].copy()
        fr_count = self.positions_df.reset_index().groupby('Timestamp').count()[['player']]
        fr_count = fr_count[fr_count['player']>= N_PLAYERS]
        last_frame = min(a_end, fr_count.index.max())
        if abhdf.shape[0] > 0 :
            ts = pd.DataFrame(np.nan, 
                            index = pd.date_range(start = a_start - tolerance, end = a_end + self.frequency, freq = self.frequency, name='Timestamp').floor('100ms'), 
                            columns= ['ball_handler']).astype('object').sort_index()
            for i, (t, row) in enumerate(abhdf.iterrows()):
                ts.loc[t] = row['player']  
                if t == abhdf.index.max():
                    ts[t:] = row['player']
                    if t == abhdf.index.min():
                        ts[:t] = row['player']
                else:
                    if t == abhdf.index.min():
                        ts[:t] = row['player']
                    next_t = abhdf.iloc[i+1].name
                    next_pl = abhdf.loc[next_t,'player'] if len(abhdf.loc[next_t].shape) == 1 else abhdf.loc[next_t,'player'].iloc[0]
                    if BALL_HANDLER_ACTIONS[row['action']] == 'keep' :
                        ts[t + self.frequency : next_t - self.frequency] = row['player']
                    else :
                        ts[t + self.frequency : next_t - self.frequency] = next_pl
            
            
            pl_pos = self.positions_df.loc[a_start:last_frame].reset_index().set_index(['Timestamp','player'])
            # Removing tolerance 
            ts = ts.sort_index()[a_start:a_end]
            ts['ball_x'] = np.nan
            ts['ball_y'] = np.nan
            first_error = True
            for tsp, pl in zip(ts.index, ts['ball_handler']):
                try :
                    ts.loc[tsp,'ball_x'] = pl_pos.loc[(tsp,pl),'x']
                    ts.loc[tsp,'ball_y'] = pl_pos.loc[(tsp,pl),'y']
                except Exception as e :
                    if first_error :
                        print(f"Could not process action {action} of game {self.id} | action_start = {a_start} - action_end = {a_end} | error : {e}")
                        first_error = False
                        
            # Smoothing the signal 
            ts['ball_x'] = gaussian_filter(ts['ball_x'], sigma = 2, radius = 3)
            ts['ball_y'] = gaussian_filter(ts['ball_y'], sigma = 2, radius = 3)
            return ts
        else :
            return None
                    
