import pandas as pd
import numpy as np 

from colbesp.utils import *
from colbesp.constants import *


def compute_mean_dist_to_team(df, verbose = False):
    df['team_mean_dist'] = 0
    n_ind = df.shape[0]
    for index, row in df.iterrows():
        pl_x = row['x']
        pl_y = row['y']
        fr = row['frame']
        frame_df = df[df['frame'] == fr].copy()
        frame_df.drop(index, inplace = True)
        
        pl_team_mean_dist = np.mean(np.sqrt((frame_df['x'] - pl_x)**2 + (frame_df['y'] - pl_y)**2))
        df.loc[index, 'team_mean_dist'] = pl_team_mean_dist
        if verbose:
            display_status_progress(index, n_ind -1, "Computing mean distances to other players")
        
    return df

def compute_velocity_vectors(df, verbose = False):
    df['v_x'] = 0
    df['v_y'] = 0
    
    for action in df['action'].unique():
        if verbose :
            print(f'Processing action {action}')
        for player in df['player'].unique():
            pl_act_df = df[df['player'] == player]
            pl_act_df = pl_act_df[pl_act_df['action'] == action]
            pl_act_df['v_x'] = pl_act_df['x'].diff() * 10 # Freqeuncy is 10 Hz so .diff() returns in m/(1/10)s
            pl_act_df['v_y'] = pl_act_df['y'].diff() * 10        
            for index in pl_act_df.index:
                df.loc[index,'v_x'] = pl_act_df.loc[index,'v_x']
                df.loc[index,'v_y'] = pl_act_df.loc[index,'v_y']
    
    return df

def process_individual_movement(df):
    """
    Takes a df with GPS data, and returns the same df enriched with :
        * velocity vector, 
        * unitary velocity vector,
        * goal angle
    """
    df = compute_velocity_vectors(df)
    
    # Unitary velocity vector and goal angle
    df['v'] = np.sqrt(df['v_x'] ** 2 + df['v_y'] ** 2)
    df['uv_x'] = df['v_x'] / df['v']
    df['uv_y'] = df['v_y'] / df['v']
    df['goal_angle'] = np.arctan2(df['v_y'],df['v_x']) * (180/np.pi)  
    
    return df  

def create_centroids_df(df:pd.DataFrame):
    """
    Creates a centroids DF from a GPS position DF. 
    """
    tc_df = df[['frame','x','y','offense']].groupby('frame').mean()[['x','y','offense']].reset_index().set_index('frame')
    tc_df.rename(columns={'x':'team_bar_x','y':'team_bar_y'}, inplace = True)
    return tc_df

def enrich_centroids_df(c_df, df):

    c_df.reset_index(inplace = True)
    initial_cols = c_df.drop(columns = ['frame']).columns

    tmp_df = c_df.copy()
    tmp_df['tmp'] = 1
    tmp_df.drop(columns = initial_cols, inplace = True)
    tmp_df = tmp_df.groupby('frame').mean()
    
    # Dispersion, mean_heading and polarization    
    tmp_df['team_dispersion'] = np.sqrt( df[['frame','team_sq_bar_dist']].groupby('frame').mean() )
    tmp_df['team_mean_heading_x'] = df[['frame', 'uv_x']].groupby('frame').mean()
    tmp_df['team_mean_heading_y'] = df[['frame', 'uv_y']].groupby('frame').mean()
    tmp_df['team_bar_v_x'] = df[['frame', 'v_x']].groupby('frame').mean()
    tmp_df['team_bar_v_y'] = df[['frame', 'v_y']].groupby('frame').mean()
    tmp_df['team_bar_goal_angle'] = np.arctan2(tmp_df['team_bar_v_y'],tmp_df['team_bar_v_x']) * (180/np.pi)
    tmp_df['team_polarization'] = np.sqrt( tmp_df['team_mean_heading_x']**2 + tmp_df['team_mean_heading_y']**2 )
    tmp_df.drop(columns='tmp', inplace = True)
    
    c_df = c_df.merge(tmp_df, left_on = 'frame', right_index = True)
    c_df.set_index('frame', inplace = True)
    
    return c_df


### PIPELINE

def feature_engineering_pipeline(df, intra_team_dist:bool=False, verbose:bool = False, compute_team_aggregation:bool=False):
    """
    Takes a df from the preprocess pipeline with required columns :
        * 'action', 
        * 'frame', 
        * 'player', 
        * 'offense'
        * 'x', 
        * 'y'.
    and returns an augmented df with :
        * individual motion metrics
        * team aggreegated collective motion metrics if compute_team_aggregated = True
        * ball position
    """

    if intra_team_dist:
        df = compute_mean_dist_to_team(df, verbose = verbose)
    
    if verbose :
        print("Processing individual motion - work in progress...", end='\r', flush = True)       
    
    df = process_individual_movement(df)    
    if verbose :
        print("Processing individual motion - completed.                                 ")   

    if compute_team_aggregation:    
        if verbose :
            print("Processing aggregated indicators - work in progress...", end='\r', flust = True)       
        
        # Centroids
        c_df = create_centroids_df(df)
        df = df.merge(c_df[['team_bar_x','team_bar_y']], left_on = 'frame', right_index = True)
    
        # Distance to centroids
        df['team_sq_bar_dist'] = (df['x'] - df['team_bar_x']) ** 2 + (df['y'] - df['team_bar_y']) ** 2
        df['team_bar_dist'] = np.sqrt(df['team_sq_bar_dist'])
        
        # Enrich centroids dt with team and group indicators
        c_df = enrich_centroids_df(c_df, df)
        
        # Merging in DF
        merge_cols = ['team_dispersion','team_bar_v_x','team_bar_v_y','team_bar_goal_angle','team_mean_heading_x','team_mean_heading_y','team_polarization']
        df = df.merge(c_df[merge_cols], left_on = 'frame', right_index = True)
        if verbose :
            print("Processing aggregated indicators - completed.                         ")  
    
    if 'offense' in df.columns :
        # Computing action progress metrics
        if verbose :
            print("Action and progress metrics - work in progress...", end='\r', flush = True)    
        # Setting defensive target : 90th percentile
        t_df = df[['frame', 'x']].groupby('frame').quantile(0.9)[['x']].rename(columns ={'x':'def_target'})
        # Setting offensive target : using ball coordinates if available, esle, position of player 9
        if 'ball_x' in df.columns :
            bdf = df[['frame', 'ball_x','offense']].groupby('frame').first().rename(columns ={'ball_x':'off_target'})
            t_df = t_df.merge(bdf, left_index= True, right_index = True, how = 'left' )
        else :    
            t_df = t_df.merge(df[df['player'] == 9][['frame', 'x', 'offense']].set_index('frame').rename(columns ={'x':'off_target'}),left_index = True, right_index = True, how = 'left')
        
        t_df.loc[t_df['offense']==False,'off_target'] = 0

        t_df['target'] = t_df['off_target'] * t_df['offense'] + t_df['def_target'] * (1 - t_df['offense'])
        
        df = df.merge(t_df['target'], left_on = 'frame', right_index = True)

        # Computing action progression
        act_start_df = df[['action','target']].groupby('action').first().rename(columns={'target':'start_target'})
        df = df.merge(act_start_df, left_on='action', right_index=True)
        df['act_progression'] = df['target'] - df['start_target']
        df.drop(columns =['start_target'], inplace=True)
        if compute_team_aggregation:     
                df.drop(columns =['team_sq_bar_dist'], inplace=True)

        if verbose :
            print("Action and progress metrics - completed.                                 ")    


    if verbose :
        print("Feature engineering pipeline completed.")

    return df