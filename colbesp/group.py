import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

import random
from scipy.spatial import ConvexHull
from colbesp.plots import *


### Utils : handling columns names

def find_action_and_frame_column_names(df):
    return 'action_id' if 'action_id' in df.columns else 'action','frame_id' if 'frame_id' in df.columns else 'frame' 

def create_group_class_columns_list(action_col:str, frame_col:str):
    group_class_cols = ['game', action_col, frame_col,'player', 'x', 'y', 'offense',
        'action_relative_time', 'team_mean_dist',
        'v_x', 'v_y', 'uv_x', 'uv_y','goal_angle', 'team_bar_x', 'team_bar_y', 'team_bar_dist', 'team_dispersion',
        'team_bar_v_x', 'team_bar_v_y', 'team_bar_goal_angle',
        'team_mean_heading_x', 'team_mean_heading_y', 'team_polarization',
        'target', 'act_progression', 'x_ball', 'y_ball']

    return group_class_cols

def create_player_class_columns_list(action_col:str, frame_col:str):
    pl_class_cols = ['game', action_col, frame_col, 'x', 'y', 'offense',
        'action_relative_time', 'team_mean_dist',
        'v_x', 'v_y', 'uv_x', 'uv_y','goal_angle', 'team_bar_x', 'team_bar_y', 'team_bar_dist', 'team_dispersion',
        'team_bar_v_x', 'team_bar_v_y', 'team_bar_goal_angle',
        'team_mean_heading_x', 'team_mean_heading_y', 'team_polarization',
        'target', 'act_progression', 'x_ball', 'y_ball']
    return pl_class_cols


class Group:

    def __init__(self, player_list:list, df:pd.DataFrame, name:str=None, compute_convex_hull:bool=False):
        self.player_list = player_list
        self.action_col, self.frame_col = find_action_and_frame_column_names(df)
        group_class_cols = create_group_class_columns_list(self.action_col, self.frame_col)
        columns_list = [col for col in df.columns if col in group_class_cols]
        self.data = df[df['player'].isin(self.player_list)][columns_list]
        self.name = name
        self.hull = False
        self.hull_tried = False
        self.compute_group_centroid()
        if compute_convex_hull :
            self.compute_convex_hull()
        self.compute_group_collective_metrics()


    # Metrics

    def compute_group_centroid(self):
        selected_cols = [col for col in self.data.columns if col in [self.frame_col,self.action_col,'offense','x','y','act_progression']]
        self.centroid_df = self.data[selected_cols].groupby(self.frame_col).mean().rename(columns={'x':'group_bar_x', 'y':'group_bar_y'})
        self.centroid_df[self.action_col] = self.centroid_df[self.action_col].astype(int)
        try :
            self.centroid_df['offense'] = self.centroid_df['offense'].astype(bool)      
        except :
            pass
        self.data = self.data.merge(self.centroid_df.drop(columns = [self.action_col, 'offense','act_progression']), right_index = True, left_on = self.frame_col)
        
    def compute_group_collective_metrics(self):
        # Distance to centroid and dispersion
        self.data['group_sq_bar_dist'] = (self.data['x'] - self.data['group_bar_x']) ** 2 + (self.data['y'] - self.data['group_bar_y']) ** 2
        self.centroid_df['group_dispersion'] = np.sqrt( self.data[[self.frame_col,'group_sq_bar_dist']].groupby(self.frame_col).mean() )
        self.data['group_bar_dist'] = np.sqrt(self.data['group_sq_bar_dist'])
        self.data.drop(columns = 'group_sq_bar_dist', inplace = True)
        # Goal angle and centroid velocity vector
        self.centroid_df['group_bar_v_x'] = self.data[[self.frame_col, 'v_x']].groupby(self.frame_col).mean()
        self.centroid_df['group_bar_v_y'] = self.data[[self.frame_col, 'v_y']].groupby(self.frame_col).mean()
        self.centroid_df['group_bar_goal_angle'] = np.arctan2(self.centroid_df['group_bar_v_y'],self.centroid_df['group_bar_v_x']) * (180/np.pi)
        # Heading and polarization
        self.centroid_df['group_mean_heading_x'] = self.data[[self.frame_col, 'uv_x']].groupby(self.frame_col).mean()
        self.centroid_df['group_mean_heading_y'] = self.data[[self.frame_col, 'uv_y']].groupby(self.frame_col).mean()
        self.centroid_df['group_polarization'] = np.sqrt( self.centroid_df['group_mean_heading_x']**2 + self.centroid_df['group_mean_heading_y']**2 )
        self.data = self.data.merge(self.centroid_df[['group_dispersion','group_bar_v_x','group_bar_v_y','group_bar_goal_angle','group_mean_heading_x','group_mean_heading_y','group_polarization']],
                                    left_on = self.frame_col, right_index = True)
        self.centroid_df.rename(columns = {'group_bar_x':'x', 'group_bar_y':'y', 'group_dispersion':'dispersion', 'group_bar_v_x':'vx',
       'group_bar_v_y':'vy', 'group_bar_goal_angle':'goal_angle', 'group_mean_heading_x':'mean_heading_x',
       'group_mean_heading_y':'mean_heading_y', 'group_polarization':'polarization'}, inplace=True)
        
    def compute_convex_hull(self):
        if not self.hull_tried :
            if len(self.player_list) > 2 :
                tmp_df = self.data[[self.frame_col,'x','y']].copy()
                tmp_frdf = tmp_df.groupby(self.frame_col).count()[['x']].rename(columns = {'x':'count'})
                tmp_frdf['valid'] = tmp_frdf['count'] == len(self.player_list)
                valid_frames = tmp_frdf[tmp_frdf.valid].index
                points = np.array([[[row['x'],row['y']] for _, row in tmp_df[tmp_df[self.frame_col] == frame].iterrows()] for frame in valid_frames])     
                tmp_ch = []
                for k,frame in enumerate(valid_frames):
                    try : 
                        tmp_ch.append({self.frame_col:frame, 'convex_hull':ConvexHull(points[k])})
                    except :
                        pass
                if len(tmp_ch) > 0 :
                    convex_hull_df = pd.DataFrame(tmp_ch).set_index(self.frame_col)                
                    convex_hull_df['convex_hull_area'] = [ch.area for ch in convex_hull_df['convex_hull']]
                    self.convex_hull_df = convex_hull_df
                    self.centroid_df = self.centroid_df.merge(convex_hull_df['convex_hull_area'], left_on = self.frame_col, right_index = True)   
                    self.hull = True
                else :
                    print("No valid convex hull were computed. The more likely is no frame with all player present were found. Please check the data.")
            else :
                print(f"Could not compute convex hull, the group contains only {len(self.player_list)} players while a minimum of 3 is required.")
            self.hull_tried = True


    # Plots

    def plot_convex_hull(self, frame_id, ax=None, show_field:bool = True):
        if ax == None :
            fig, ax = plt.subplots(1,1,figsize = (10,6))
        if show_field:
            plot_field(ax = ax)
        if not self.hull :
            self.compute_convex_hull()
        if self.hull : 
            if frame_id == None :
                frame_id = random.choice(self.convex_hull_df.index)
            points = self.data[self.data[self.frame_col] == frame_id][['x','y']].to_numpy()
            pls = self.data[self.data[self.frame_col] == frame_id]['player']
            hull = self.convex_hull_df.loc[frame_id,'convex_hull']
            ax.scatter(points[:,0], points[:,1])
            for simplex in hull.simplices:
                ax.plot(points[simplex, 0], points[simplex, 1], 'k--')
            ax.set_title(f"Frame n° {frame_id}, area = {np.round(hull.area,2)} m2")
            for pl, pos in zip(pls, points):
                ax.annotate(pl, pos, ha='center', fontsize = 6, color = 'white', weight = 'bold')
        else :
            pass

    def plot_centroid_heatmap(self, ax=None):
        plot_bivariate_heatmap(df = self.centroid_df, ax=ax, x_min = 0, x_max = 100, x_bin_size =1, y_min = 0, y_max = 70, y_bin_size = 1, force_range=True, smoothen=True) 
        
    def plot_metrics_heatmap(self, x_col:str='dispersion', y_col:str='polarization', smoothen:bool=True, **kwargs):
            plot_bivariate_heatmap(df = self.centroid_df.dropna(), x_col=x_col, y_col=y_col, smoothen=smoothen, **kwargs) 
             
    def plot_centroid_angular(self, ax = None, bin_size:int = 30, split_at_zero:bool = False, fill_polygon:bool=False):
        plot_angular_histplot(df = self.centroid_df.dropna(), ax=ax, bin_size=bin_size, split_at_0=split_at_zero, fill_polygon=fill_polygon)
        

class Player:

    def __init__(self, player_number:list, df:pd.DataFrame):
        self.number = player_number
        action_col, frame_col = find_action_and_frame_column_names(df)
        pl_class_cols = create_player_class_columns_list(action_col, frame_col)
        columns_list = [col for col in df.columns if col in pl_class_cols]
        self.data = df[df['player'] == player_number][columns_list]        

    def pl_heatmap(self, ax=None):
        plot_bivariate_heatmap(df = self.data.dropna(), ax=ax, x_min = 0, x_max = 100, x_bin_size =1, y_min = 0, y_max = 70, y_bin_size = 1, force_range=True, smoothen=True) 
                
        
    def plot_angular(self, ax = None, bin_size:int = 30, split_at_zero:bool = False, fill_polygon:bool=False):
        plot_angular_histplot(df = self.data.dropna(), ax=ax, bin_size=bin_size, split_at_0=split_at_zero, fill_polygon=fill_polygon)