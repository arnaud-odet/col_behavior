import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from matplotlib.patches import Polygon, Rectangle
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import seaborn as sns  
from scipy.spatial import Voronoi, voronoi_plot_2d
from scipy.ndimage import gaussian_filter
import datetime

from colbesp.constants import *
from colbesp.preprocess import load_ball_df
from colbesp.eda import missing_points
from colbesp.utils import custom_query



# Basics

def create_pos_bins(trajectory, bin_size):
    bins = [ [min(100,max(pt[0],0)) // bin_size * bin_size, min(70,max(pt[1],0)) // bin_size * bin_size] for pt in trajectory]
    tdf = pd.DataFrame(bins).rename(columns = {0 : 'x', 1 : 'y'})
    tdf['count'] = 1
    hmdf = pd.pivot_table(tdf, index = ['y'], columns = ['x'], values = 'count', aggfunc='sum').fillna(0)
    return hmdf.sort_index(ascending=False)

def plot_pos_heatmap(trajectory, bin_size, ax=None):
    hmdf = create_pos_bins(trajectory=trajectory, bin_size=bin_size)
    sns.heatmap(hmdf, ax = ax)
    
def create_bivariate_heatmap_df(df:pd.DataFrame, x_col:str, y_col:str, x_min, x_max, x_bin_size ,y_min, y_max, y_bin_size, force_range:bool=True):
    bins = [ [ np.round((min(x_max, max(x_min, x))-x_min) // x_bin_size * x_bin_size + x_min,2) , 
              np.round((min(y_max, max(y_min, y))-y_min) // y_bin_size * y_bin_size + y_min,2) ]
            for x,y in zip(df[x_col], df[y_col])]
    tdf = pd.DataFrame(bins).rename(columns = {0 : x_col, 1 : y_col})    
    tdf['count'] = 1
    hmdf = pd.pivot_table(tdf, index = [y_col], columns = [x_col], values = 'count', aggfunc='sum').fillna(0)
    if force_range :
        x_range = np.round(np.arange(x_min, x_max + x_bin_size, x_bin_size),2)
        y_range = np.round(np.arange(y_min, y_max + y_bin_size, y_bin_size),2)
        for y in y_range :
            if y not in hmdf.index :
                hmdf.loc[y] = [0] * hmdf.shape[1]
        for x in x_range :
            if x not in hmdf.columns :
                hmdf[x] = [0] * hmdf.shape[0]
        hmdf = hmdf[x_range]
    return hmdf.sort_index(ascending=False)   

def plot_bivariate_heatmap(df:pd.DataFrame, x_col:str='x', y_col:str='y',filter_cols = [], filter_values=[], ax = None, x_min = None, x_max = None, x_bin_size = None, y_min = None, y_max = None, y_bin_size = None, force_range:bool=True, smoothen:bool=False):     
    
    if ax ==None:
        fig, ax = plt.subplots(1,1,figsize = (6,4))
    
    qdf = custom_query(df, filter_cols=filter_cols, filter_values=filter_values)
    
    if x_min == None :
        x_min = qdf[x_col].min()
    if x_max == None :
        x_max = qdf[x_col].max()
    if x_bin_size == None :
        x_bin_size = (x_max-x_min)/50
    if y_min == None :
        y_min = qdf[y_col].min()
    if y_max == None :
        y_max = qdf[y_col].max()
    if y_bin_size == None :
        y_bin_size = (y_max-y_min)/50
    
    hmdf = create_bivariate_heatmap_df(df = qdf, x_col=x_col, y_col=y_col, x_min=x_min, x_max = x_max, x_bin_size=x_bin_size, y_min=y_min, y_max = y_max, y_bin_size=y_bin_size, force_range=force_range)
    if smoothen :
        index = hmdf.index
        columns = hmdf.columns
        hmdf = pd.DataFrame(gaussian_filter(hmdf, sigma = 1), index = index, columns = columns)
    sns.heatmap(hmdf, ax = ax, cbar = False);
   
    
    return ax, hmdf       

def plot_field(ax=None):
    if ax == None :
        fig, ax = plt.subplots(1,1,figsize = (6,4))
    rect = Rectangle(xy = (-15,-5), width= 130, height= 80, color = 'green', fill = True, alpha = 0.6)
    ax.add_patch(rect)
    field = [[0,0], [0,70], [100,70], [100,0]]
    for i in range(len(field)):
        ax.plot([field[i][0], field[(i+1)%len(field)][0]], [field[i][1], field[(i+1)%len(field)][1]], color = 'white');
    ax.plot([22,22], [0,70], color = 'white', linestyle = '--');
    ax.plot([50,50], [0,70], color = 'white');
    ax.plot([78,78], [0,70], color = 'white', linestyle = '--');
    ax.scatter(x=[0,0,50,100,100], y=[32,38,35,32,38], color='white', s = 6)


# Missing

def plot_nas(nadf:pd.DataFrame, action:int, action_col:str='action',na_col:str='NA', frame_col:str='frame', ax=None, freq:int=10, bin_plot:bool=False):
    """
    Takes as input a nadf (obtained from find_nas function) and an action number and plots the correponding figure
    """
    act_df = nadf.query(f"{action_col} == {action}").copy()
    
    
    act_df[frame_col] = (act_df[frame_col] - act_df[frame_col].min()) / freq
    act_duration = act_df[frame_col].max() 
    if ax is None :
        fig,ax = plt.subplots(1,1,figsize=(12,5))
    color_bin = {True : 'red', False:'green'}
    color_interpolated = {0:'red', 1:'yellow',2:'grey',3:'green'}
    n_cat = act_df[na_col].nunique()
    color = {2:color_bin if bin_plot else color_interpolated, 3:color_interpolated, 4:color_interpolated}
    palette = color[n_cat] if n_cat in color.keys() else 'colorblind'
    sns.scatterplot(data = act_df, x = frame_col, y = 'player', hue = na_col , palette=palette, legend = False, alpha = 0.5, ax=ax);
    title = (f"Game {act_df.iloc[0]['game']} - " if 'game' in act_df.columns else '') + f"Action n° {action} - Duration = {act_duration} seconds"
    ax.set_title(title)
    ax.set_yticks(ticks=range(1,16),labels=range(1,16))
    ax.set_xlabel('time')

def visualize_missing_ball_action(df:pd.DataFrame, game:str, action_nb:int, time_after_before_sec:int=30):
    """
    Plot relevant visualization for visualizing an offensive action with missing ball
    """
    # Setting action_df
    adf = pd.read_table(data_path+game+'/'+game+'_video.txt').dropna()
    adf.set_index(pd.Index([x + 1 for x in adf.index]), inplace = True)
    adf['start_seq'] = pd.to_datetime(adf['start_seq'], format = "%H:%M:%S.%f")
    adf['end_seq'] = pd.to_datetime(adf['end_seq'], format = "%H:%M:%S.%f")
    
    # Setting ball_df
    bdf = load_ball_df(data_path, game)
    start_game = adf['start_seq'].min()
    bdf['ts'] = pd.to_datetime(bdf['ts'], format="%H:%M:%S")
    bdf['ts_init'] = bdf['ts'].copy() # keeping the initial TS to investigate more in details
    bdf['ts'] = bdf['ts'] - bdf['ts'].min() + start_game
    bdf.set_index('ts', inplace=True)
    
    # Finding the missing data information 
    nadf = missing_points(game)
    
    # Plotting player vs ball position availability
    tmp_plot_df =df.query(f"game == '{game}'").query(f"action=={action_nb}")[['frame','x_ball','offense']].drop_duplicates()
    tmp_plot_df['na'] = tmp_plot_df['x_ball'].isna()
    tmp_plot_df['frame'] = (tmp_plot_df['frame'] - tmp_plot_df['frame'].min()) / freq_gps
    fig,axs = plt.subplots(2,1,figsize=(12,7), gridspec_kw={'height_ratios': [1, 4]})
    sns.scatterplot(data=tmp_plot_df, x = 'frame', y='offense', hue = 'na', palette = {True:'red',False:'green'},ax=axs[0], legend = False);
    axs[0].set_yticks(ticks = [1], labels = ['ball']);
    axs[0].set_xlabel('time')
    axs[0].set_ylabel(None);
    plot_nas(nadf, action_nb,'action','hue_col',ax=axs[1]);
    plt.show()
    
    # Displaying tab extract related to the analysed action
    start_delta_sec = bdf.iloc[0]['ts_init'].second
    adf['time_video_st'] = adf['start_seq'] - adf['start_seq'].min() + datetime.timedelta(seconds=start_delta_sec)
    adf['time_video_end'] = adf['end_seq'] - adf['start_seq'].min() + datetime.timedelta(seconds=start_delta_sec)
    adf['duration'] = [x.seconds for x in (adf['end_seq'] - adf['start_seq'])]
    act_s = adf.loc[action_nb,'start_seq']
    act_e = adf.loc[action_nb,'end_seq']
    print(f"Action duration : {adf.loc[action_nb,'duration']}")
    display(adf[['start_seq','end_seq','time_video_st','time_video_end','nature_action','struct_depart','issue_action']].loc[action_nb:action_nb])
    print("Timestamps within action boundaries")
    display(bdf.loc[act_s:act_e])
    print(f"Timestamps within action boundaries with {time_after_before_sec} seconds before and after")
    display(bdf.loc[act_s-datetime.timedelta(seconds=time_after_before_sec):act_e+datetime.timedelta(seconds=time_after_before_sec)])


# Motion metrics

def plot_angular_histplot(df, filter_cols=[], filter_values=[], ax = None, angle_col:str='goal_angle', bin_size:int=30, radius_delta:int=0.1, split_at_0:bool=False, lim:float=-1, fill_polygon:bool=False):

    if ax == None:
        fig,ax = plt.subplots(1,1,figsize=(4,4));

    offset_split = bin_size / 2 if not split_at_0 else 0 

    # querying dataframe
    q_df = custom_query(df, filter_cols=filter_cols, filter_values=filter_values)
    
    # computing and placing points
    def map_angle_bin(angle):
        return np.floor((angle + offset_split)/bin_size)
    q_df['angle_bin'] = q_df[angle_col].apply(map_angle_bin)
    tetas = (q_df['angle_bin'].value_counts()/q_df.shape[0]).sort_index().reset_index()
    xs = np.cos(np.deg2rad(tetas['angle_bin']*bin_size + bin_size/2 - offset_split)) * tetas['count']
    ys = np.sin(np.deg2rad(tetas['angle_bin']*bin_size + bin_size/2 - offset_split)) * tetas['count']
    sns.scatterplot(x = xs, y = ys, ax=ax);
    p = Polygon([[xs[i],ys[i]] for i in range(xs.shape[0])], fill = fill_polygon)
    #for i in range(xs.shape[0]):
        #sns.lineplot(x = [xs[i], xs[(i+1)%xs.shape[0]]], y = [ys[i], ys[(i+1)%ys.shape[0]]], color = 'grey', dashes=True,ax=ax)
    ax.add_patch(p)
    
    # auto-set lim if lim = -1
    if lim == -1:
        lim = (np.floor(tetas['count'].max()*10)+1)/10
   
    # ploting scale circles
    radiuses = [radius_delta*k for k in range(int(np.round(lim/radius_delta,0))+1)]
    for j,r in enumerate(radiuses):
        c1 = plt.Circle((0,0), r, edgecolor='black', fill = False, linestyle = ':');
        ax.add_patch(c1);
        if not j == 0 :
            ax.annotate(text = f"{int(j*radius_delta*100)}%" ,xy = (0,j*radius_delta-0.02), ha = 'center');
    
    # dividing the circle in regions
    bins = [bin_size*k - offset_split for k in range(int(360/bin_size))]
    delim_bins = np.array([np.cos(np.deg2rad(bins)) * lim, np.sin(np.deg2rad(bins))*lim]) 
    for k in range(delim_bins.shape[1]):
        sns.lineplot(x = [0,delim_bins[0,k]], y = [0,delim_bins[1,k]], color = 'grey', linestyle='--', ax=ax)
        ax.annotate(text = f"{int(k*bin_size - offset_split)}°" ,xy = (delim_bins[0,k]*1.04,delim_bins[1,k]*1.04), ha = 'center')

    ax.set_xlim(-lim-0.05,lim+0.05);
    ax.set_ylim(-lim-0.05,lim+0.05);
    sns.scatterplot(x = [0], y = [0], ax=ax, color = 'r');   
    ax.get_xaxis().set_visible(False);
    ax.get_yaxis().set_visible(False);


# Collective behavior

def plot_voronoi(df:pd.DataFrame, frame:int, ax=None):
    ax.cla()
    field_bounds = {
        'x_min': 0,
        'x_max': 100,
        'y_min': 0,
        'y_max': 70
    }
    player_coordinates = [[x,y] for x,y in zip(df.query(f"frame == {frame}")['x'], df.query(f"frame == {frame}")['y'])]
    plot_field(ax=ax);
    vor = Voronoi(player_coordinates)
    voronoi_plot_2d(vor, ax=ax, show_vertices=False, show_points = False);

    # Limit Voronoi regions to the field boundaries
    for region in vor.regions:
        if not -1 in region and len(region) > 0:
            polygon = [vor.vertices[i] for i in region]
            # Check if any point in the polygon lies outside the field boundaries
            if all(field_bounds['x_min'] <= p[0] <= field_bounds['x_max'] and
                field_bounds['y_min'] <= p[1] <= field_bounds['y_max'] for p in polygon):
                ax.fill(*zip(*polygon), alpha=0.4);
                    
    sns.scatterplot(data = df.query(f"frame == {frame}"), x = 'x', y='y', hue = 'group', ax=ax, legend= False);
    ax.set_xlim(-15,115)
    ax.set_ylim(-5,75)

    
    return ax


# ANN 

def plot_history(history, ax=None):
    if ax is None :
        fig, ax = plt.subplots(1,1,figsize = (6,4))
    
    ax.plot(np.sqrt(history.history['loss']))
    ax.plot(np.sqrt(history.history['val_loss']))
    ax.set_title('Model Loss')
    ax.set_ylabel('Loss')
    ax.set_xlabel('Epoch')
    ax.legend(['Train', 'Val'], loc='best')
    #plt.ylim((max(np.sqrt(history.history['loss']).min()-0.5,0),np.sqrt(history.history['loss']).min()+0.5))
    #plt.show()

def plot_weight_and_biases_distribution(dl_model, ax_w, ax_b) :   
    # Extract W&B from the layers
    weights = []
    biases = []

    for layer in dl_model.layers:
        if hasattr(layer, 'get_weights'):
            layer_weight_object = layer.get_weights()
            if len(layer_weight_object) > 1:  # Checking if there are biases
                for weights_set in layer_weight_object[0]:
                    weights.extend(weights_set.flatten())
                bias_values = layer_weight_object[1]
                biases.extend(bias_values.flatten())

    # Plot the distribution
    if ax_w is None or ax_b is None:
        fig, [ax_w,ax_b] =plt.subplots(1,2,figsize=(12,4))
    
    ax_w.set_title(f"Distribution of Weights");
    sns.histplot( x = weights, kde = True, ax= ax_w);
    ax_b.set_title(f"Distribution of Biases");
    sns.histplot( x = biases, kde = True, ax= ax_b);
    #plt.show()
    