import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
import matplotlib.animation as animation
import matplotlib
import os
import shutil

from colbesp.plots import plot_field
from colbesp.constants import *

anim_path = "./outputs/animations/"
latex_path = './latex/graphs/'
preproc_file = "./preproc_data/all_games.csv"

sizes_dict = {i : 100 for i in range(1,16)}
sizes_dict['ball'] = 32

matplotlib.rcParams['animation.embed_limit'] = 40

colors = ['blue','orange','purple','cyan','green','pink']

# Old

def create_animatation_from_action(df:pd.DataFrame, act_nb:int ,action_col:str='action', frame_col:str='frame', save_gif:bool=False):
    """
    Create an animated .gif from a given action from a given dataframe
    """
    # Filtering the DataFrame and retrieving information
    act_df = df[df[action_col]==act_nb].copy()
    nb_frames = act_df[frame_col].nunique()
    nb_items = act_df['player'].nunique()
    nb_groups = act_df['group'].nunique() - (1 if 'ball' in act_df['group'].unique() else 0)
    game = act_df['game'].iloc[0]
    action = act_df['action'].iloc[0]
    offense = act_df['offense'].iloc[0] == 1
    
    # Handling color list 
    c_list = colors[:nb_groups].copy() + ['black']

    # Slighty changing the ball position so it appears bottom-left of holding player
    new_x = act_df['x'] + [-0.7 * int(pl ==  'ball') for pl in act_df['player']] 
    new_y = act_df['y'] + [-0.7 * int(pl ==  'ball') for pl in act_df['player']]
    act_df['x'] = new_x
    act_df['y'] = new_y
    
    # Creating the arrays for ploting
    xs = np.array([act_df[act_df[frame_col]==frame]['x'].tolist() for frame in act_df[frame_col].unique()])
    ys = np.array([act_df[act_df[frame_col]==frame]['y'].tolist() for frame in act_df[frame_col].unique()])
    g_list = act_df['group'].unique().tolist()
    
    gs = [c_list[g_list.index(pos)] for pos in act_df['group'].head(nb_items)]
    sizes = [sizes_dict[item] for item in act_df['player'].unique()]

    # Inititating plot
    fig, ax = plt.subplots(figsize = (10,6))
    plot_field(ax=ax)
    scat = ax.scatter(xs[0], ys[0], c = gs, s = sizes)
    annots = []
    for pl in range(1,16):
        annots.append(ax.annotate(pl, (xs[0,pl-1], ys[0,pl-1]-0.4), ha='center', fontsize = 6, color = 'white', weight = 'bold'))

    # Animating plot
    def animate(i):
        scat.set_offsets(np.transpose([xs[i], ys[i]]))
        for pl, annot in enumerate(annots):
            annot.set_position((xs[i,pl], ys[i,pl]-0.4))
        return scat, annots

    plt.title(f"Game {game} - Action {action} - {'Offense' if offense else 'Defense'}", loc='center', fontsize=12, color='black')

    ani = animation.FuncAnimation(fig, animate, repeat=True,
                                        frames=nb_frames, interval = 40)
    
    # Saving if save_gif binary is set to True
    if save_gif:
        writer = animation.PillowWriter(fps=30,
                                            metadata=dict(artist='Me'),
                                            bitrate=1800)
        ani.save(anim_path + f'game_{game}_action_{action}.gif', writer=writer)

    # Closing the plot so it does not display a fixed frame
    plt.close()

    return ani


def save_frame_by_frame_animatation_from_action(df:pd.DataFrame, act_nb:int ,action_col:str='action', frame_col:str='frame'):
    """
    Create a folder with a sequence of .png file to be imported in LaTeX presentation
    """
    # Filtering the DataFrame and retrieving information
    act_df = df[df[action_col]==act_nb].copy()
    nb_frames = act_df[frame_col].nunique()
    nb_items = act_df['player'].nunique()
    nb_groups = act_df['group'].nunique() - (1 if 'ball' in act_df['group'].unique() else 0)
    game = act_df['game'].iloc[0]
    action = act_df['action'].iloc[0]
    offense = act_df['offense'].iloc[0] == 1
    
    # Handling color list 
    c_list = colors[:nb_groups].copy() + ['black']

    # Slighty changing the ball position so it appears bottom-left of holding player
    new_x = act_df['x'] + [-0.7 * int(pl ==  'ball') for pl in act_df['player']] 
    new_y = act_df['y'] + [-0.7 * int(pl ==  'ball') for pl in act_df['player']]
    act_df['x'] = new_x
    act_df['y'] = new_y
    
    # Creating the arrays for ploting
    xs = np.array([act_df[act_df[frame_col]==frame]['x'].tolist() for frame in act_df[frame_col].unique()])
    ys = np.array([act_df[act_df[frame_col]==frame]['y'].tolist() for frame in act_df[frame_col].unique()])
    g_list = act_df['group'].unique().tolist()
    
    gs = [c_list[g_list.index(pos)] for pos in act_df['group'].head(nb_items)]
    sizes = [sizes_dict[item] for item in act_df['player'].unique()]

    # Emptying and creating folder path
    save_anim_path = latex_path+game+'_action_'+str(action)
    if os.path.exists(save_anim_path):
        shutil.rmtree(save_anim_path)
    os.mkdir(save_anim_path)

    # Ploting and saving frames
    for i in range(nb_frames):
        fig, ax = plt.subplots(figsize = (10,6))
        plot_field(ax=ax)
        scat = ax.scatter(xs[i], ys[i], c = gs, s = sizes)
        annots = []
        for pl in range(1,16):
            annots.append(ax.annotate(pl, (xs[i,pl-1], ys[i,pl-1]-0.4), ha='center', fontsize = 6, color = 'white', weight = 'bold'))
        ax.set_title(f"Game {game} - Action {action} - {'Offense' if offense else 'Defense'}", loc='center', fontsize=12, color='black')
        plt.savefig(save_anim_path+f"/frame-{i}")
        plt.close()
    
    print(f"Animation saved at {save_anim_path} - files named frame-0 to frame-{i}")

    
# New


if __name__ == '__main__': 
    
    df = pd.read_csv(preproc_file)
    action_col = 'restated_action'
    frame_col='restated_frame'
    i=1
    act_tot = len(df[action_col].unique().tolist())
    for act_nb in df[action_col].unique().tolist():
        print(f"Processing action {i} out of {act_tot}")
        create_animatation_from_action(df, act_nb, action_col=action_col, frame_col=frame_col, save_gif=True)
        i+=1
    
