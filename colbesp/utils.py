import pandas as pd
import numpy as np


def display_split_message(message:str, value:int, desired_length:int=80):
    pad = max(desired_length - len(message) - len(f'{value:_}'.replace('_',' ')),0)
    print(message + pad * ' ' + f'{value:_}'.replace('_',' '))

def display_status_iterable(it_wip:int , it_size:int , base_message:str='' , it_message:str='' , max_lenght:int=400):
    message = base_message + (" "  if base_message != '' else "")  + f"{it_wip} out of {it_size}" + (" - "  if it_message != '' else "") + it_message
    print(message.ljust(max_lenght), end = '\n' if it_wip == it_size else '\r', flush=True) 
    
def display_status_progress(it_wip:int , it_size:int , base_message:str='', end_message:str='', start_progress_bar:int= 40, percent_step:int = 2, complete_char:str='█', todo_char:str='-'):
    nb_done = (it_wip * 100 // it_size)  //percent_step
    padding = ''
    if base_message != '':
        try :
            padding = ' ' * (start_progress_bar - len(base_message))
        except :
            pass
    message = base_message + (" :"  if base_message != '' else "") + padding + '0% ' + nb_done * complete_char + (100//percent_step - nb_done) * todo_char + ' 100 %' + (' - ' if end_message != '' else '') + end_message
    print(message + ' - completed.' if it_wip == it_size else message, end = '\n' if it_wip == it_size else '\r', flush=True) 
    
def custom_query(df, filter_cols = [], filter_values = []):
    if len(filter_cols) != len(filter_values):
        raise ValueError('Please ensure filter_cols and filter_values have the same length')
    qdf = df.copy()
    
    for key, val in zip(filter_cols, filter_values):
        try : 
            qdf = qdf[qdf[key] == val]
        except :
            qdf = qdf[qdf[key].isin(val)]
    return qdf

def jaccard_similarity(a:list,b:list):
    numerator = 0
    for item in a :
        if item in b :
            numerator +=1
    c = a + b
    denominator = len(set(c))
    return numerator / denominator
