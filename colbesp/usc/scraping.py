import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
import requests
import random
import time


from colbesp.constants import USC
from colbesp.utils import jaccard_similarity

data_path = USC['data_path']
team_ref_list = list(USC['players_matching'].keys())

user_agents = [ 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36', 
'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/92.0.4515.107 Safari/537.36', 
'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/90.0.4430.212 Safari/537.36', 
'Mozilla/5.0 (iPhone; CPU iPhone OS 12_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148', 
'Mozilla/5.0 (Linux; Android 11; SM-G960U) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/89.0.4389.72 Mobile Safari/537.36' 
] 
     


def scrap_player_number(url:str):

    user_agent = random.choice(user_agents) 
    headers = {'User-Agent': user_agent} 
    timeout = random.randint(30, 60)
    delay = random.randint(1, 200) / 1000
    response = requests.get(url, headers=headers, timeout = timeout)
    soup = BeautifulSoup(response.content, 'html.parser')
    candidate_dicts = []
    jaccard_indices = []
    for index in [0,1] : # Index of home and away team not stable, need to test both
        soup_team = soup.find_all(class_ = 'line-up__classic-team')[index]
        pos_dict = {}
        for item in soup_team.find_all(class_ = 'player-block__infos'):
            try :
                pos_dict[int(item.find(class_ = 'player-block__number').text)] = item.find(class_ = 'player-block__name').text.upper() 
            except :
                pass #player-block without number are referees and officials
        candidate_dicts.append(pos_dict)
        jaccard_indices.append(jaccard_similarity(team_ref_list, list(pos_dict.values()))) # Selecting the index based on jaccard similarities with USC players' list
    time.sleep(delay)
    if jaccard_indices[0] > jaccard_indices[1]: 
        return candidate_dicts[0]
    else :
        return candidate_dicts[1]
