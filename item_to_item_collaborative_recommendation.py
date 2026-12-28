# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 09:57:24 2026

@author: Admin
"""
#---------------------------------------------------------------------------
#BUSINESS UNDERSTANDING
#-------------------------------------------------------------------------------------
#The main objective is to develop a recommendation system that helps users discover 
#games based on their interests and ratings.
#The system analyzes game ratings to identify popular games and recommend suitable
# games to users. It aims to improve user experience by providing personalized game recommendations.

# Business Problem:
# Users may find it difficult to discover games
# that match their interests and preferences.
#
# Business Objective:
# To develop a Game Recommendation System
# based on game ratings and user preferences.

# Business Goals:
# Identify highly rated games.
# Understand game popularity.
# Recommend suitable games to users.

# Business Benefits:
# Personalized game recommendations.
# Better user engagement.

# Data Understanding:
#
# Feature | Data Type | Description
# ------------------------------------------------
# game    | Object    | Name of the game.
# rating  | Numeric   | Rating assigned to the game.
# ------------------------------------------------
#
# Total Features: 2
#
# Feature Relevance:
# game   : Identifies individual games.
# rating : Measures the rating or preference
#          associated with each game.

#Expected Business Outcomes
# Identify the highest-rated games.
# Recommend games based on user preferences.
# Identify similar games based on rating patterns.
#-----------------------------------------------------------

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
#Load the CSV file
data=pd.read_csv('game.csv')
#-------------------------------------------------------------
#Data Understanding
#---------------------------------------------------------------
data.head()
data.shape     #(5000,3)
data.describe() # only one column is numeric and that is target variable.
data.info()  # 1 column is categorical and one as float.

#So no data preprocessing required
#----------------------------------------------------------------------------
#   EDA
#---------------------------------------------------------------------------
#Check Category distribution
data['game'].value_counts().plot(
    kind='bar', figsize=(10,5))

plt.title('game category Distribution')
plt.xlabel('game')
plt.ylabel('Frequency')
plt.xticks(rotation=45)
plt.show()

#Load Data
file_path='C\AI_course\13_Recommendation_system\cleaned_game_dataset.csv'

data=pd.read_csv('cleaned_game_dataset.csv')
#Step 1: Create uesr item matrix
user_item=data.pivot_table(index='userId',columns='game',values='rating')

#Step 2: Replace Nan with0
user_item_filled=user_item.fillna(0)

#Step 3: Compute item-item similarity
item_similarity=cosine_similarity(user_item_filled.T)

scores={}
#Convert to dataframe for easy handeling
item_similarity_df=pd.DataFrame(item_similarity,index=user_item_filled.columns,columns=user_item_filled.columns)
print("Total Users:",len(user_item_filled.index))
print(user_item_filled.index[:20])

def recommend_games(user_id,num_recommendation=5):
    if user_id not in user_item_filled.index:
        print("User not found in dataset")
        
    user_ratings=user_item_filled.loc[user_id]
    rated_games=user_ratings[user_ratings>0]
    
    #scores={}
    
    for game,rating in rated_games.items():
        similar_games=item_similarity_df[game]
        
        for sim_game,similarity in similar_games.items():
            if sim_game not in rated_games.index:
                if similarity>0:
                    if sim_game not in scores:
                        scores[sim_game]=0 
                    scores[sim_game]+=similarity*rating 
    #print(scores)
    if len(scores)==0:
        print("No recommendation found")
        
        return None
    return pd.Series(scores).sort_values(ascending=False).head(num_recommendation)
print(recommend_games(114))
print(scores)

