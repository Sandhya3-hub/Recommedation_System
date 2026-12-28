# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 10:36:36 2026

@author: Admin
"""
#------------------------------------------------------------------
# BUSINESS UNDERSTANDING
#-----------------------------------------------------------------
#1.PROBLEM UNDERSTANDING 
#The main objective of this dataset is to analyze entertainment content based on 
#its title, category, and customer reviews. The analysis helps understand different 
#types of entertainment content and customer opinions.
#The business aims to identify popular entertainment categories, 
#understand customer feedback, and discover patterns in reviews to 
#improve content selection and customer satisfaction.

# Business Objectives:
# To understand entertainment content categories and analyze customer reviews and opinions.
# To understand customer preferences.
# To support better entertainment content recommendations.
# Business Benefits:
# Better understanding of customer preferences.
# Improved content selection.
# Better customer satisfaction.
# Improved entertainment recommendations.
#---------------------------------------------------------------------------------
# Data Understanding:
#----------------------------------------------------------------------------------
# Feature       | Data Type | Description
# ---------------------------------------------------------
# title         | Object    | Name or title of entertainment content.
# category      | Object    | Type or category of entertainment content.
# reviews       | Object    | Customer feedback or opinions about content.
# ---------------------------------------------------------
#
# Total Features: 3
#
# Feature Relevance:
# title    : Identifies individual entertainment content.
# category : Helps classify content into different groups.
# reviews  : Helps understand customer opinions and feedback.
#-----------------------------------------------------------------------
# Data Loading
#------------------------------------------------------------------
#Content-Based Recommendation Example(Movies)
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

#Load the CSV file

file_path='Entertainment.csv'
data=pd.read_csv(file_path)

#-------------------------------------------------------------
#Data Understanding
#---------------------------------------------------------------
data.head()
data.shape     #(51,4)
data.describe() # only one column is numeric and that is target variable.
data.info()  # 2 columns are categorical and one a ]as float.

#So no data preprocessing required
#----------------------------------------------------------------------------
#   EDA
#---------------------------------------------------------------------------
#Check Category distribution
data['Category'].value_counts().plot(
    kind='bar', figsize=(10,5))

plt.title('Category Distribution')
plt.xlabel('Category')
plt.ylabel('Frequency')
plt.xticks(rotation=45)
plt.show()

#Check for title frequency
plt.figure(figsize=(12,5))
data['title'].value_counts().head(10).plot(kind='bar')#check for top 10 titles

plt.title('Top 10 Entertainment Titles')
plt.xlabel('Title')
plt.ylabel('Frequency')
plt.xticks(rotation=45)
plt.show()
#--------------------------------------------------------------------------------
#Step 1: preprocess the 'category' column into TF-IDF vector

tfidf=TfidfVectorizer(stop_words='english')
tfidf_matrix=tfidf.fit_transform(data['Category'])

#Step 2: Compute similarity matrix between titles
cosine_sim=cosine_similarity(tfidf_matrix,tfidf_matrix)

#Step 3: Function to recommend movies
def get_recommend(title,cosine_sim=cosine_sim):
    #get index of the title that matches the input title
    idx=data.index[data['Titles']==title][0]
    '''
    data['Titles']==title
    this creates a boolean mask (a series of true and false values)
    indicating which 
    
    
    '''
    #Get the pairwise similarity scores of all the titles with that title
    sim_scores=list(enumerate(cosine_sim[idx]))
    #Sort the title based on similarity scores in descending order
    sim_scores=sorted(sim_scores,key=lambda x:x[1],reverse=True)
    '''
       sort the list by the similarity values(x[1]) in descending 
    '''
    #get movie indices
    sim_indices=[i[0] for i in sim_scores[1:6]]
    
    return data['Titles'].iloc[sim_indices]

#Test th recommendation system with an example title
example_title='Jumanji (1995)'   #'Toy Story (1995)'
recommended_titles=get_recommend(example_title)
#Print Recommendation
print(f"Recommendation for '{example_title}':")
for title in recommended_titles:
    print(title)
