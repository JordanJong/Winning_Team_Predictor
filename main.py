from skitlearn import model
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
# Offensive_rating = input("Enter Offensive Rating:")
# #Offensive_rating,Defensive_rating,Oreb,TO,EFG,FTA,FG%,3P%,3PA,AST/TO,PACE,Offensive_rating_away,Defensive_rating_away,Oreb_away,TO_away,EFG_away,FTA_away,FG%_away,3P%_away,3PA_away,AST/TO_away,PACE_away
# Defensive_rating = input("Enter Defensive Rating:")
# Oreb = input("Enter Oreb:")
# TO = input("Enter Turnover:")
# EFG = input("Enter Offensive Rating:")
# FTA = input("Enter Offensive Rating:")
# FG = input("Enter Offensive Rating:")
# THREE_P = input("Enter Offensive Rating:")
# THREE_PA = input("Enter Offensive Rating:")
# ASTTO = input("Enter Offensive Rating:")
# PACE = input("Enter Offensive Rating:")
# Offensive_rating_away = input("Enter Offensive Rating:")
# Defensive_rating_away = input("Enter Offensive Rating:")
# Oreb_away = input("Enter Offensive Rating:")
# TO_away = input("Enter Offensive Rating:")
# EFG_away = input("Enter Offensive Rating:")
# FTA_away = input("Enter Offensive Rating:")
# FG_away = input("Enter Offensive Rating:")
# THREE_P_away = input("Enter Offensive Rating:")
# THREE_PA_away = input("Enter Offensive Rating:")
# ASTTO_away  = input("Enter Offensive Rating:")
# PACE_away  = input("Enter Offensive Rating:")
user_input = input("Test: ")
user_input = user_input.split()

# user_input = [Offensive_rating,Defensive_rating,Oreb,TO,EFG,FTA,FG,THREE_P,THREE_PA,ASTTO,PACE,Offensive_rating_away,Defensive_rating_away,Oreb_away,TO_away,
#               EFG_away,FTA_away,FG_away,THREE_P_away,THREE_PA_away,ASTTO_away,PACE_away]

for i in range(len(user_input)):
    # convert each item to int type
    user_input[i] = float(user_input[i])
    
user_input = np.reshape(user_input, (-1, 22))

output = model.predict(user_input)



