import pandas as pd

# Load the first CSV file with NBA team names and opponents
file1_path = 'csv/data.csv'  # Replace with the path to your first CSV file
df1 = pd.read_csv(file1_path)

# Load the second CSV file with offensive ratings
file2_path = 'csv/ratings.csv'  # Replace with the path to your second CSV file
df2 = pd.read_csv(file2_path)

# Merge based on home team
merged_df_home = pd.merge(df1, df2, left_on='Visitor/Neutral', right_on='Visitor/Neutral', how='left')

# Merge based on away team
merged_df_away = pd.merge(df1, df2, left_on='Home/Neutral', right_on='Visitor/Neutral', how='left', suffixes=('_home', '_away'))
#merged_df_away.drop([ 'Offen_away', "Defs_away"], axis=1, inplace=True)
# Combine the two merged dataframes 
merged_df = pd.concat([merged_df_home, merged_df_away[['Visitor/Neutral_away', 'Offensive_rating','Defensive_rating','Oreb','TO','EFG','FTA','FG%','3P%','3PA','AST/TO', 'PACE']]], axis=1)

# Drop redundant columns
merged_df.drop(['Visitor/Neutral_away'], axis=1, inplace=True)
#merged_df = merged_df.rename(columns={'Offen': 'Offen_away','Defs': 'Defs_away'})
# Save the merged dataframe to a new CSV file
merged_file_path = 'csv/Training_Data.csv'  # Replace with the desired path for the merged CSV file
merged_df.to_csv(merged_file_path, index=False)

# Display the merged dataframe

