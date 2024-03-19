import pandas as pd
import numpy as np

csv_file = "csv/Training_Data.csv"

df = pd.read_csv(csv_file)

conditions = [
    df['PTS'] > df['PTS_away'],
    df['PTS'] < df['PTS_away']
]

choices=[1,0]

Results = np.select(conditions, choices, default=1)
df["Results"] = Results

df = df.drop(['Date','Start (ET)','Visitor/Neutral', 'Home/Neutral','PTS','PTS_away','Box-Score' ], axis=1)

df.to_csv("csv/Post_processed.csv", index=False)