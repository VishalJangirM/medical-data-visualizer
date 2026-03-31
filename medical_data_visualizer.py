import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1 Read dataset
df = pd.read_csv("medical_examination.csv")

# 2 Add overweight column
bmi = df['weight'] / ((df['height'] / 100) ** 2)
df['overweight'] = (bmi > 25).astype(int)

# 3 Normalize cholesterol and gluc
df['cholesterol'] = df['cholesterol'].apply(lambda x: 0 if x == 1 else 1)
df['gluc'] = df['gluc'].apply(lambda x: 0 if x == 1 else 1)


# 4 Draw categorical plot
def draw_cat_plot():

    # 5 Create DataFrame for cat plot
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=['active','alco','cholesterol','gluc','overweight','smoke']
    )

    # 6 Group and count
    df_cat = df_cat.groupby(['cardio','variable','value']).size().reset_index(name='total')

    # 7 Create catplot
    fig = sns.catplot(
        x="variable",
        y="total",
        hue="value",
        col="cardio",
        data=df_cat,
        kind="bar"
    )

    # 8 Get figure
    fig = fig.fig

    # 9 Save image
    fig.savefig('catplot.png')
    return fig


# 10 Draw heatmap
def draw_heat_map():

    # 11 Clean the data
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12 Correlation matrix
    corr = df_heat.corr()

    # 13 Mask for upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14 Create plot
    fig, ax = plt.subplots(figsize=(10, 8))

    # 15 Draw heatmap
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".1f",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.5}
    )

    # 16 Save image
    fig.savefig('heatmap.png')
    return fig