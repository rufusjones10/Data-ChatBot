import pandas as pd
import plotly.express as px

def load_data(path="StudentsPerformance.csv"):
    return pd.read_csv(path)
def get_columns_info(df):
    return {col: str(dtype) for col, dtype in df.dtypes.items()}
def filter_data(df, column, value):
    return df[df[column] == value]
def get_stats(df, column):
    return df[column].describe()
def group_stat(df, group_col, value_col, agg="sum"):
    result = df.groupby(group_col)[value_col].agg(agg).reset_index()
    return result.sort_values(value_col, ascending=False)
def top_n(df, column, n=5):
    return df.nlargest(n, column)
def bar_chart(df, x, y, title=None):
    return px.bar(df, x=x, y=y, title=title)
def line_chart(df, x, y, title=None):
    return px.line(df, x=x, y=y, title=title)
def pie_chart(df, names, values, title=None):
    return px.pie(df, names=names, values=values, title=title)
def histogram(df, column, title=None):
    return px.histogram(df, x=column, title=title)