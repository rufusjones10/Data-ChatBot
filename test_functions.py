from data_functions import *

df = load_data()
print(get_columns_info(df))

# CHANGE THESE to real column names from your dataset
cat_col = "race/ethnicity"   # text column, e.g. "Region"
num_col = "math score"     # number column, e.g. "Sales"

print(get_stats(df, num_col))

grouped = group_stat(df, cat_col, num_col, "sum")
print(grouped.head())

fig = bar_chart(grouped, cat_col, num_col, "Test chart")
print("Chart created:", type(fig))
fig.write_html("test_chart.html")