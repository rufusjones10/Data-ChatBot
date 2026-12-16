from data_functions import load_data, get_columns_info
from brain import ask_brain

df = load_data()
info = get_columns_info(df)

while True:
    q = input("\nAsk: ")
    if q.lower() in ("quit", "exit"):
        break
    print(ask_brain(q, info))