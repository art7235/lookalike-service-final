import pandas as pd

features_path = "data/features/v1/features.csv"

df = pd.read_csv(features_path)

print("Количество строк:", len(df))
print("Колонки:", df.columns.tolist())
print("\nПервые 5 строк данных:")
print(df.head())

target_col = None
for col in df.columns:
    if col.lower() in ["target", "label", "class"]:
        target_col = col
        break

if target_col:
    print("\nУникальные значения целевой переменной:", df[target_col].unique())
else:
    print("\nЦелевая переменная не найдена.")
