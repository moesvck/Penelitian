import pandas as pd
for path in ["Data penerima PMBG.xlsx", "Data Bukan penerima PMBG.xlsx"]:
    print("\n===", path, "===")
    raw = pd.read_excel(path, header=None)
    print("Bentuk:", raw.shape)
    print("Baris 0 (judul):", raw.iloc[0].tolist())
    print("Baris 1 (header):", raw.iloc[1].tolist())
    print("Baris 2 (data pertama):", raw.iloc[2].tolist())
    for i in range(24, raw.shape[1]):
        print(f"  col {i}: header={raw.iloc[1, i]!r}, nilai baris 2={raw.iloc[2, i]!r}")