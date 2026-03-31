import pandas as pd

def load_and_clean_csv(path="data.csv"):
    df = pd.read_csv(path)

    # Convert all heights to meters
    df["height"] = df["height"].apply(lambda x: x / 100 if x > 3 else x)

    return df

if __name__ == "__main__":
    df = load_and_clean_csv()
    df.to_csv("clean_data.csv", index=False)
    print(df)
