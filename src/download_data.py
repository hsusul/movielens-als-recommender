import os, zipfile, urllib.request

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

def main():
    os.makedirs("data", exist_ok=True)
    zip_path = "data/ml-100k.zip"
    if not os.path.exists(zip_path):
        print("Downloading...")
        urllib.request.urlretrieve(URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall("data")

    print("Done. Extracted to data/ml-100k/")

if __name__ == "__main__":
    main()
