import os
import urllib.request

def download_cedar():
    url = "http://www.cedar.buffalo.edu/NIJ/data/signatures.rar"
    target = "signatures.rar"
    print(f"Downloading {url} ...")
    try:
        urllib.request.urlretrieve(url, target)
        print("Downloaded successfully. Please install 'unrar' or similar tool to extract.")
        print("Extract to signatures/full_org/ and signatures/full_forg/")
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    download_cedar()
