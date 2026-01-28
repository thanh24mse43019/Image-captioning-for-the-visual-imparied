import urllib.request
import os

url = "https://github.com/googlefonts/roboto/raw/main/src/hinted/Roboto-Regular.ttf"
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "font.ttf")

urllib.request.urlretrieve(url, output_path)
print("Font downloaded successfully!")

