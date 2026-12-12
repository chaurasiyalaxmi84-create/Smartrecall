import json
for i, (f, c) in enumerate(json.load(open("captions.json")).items()):
    print(i + 1, f, "->", c)