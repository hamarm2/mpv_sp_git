import os

#for subdirPath, unused, filenames in os.walk(os.path.join("data", "images", "SalamanderID2025", "test")):
#    for filename in filenames:
#        if not filename.endswith(".json"): continue
#        jointPaths[str.split(filename,'_')[0]] = os.path.join(subdirPath, filename)

files = os.listdir(os.path.join(os.getcwd(),"data", "images", "SalamanderID2025", "test"))
for file in files:
    print(file)
    
print(len(files))

import torch
print(torch.__version__)