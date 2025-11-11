# Simple script to clear the models and logs directories

import os

os.system("rm -rf models/*")
os.system("rm -rf logs/*")
os.system("rm -rf generations/*")