import torch
import numpy as np

x = torch.arange(1, 10).reshape(1, 3, 3)
print(x)

array = np.arange(1, 10).reshape(1, 3, 3)
print(array)

tensor = torch.from_numpy(array)
print(tensor)