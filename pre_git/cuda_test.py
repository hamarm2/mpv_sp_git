import torch
print("aaa")
print(torch.__version__)
print(torch.cuda.is_available())
device = torch.cuda.current_device()
print(torch.cuda.get_device_name(device))
