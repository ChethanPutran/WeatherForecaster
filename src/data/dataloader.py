from src.data.dataset import WeatherDataset   
from torch.utils.data import DataLoader

def get_dataloader(dataset, batch_size, shuffle=True):
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return dataloader