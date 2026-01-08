from data.engineering import WeatherFeatureEngineer

class WeatherDataset:
    def __init__(self, transform=None):
        self.transform = transform
        self.engineer = WeatherFeatureEngineer()
    def __getitem__(self, idx):
        pass

    def load_and_prepare_data(self, location: str):
        print(f"{'*'*20} Weather Prediction System {'*'*20} ")
        
        # 1. Load and prepare data
        print("\n1. Loading and preprocessing data...")
        
        df = self.engineer.load_weather_data('NewYork')
        
        # Create sequences
        X_seq, y_seq = self.engineer.create_sequences(df[['temp_avg', 'PRCP', 'AWND']])
        
        # Split train/test
        split = int(0.8 * len(X_seq))

        X_train, X_test = X_seq[:split], X_seq[split:]
        y_train, y_test = y_seq[:split], y_seq[split:]

        return X_train, X_test, y_train, y_test