import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

class WeatherFeatureEngineer:
    def __init__(self):
        self.features = []
    
    def process(self, df):
        """
        Process raw weather data and engineer features
        """
        print("✓ Engineering features...")
        self.df = self.load_weather_data()
        return self.df
        
    def load_weather_data(self, location='NewYork'):
        """
        Load and prepare weather data
        """
        # Using open-source dataset (NOAA GSOD)
        df = pd.read_csv(f'weather_{location}.csv', parse_dates=['DATE'])
        df.set_index('DATE', inplace=True)
        
        # Basic features
        df['temp_diff'] = df['TMAX'] - df['TMIN']
        df['temp_avg'] = (df['TMAX'] + df['TMIN']) / 2
        
        # Time-based features
        df['day_of_year'] = df.index.dayofyear
        df['month'] = df.index.month
        df['day_sin'] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
        df['day_cos'] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
        
        # Rolling statistics
        df['temp_7d_avg'] = df['temp_avg'].rolling(7).mean()
        df['temp_7d_std'] = df['temp_avg'].rolling(7).std()
        
        # Lag features
        for lag in [1, 2, 3, 7, 14]:
            df[f'temp_lag_{lag}'] = df['temp_avg'].shift(lag)
        
        # Weather pattern clustering
        self._add_weather_patterns(df)
        
        return df.dropna()
        
    def _add_weather_patterns(self, df):
        """
        Cluster days into weather patterns using K-means
        """
        # Features for clustering
        cluster_features = ['temp_avg', 'temp_diff', 'PRCP', 'AWND']
        X = df[cluster_features].fillna(0).values
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # PCA for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        # Clustering
        kmeans = KMeans(n_clusters=5, random_state=42)
        clusters = kmeans.fit_predict(X_scaled)
        
        # Add to dataframe
        df['weather_pattern'] = clusters
        df['pattern_pca1'] = X_pca[:, 0]
        df['pattern_pca2'] = X_pca[:, 1]
        
        return df
    
    def create_sequences(self, data, seq_length=30):
        """
        Create sequences for time series prediction
        """
        sequences = []
        targets = []
        
        for i in range(len(data) - seq_length - 24):  # Predict 24h ahead
            seq = data.iloc[i:i+seq_length].values
            target = data.iloc[i+seq_length+24]['temp_avg']  # 24h forecast
            sequences.append(seq)
            targets.append(target)
        
        return np.array(sequences), np.array(targets)