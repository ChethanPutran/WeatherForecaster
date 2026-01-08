from data.engineering import WeatherFeatureEngineer
from src.models.classical import WeatherARIMA,WeatherSARIMAX
from src.models.ml import WeatherLightGBM, WeatherXGBoost, WeatherProphet
from src.models.dl import WeatherLSTM, WeatherTransformer
from src.models.pinns import WeatherPINN

    
class WeatherPipeline:
    def __init__(self) -> None:
        
        """
        Initialize the weather prediction pipeline
        """
        self.engineer = WeatherFeatureEngineer()
        self.classical_models = [WeatherARIMA(), WeatherSARIMAX()]
        self.ml_models = [WeatherLightGBM(), WeatherXGBoost(), WeatherProphet()]
        self.dl_models = [WeatherLSTM(), WeatherTransformer()]
        self.pinn_models = [WeatherPINN()]
        

    def get_weather(self,data):
        """
        Complete weather prediction pipeline
        """
        print("✓ Starting Weather Prediction Pipeline")
        
        features = self.engineer.process(data)
        df = features.copy()
        ## 1. Classical Models
        temp_series = features['temp_avg'].dropna()
        temp_series_limted = temp_series[:500]

        predictions = {"classical": {}, "ml": {}, "dl": {}, "pinn": {}}

        for model in self.classical_models:
            forecast = model.predict(temp_series_limted)
            predictions["classical"][model.__class__.__name__] = forecast

        # Prepare features for ML models
        # Create sequences
        X_seq = self.engineer.create_sequences(df[['temp_avg', 'PRCP', 'AWND']])

        for model in self.ml_models:
            forecast = model.predict(X_seq)
            predictions["ml"][model.__class__.__name__] = forecast

        for model in self.dl_models:
            forecast = model.predict(X_seq)
            predictions["dl"][model.__class__.__name__] = forecast

        return predictions, df
        