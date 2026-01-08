from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from src.models.base import ModelTrainer,Model

class WeatherProphet(Model):
    def __init__(self):
        super().__init__()
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode='multiplicative'
        )

    def load(self, path: str):
        return super().load(path)

    def predict(self, x):
        periods= 24
        future = self.model.make_future_dataframe(periods=periods, freq='H')
        forecast = self.model.predict(future)
        return forecast

class WeatherProphetTrainer(ModelTrainer):
    def __init__(self):
        self.ml_model = WeatherProphet()

    def train(self, df):
        self.ml_model.train(df)

    def evaluate(self, df):
        forecast = self.ml_model.predict(periods=len(df))
        # Evaluate using MSE
        y_true = df['temp_avg'].values
        y_pred = forecast['yhat'][-len(df):].values
        mse = ((y_true - y_pred) ** 2).mean()
        return mse

    def store_history(self, path: str):
        pass

class WeatherXGBoost(Model):
    def __init__(self):
        super().__init__()
        self.model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8
        )
    def predict(self, x):
        return self.model.predict(x)
    
    def load(self, path: str):
        return super().load(path)

class WeatherXGBoostTrainer(ModelTrainer):
    def __init__(self):
        self.ml_model = WeatherXGBoost()

    def train(self, X_batch, y_batch):
        self.ml_model.model.fit(X_batch, y_batch)

    def evaluate(self, X_batch, y_batch):
        predictions = self.ml_model.model.predict(X_batch)
        mse = ((predictions - y_batch) ** 2).mean()
        return mse

    def store_history(self, path: str):
        pass
    
class WeatherLightGBM(Model):
    def __init__(self):
        super().__init__()
        self.model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=7,
            learning_rate=0.05
        )
    def predict(self, x):
        return self.model.predict(x)
    def load(self, path: str):
        return super().load(path)

class WeatherLightGBMTrainer(ModelTrainer):
    def __init__(self):
        self.ml_model = WeatherLightGBM()

    def train(self, X_batch, y_batch):
        self.ml_model.model.fit(X_batch, y_batch)

    def evaluate(self, X_batch, y_batch):
        predictions = self.ml_model.model.predict(X_batch)
        mse = ((predictions - y_batch) ** 2).mean()
        return mse

    def store_history(self, path: str):
        pass
class WeatherRandomForest(Model):
    def __init__(self):
        super().__init__()
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5
        )
    def predict(self, x):
        return self.model.predict(x)
    def load(self, path: str):
        return super().load(path)
    
  
class WeatherRandomForestTrainer(ModelTrainer):
    def __init__(self):
        self.ml_model = WeatherRandomForest()

    def train(self, X_batch, y_batch):
        self.ml_model.model.fit(X_batch, y_batch)

    def evaluate(self, X_batch, y_batch):
        predictions = self.ml_model.model.predict(X_batch)
        mse = ((predictions - y_batch) ** 2).mean()
        return mse

    def store_history(self, path: str):
        pass
