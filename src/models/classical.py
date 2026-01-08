from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.models.base import Model, ModelTrainer

class WeatherARIMA(Model):
        def __init__(self):
            self.model = None
            self.order=(2,1,2)
            super().__init__()
        def predict(self, x):  
            """
            ARIMA model for temperature prediction
            """
            
            results = model.fit()
            order=(2,1,2)
            # Forecast next 24 hours
            forecast = results.forecast(steps=24)
            
            return {
                'model': results,
                'forecast': forecast,
                'aic': results.aic,
                'bic': results.bic
            }
        def load(self, path: str=None):
            self.model = ARIMA(series, order=self.order)

class WeatherARIMATrainer(ModelTrainer):
    def __init__(self, model: WeatherARIMA):
        super().__init__(model)
    def train(self, X_train, y_train):
        self.model.model = ARIMA(y_train, order=(2,1,2))
        self.model.model = self.model.model.fit()
    def evaluate(self, X_test, y_test):
        forecast = self.model.model.forecast(steps=len(y_test))
        mse = ((forecast - y_test) ** 2).mean()
        return {'mse': mse}
    def store_history(self, path: str):
         return super().store_history(path)
    
class WeatherSARIMAX(Model):
        def __init__(self):
            self.model = None
            super().__init__()
        def predict(self, x):  
            """
            SARIMAX model for temperature prediction with seasonality
            """
            #  series, order=(2,1,2), seasonal_order=(1,1,1,12)
            results = model.fit()
            
            # Forecast next 24 hours
            forecast = results.forecast(steps=24)
            
            return {
                'model': results,
                'forecast': forecast,
                'aic': results.aic,
                'bic': results.bic
            }
        def load(self, path: str=None):
            self.model = SARIMAX(series, order=order, seasonal_order=seasonal_order)
   
class WeatherSARIMAXTrainer(ModelTrainer):
    def __init__(self, model: WeatherSARIMAX):
        super().__init__(model)
    def train(self, X_train, y_train):
        self.model.model = SARIMAX(y_train, order=(2,1,2), seasonal_order=(1,1,1,12))
        self.model.model = self.model.model.fit()
    def evaluate(self, X_test, y_test):
        forecast = self.model.model.forecast(steps=len(y_test))
        mse = ((forecast - y_test) ** 2).mean()
        return {'mse': mse}
    def store_history(self, path: str):
         return super().store_history(path)