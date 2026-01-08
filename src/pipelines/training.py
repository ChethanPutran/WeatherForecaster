from data.engineering import WeatherFeatureEngineer
from src.models.classical import WeatherARIMA, WeatherSARIMAX, WeatherARIMATrainer, WeatherSARIMAXTrainer
from src.models.dl import WeatherLSTM, WeatherTransformer, WeatherLSTMTrainer, WeatherTransformerTrainer
from src.models.ml import WeatherLightGBMTrainer, WeatherXGBoostTrainer, WeatherProphetTrainer, WeatherLightGBM, WeatherXGBoost, WeatherProphet
from src.models.pinns import WeatherPINN, WeatherPINNrainer

class WeatherModelsTrainer:
    def __init__(self):
        self.engineer = WeatherFeatureEngineer()
        self.models = {
            'classical': [WeatherARIMATrainer(WeatherARIMA()),
                          WeatherSARIMAXTrainer(WeatherSARIMAX())],
            'ml': [WeatherLightGBMTrainer(WeatherLightGBM()),
                   WeatherXGBoostTrainer(WeatherXGBoost()),
                   WeatherProphetTrainer(WeatherProphet())],
            'dl': [WeatherLSTMTrainer(WeatherLSTM(input_size=3)),
                   WeatherTransformerTrainer(WeatherTransformer(input_size=3))],
            'pinn': [WeatherPINNrainer(WeatherPINN(input_size=3))]
        }
    
    def train_models(self, X_train, y_train, X_test, y_test):
        print("\nTraining models...")
        
        results = {}
        for model_type,model_trainers in self.models.items():
            results[model_type] = {}
            for model_trainer in model_trainers:
                model_trainer.train(X_train, y_train)
                res = model_trainer.evaluate(X_test, y_test)
                model_trainer.store_history()
                results[model_type][model_trainer.model.__class__.__name__] = res
        return results