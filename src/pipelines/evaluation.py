from src.pipelines.training import WeatherModelsTrainer
from src.evaluation.comparative_analysis import WeatherEvaluation
from src.data.dataloader import get_dataloader
from src.data.dataset import WeatherDataset

class WeatherModelsEvaluator:
    def __init__(self):
        self.trainer = WeatherModelsTrainer()
        self.evaluator = WeatherEvaluation()
        self.dataset = WeatherDataset()
    
    def evaluate_trained_models(self, location: str):
        data = self.dataset.load_and_prepare_data(location)
        # df = data.copy()
        # X_train, y_train, X_test, y_test = get_dataloader(data)
        X_train, y_train, X_test, y_test = data
        results = self.trainer.train_models(X_train, y_train, X_test, y_test)
        
        metrics = self.evaluator.evaluate_forecasts(y_test, results)
        
        # Print results
        print("\n=== Results ===")
        for model_name, model_metrics in metrics.items():
            print(f"\n{model_name}:")
            for metric, value in model_metrics.items():
                print(f"  {metric}: {value:.3f}")
        
        # Generate comparison plots
        fig = self.evaluator.plot_comparison(y_test, results)
        fig.write_html("weather_comparison.html")
        
        # Statistical significance
        sig_matrix, sig_fig = self.evaluator.statistical_significance(y_test, results)
        sig_fig.write_html("statistical_significance.html")
        
        print("\nResults saved to HTML files")
        
        return {
            'metrics': metrics,
            'results': results
        }
       