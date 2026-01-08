from src.pipelines.main import WeatherPipeline
from src.pipelines.evaluation import WeatherModelsEvaluator

def train(location: str ):
    evaluator = WeatherModelsEvaluator()
    evaluator.evaluate_trained_models(location=location)

def main():
    weather_pipeline = WeatherPipeline()
    weather_pipeline.get_weather(data=None)

if __name__ == "__main__":
    main()