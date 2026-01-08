import numpy as np
import plotly.graph_objects as go

def plot_predictions(y_true, y_pred):
    pass

def compare_models(self, y_true, predictions_dict):
        """
        Compare all classical models
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        
        results = {}
        for name, pred in predictions_dict.items():
            mae = mean_absolute_error(y_true, pred)
            rmse = np.sqrt(mean_squared_error(y_true, pred))
            mape = np.mean(np.abs((y_true - pred) / y_true)) * 100
            
            results[name] = {
                'MAE': mae,
                'RMSE': rmse,
                'MAPE': mape
            }
        
        # Create comparison plot
        fig = go.Figure()
        
        for name, metrics in results.items():
            fig.add_trace(go.Bar(
                name=name,
                x=list(metrics.keys()),
                y=list(metrics.values()),
                text=[f'{v:.2f}' for v in metrics.values()],
                textposition='auto'
            ))
        
        fig.update_layout(
            title='Model Comparison - Classical Methods',
            yaxis_title='Error Value',
            barmode='group'
        )
        
        return results, fig

